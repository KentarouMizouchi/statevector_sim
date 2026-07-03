// -*- coding: utf-8 -*-
// statevector_gpu.cu
// -----------------------------------------------------------------------------
// GPU(CUDA)バックエンド。この環境(nvcc なし)ではビルドできないが、GPU マシンで
// `make gpu` / `make test-gpu` によりビルド・実行する想定。
//
// 【設計の肝】
//   各カーネルは共通中核ヘッダ(bit_indices.hpp / gate_apply_core.hpp)の
//   __host__ __device__ 関数(pair_index / insert_zero_bits / compose_index /
//   apply2x2 / apply_matrix_group)を「1 スレッド = 1 ペア/グループ」で呼ぶだけ。
//   これらは CPU 版(statevector_cpu.cpp)が OpenMP で呼ぶのと同一の関数なので、
//   CPU 版テスト(この環境で全通過)により per-element の数値正当性が担保される。
//   GPU 固有の未検証点は「カーネル起動構成・reduction・device メモリ管理」のみで、
//   これは CPU 版との状態ベクトル差分テスト(tests/test_statevector を GPU で実行、
//   または make_simulator を CPU/GPU 両方で回して突き合わせ)で吸収する。
//
//   状態は device 上の sv::cplx 配列(倍精度)。norm/確率は thrust で reduction。
// -----------------------------------------------------------------------------
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "simulator.hpp"
#include "bit_indices.hpp"
#include "gate_apply_core.hpp"

namespace sv {

// ---- エラーチェック -------------------------------------------------------
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e));                              \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// カーネル起動直後の検証。既定は起動エラー(cudaGetLastError)のみ。
// SV_DEBUG_SYNC を定義してビルドすると cudaDeviceSynchronize() まで行い、
// カーネル「実行時」エラーを起動箇所で即座に顕在化させる(デバッグ用)。
#ifdef SV_DEBUG_SYNC
  #define CUDA_CHECK_KERNEL()                \
      do {                                   \
          CUDA_CHECK(cudaGetLastError());    \
          CUDA_CHECK(cudaDeviceSynchronize()); \
      } while (0)
#else
  #define CUDA_CHECK_KERNEL() CUDA_CHECK(cudaGetLastError())
#endif

static const int SV_BLOCK = 256;

// カーネルにビット位置集合を値渡しするための POD(std::vector は渡せない)。
struct IdxList {
    int pos[32];
    int k;
};

// ---- カーネル -------------------------------------------------------------
__global__ void k_apply_1q(cplx* s, int q, cplx g00, cplx g01, cplx g10, cplx g11,
                           std::size_t half) {
    std::size_t t = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t < half) {
        std::size_t i0, i1;
        pair_index(t, q, i0, i1);
        apply2x2(s, i0, i1, g00, g01, g10, g11);
    }
}

__global__ void k_apply_controlled(cplx* s, IdxList excl, std::size_t ctrl_mask,
                                   std::size_t tbit, cplx g00, cplx g01, cplx g10,
                                   cplx g11, std::size_t groups) {
    std::size_t g = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < groups) {
        std::size_t base = insert_zero_bits(g, excl.pos, excl.k);
        std::size_t i0 = base | ctrl_mask;
        std::size_t i1 = i0 | tbit;
        apply2x2(s, i0, i1, g00, g01, g10, g11);
    }
}

__global__ void k_apply_matrix(cplx* s, IdxList sorted, IdxList targets,
                               const cplx* mat, int k, std::size_t groups) {
    std::size_t g = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < groups) {
        std::size_t base = insert_zero_bits(g, sorted.pos, k);
        apply_matrix_group(s, base, targets.pos, k, mat);
    }
}

__global__ void k_probs(const cplx* s, double* p, std::size_t N) {
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) p[i] = abs2(s[i]);
}

struct Abs2 {
    __host__ __device__ double operator()(const cplx& c) const {
        return c.re * c.re + c.im * c.im;
    }
};

static inline std::size_t n_blocks(std::size_t count) {
    return (count + SV_BLOCK - 1) / SV_BLOCK;
}

// ---------------------------------------------------------------------------
class GpuSimulator : public StateVectorSimulator {
    cplx* d_state_ = nullptr;
    // 汎用ゲート行列用の再利用 device バッファ(ゲート毎の malloc/free を回避)。
    cplx* d_mat_ = nullptr;
    std::size_t d_mat_cap_ = 0;  // 現在確保済みの要素数

    static IdxList to_idxlist(const std::vector<int>& v) {
        IdxList l;
        l.k = static_cast<int>(v.size());
        if (l.k > 32) std::abort();  // IdxList::pos の容量(契約: k<=32)
        for (int i = 0; i < l.k; ++i) l.pos[i] = v[i];
        return l;
    }

    // d_mat_ を最低 need 要素まで拡張する(足りていれば何もしない)。
    void ensure_mat_capacity(std::size_t need) {
        if (d_mat_cap_ >= need) return;
        if (d_mat_) CUDA_CHECK(cudaFree(d_mat_));
        CUDA_CHECK(cudaMalloc(&d_mat_, need * sizeof(cplx)));
        d_mat_cap_ = need;
    }

public:
    explicit GpuSimulator(int n) : StateVectorSimulator(n) {
        CUDA_CHECK(cudaMalloc(&d_state_, dim_ * sizeof(cplx)));
        reset();
    }
    ~GpuSimulator() override {
        if (d_state_) cudaFree(d_state_);
        if (d_mat_) cudaFree(d_mat_);
    }

    // device ポインタを保持するためコピー/ムーブは禁止(二重 free 防止)。
    GpuSimulator(const GpuSimulator&) = delete;
    GpuSimulator& operator=(const GpuSimulator&) = delete;
    GpuSimulator(GpuSimulator&&) = delete;
    GpuSimulator& operator=(GpuSimulator&&) = delete;

    void reset() override {
        CUDA_CHECK(cudaMemset(d_state_, 0, dim_ * sizeof(cplx)));
        cplx one(1.0, 0.0);
        CUDA_CHECK(cudaMemcpy(d_state_, &one, sizeof(cplx), cudaMemcpyHostToDevice));
    }

    void apply_1q(const mat2& m, int q) override {
        std::size_t half = dim_ >> 1;
        k_apply_1q<<<n_blocks(half), SV_BLOCK>>>(d_state_, q, m[0], m[1], m[2], m[3], half);
        CUDA_CHECK_KERNEL();
    }

    void apply_controlled_1q(const mat2& m, const std::vector<int>& controls,
                             int target) override {
        std::vector<int> excl = controls;
        excl.push_back(target);
        std::sort(excl.begin(), excl.end());
        IdxList excl_l = to_idxlist(excl);

        std::size_t ctrl_mask = 0;
        for (int c : controls) ctrl_mask |= (std::size_t(1) << c);
        std::size_t tbit = (std::size_t(1) << target);
        std::size_t groups = dim_ >> excl_l.k;

        k_apply_controlled<<<n_blocks(groups), SV_BLOCK>>>(
            d_state_, excl_l, ctrl_mask, tbit, m[0], m[1], m[2], m[3], groups);
        CUDA_CHECK_KERNEL();
    }

    void apply_matrix(const std::vector<cplx>& mat,
                      const std::vector<int>& targets) override {
        int k = static_cast<int>(targets.size());
        if (k > SV_MAX_K) std::abort();  // 契約: 汎用ゲートは k<=SV_MAX_K
        std::vector<int> sorted = targets;
        std::sort(sorted.begin(), sorted.end());
        IdxList sorted_l = to_idxlist(sorted);
        IdxList tgt_l = to_idxlist(targets);

        // 再利用バッファへ転送。同一(既定)ストリームのため、この memcpy は
        // 直前の apply_matrix カーネルの完了後に実行され、バッファ上書きは安全。
        ensure_mat_capacity(mat.size());
        CUDA_CHECK(cudaMemcpy(d_mat_, mat.data(), mat.size() * sizeof(cplx),
                              cudaMemcpyHostToDevice));

        std::size_t groups = dim_ >> k;
        k_apply_matrix<<<n_blocks(groups), SV_BLOCK>>>(d_state_, sorted_l, tgt_l,
                                                       d_mat_, k, groups);
        CUDA_CHECK_KERNEL();
    }

    double norm() const override {
        thrust::device_ptr<cplx> p(d_state_);
        return thrust::transform_reduce(p, p + dim_, Abs2(), 0.0,
                                        thrust::plus<double>());
    }

    std::vector<double> probabilities() const override {
        double* d_p = nullptr;
        CUDA_CHECK(cudaMalloc(&d_p, dim_ * sizeof(double)));
        k_probs<<<n_blocks(dim_), SV_BLOCK>>>(d_state_, d_p, dim_);
        CUDA_CHECK_KERNEL();
        std::vector<double> p(dim_);
        CUDA_CHECK(cudaMemcpy(p.data(), d_p, dim_ * sizeof(double),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_p));
        return p;
    }

    std::vector<cplx> state_host() const override {
        std::vector<cplx> h(dim_);
        CUDA_CHECK(cudaMemcpy(h.data(), d_state_, dim_ * sizeof(cplx),
                              cudaMemcpyDeviceToHost));
        return h;
    }

    void set_basis_state(std::size_t index) override {
        CUDA_CHECK(cudaMemset(d_state_, 0, dim_ * sizeof(cplx)));
        cplx one(1.0, 0.0);
        CUDA_CHECK(cudaMemcpy(d_state_ + index, &one, sizeof(cplx),
                              cudaMemcpyHostToDevice));
    }
};

StateVectorSimulator* make_simulator(int n_qubits) {
    return new GpuSimulator(n_qubits);
}

const char* backend_name() { return "GPU (CUDA)"; }

}  // namespace sv
