// -*- coding: utf-8 -*-
// statevector_cpu.cpp
// -----------------------------------------------------------------------------
// CPU(OpenMP)バックエンド。この環境(g++ + OpenMP、GPU なし)でビルド・実行でき、
// pytest 相当のテストで数値意味論を確定させるリファレンス実装。
//
//   低レベル操作は共通中核ヘッダ(bit_indices.hpp / gate_apply_core.hpp)の per-element
//   関数を #pragma omp parallel for で並列に呼ぶだけ。CUDA 版(statevector_gpu.cu)は
//   同じ per-element 関数を 1 スレッド 1 要素で呼ぶので、数値ロジックは同一。
// -----------------------------------------------------------------------------
#include <algorithm>
#include <vector>

#include "simulator.hpp"
#include "bit_indices.hpp"
#include "gate_apply_core.hpp"

namespace sv {

class CpuSimulator : public StateVectorSimulator {
    std::vector<cplx> state_;

public:
    explicit CpuSimulator(int n) : StateVectorSimulator(n) { reset(); }

    void reset() override {
        state_.assign(dim_, cplx(0.0, 0.0));
        state_[0] = cplx(1.0, 0.0);
    }

    void apply_1q(const mat2& m, int q) override {
        cplx* s = state_.data();
        cplx g00 = m[0], g01 = m[1], g10 = m[2], g11 = m[3];
        const long long half = static_cast<long long>(dim_ >> 1);
        #pragma omp parallel for schedule(static)
        for (long long t = 0; t < half; ++t) {
            std::size_t i0, i1;
            pair_index(static_cast<std::size_t>(t), q, i0, i1);
            apply2x2(s, i0, i1, g00, g01, g10, g11);
        }
    }

    void apply_controlled_1q(const mat2& m, const std::vector<int>& controls,
                             int target) override {
        // 除外位置(controls ∪ {target})を昇順ソート
        std::vector<int> excl = controls;
        excl.push_back(target);
        std::sort(excl.begin(), excl.end());
        const int ke = static_cast<int>(excl.size());
        const int* excl_ptr = excl.data();

        // 全 control ビットを 1 にするマスク
        std::size_t ctrl_mask = 0;
        for (int c : controls) ctrl_mask |= (std::size_t(1) << c);
        const std::size_t tbit = (std::size_t(1) << target);

        cplx* s = state_.data();
        cplx g00 = m[0], g01 = m[1], g10 = m[2], g11 = m[3];
        const long long groups = static_cast<long long>(dim_ >> ke);
        #pragma omp parallel for schedule(static)
        for (long long g = 0; g < groups; ++g) {
            std::size_t base = insert_zero_bits(static_cast<std::size_t>(g), excl_ptr, ke);
            std::size_t i0 = base | ctrl_mask;   // controls=1, target=0
            std::size_t i1 = i0 | tbit;          // controls=1, target=1
            apply2x2(s, i0, i1, g00, g01, g10, g11);
        }
    }

    void apply_matrix(const std::vector<cplx>& mat,
                      const std::vector<int>& targets) override {
        const int k = static_cast<int>(targets.size());
        std::vector<int> sorted = targets;
        std::sort(sorted.begin(), sorted.end());
        const int* sorted_ptr = sorted.data();
        const int* tgt_ptr = targets.data();
        const cplx* mp = mat.data();

        cplx* s = state_.data();
        const long long groups = static_cast<long long>(dim_ >> k);
        #pragma omp parallel for schedule(static)
        for (long long g = 0; g < groups; ++g) {
            std::size_t base = insert_zero_bits(static_cast<std::size_t>(g), sorted_ptr, k);
            apply_matrix_group(s, base, tgt_ptr, k, mp);
        }
    }

    double norm() const override {
        const cplx* s = state_.data();
        double acc = 0.0;
        const long long N = static_cast<long long>(dim_);
        #pragma omp parallel for reduction(+ : acc) schedule(static)
        for (long long i = 0; i < N; ++i) acc += abs2(s[i]);
        return acc;
    }

    std::vector<double> probabilities() const override {
        std::vector<double> p(dim_);
        const cplx* s = state_.data();
        const long long N = static_cast<long long>(dim_);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < N; ++i) p[i] = abs2(s[i]);
        return p;
    }

    std::vector<cplx> state_host() const override { return state_; }

    void set_basis_state(std::size_t index) override {
        std::fill(state_.begin(), state_.end(), cplx(0.0, 0.0));
        state_[index] = cplx(1.0, 0.0);
    }
};

StateVectorSimulator* make_simulator(int n_qubits) {
    return new CpuSimulator(n_qubits);
}

const char* backend_name() { return "CPU (OpenMP)"; }

}  // namespace sv
