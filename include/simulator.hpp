// -*- coding: utf-8 -*-
// simulator.hpp
// -----------------------------------------------------------------------------
// 状態ベクトルシミュレータの抽象インターフェースと便宜メソッド。
//
//   StateVectorSimulator は抽象基底クラス。低レベル操作(reset / ゲート適用 /
//   norm / probabilities / host コピー / 基底状態セット)を純粋仮想として宣言し、
//   バックエンド(CpuSimulator = OpenMP、GpuSimulator = CUDA)がそれを実装する。
//
//   便宜メソッド(x/h/cx/... や measure / expectation_pauli / エントロピー等)は
//   低レベル操作の組み合わせとして基底クラス側に一度だけ実装され、バックエンドに
//   依存しない。これにより CPU/GPU で高レベル挙動が完全に一致する。
//
//   ビット順序・ゲート規約は Python 版(statevector_simulator.py)に厳密一致。
// -----------------------------------------------------------------------------
#ifndef SV_SIMULATOR_HPP
#define SV_SIMULATOR_HPP

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "complex_ops.hpp"
#include "gate_matrices.hpp"

namespace sv {

class StateVectorSimulator {
protected:
    int n_;
    std::size_t dim_;
    // 制御ゲートの実装選択: true=疎特化(既定, 高速), false=汎用密行列パス。
    bool sparse_controlled_ = true;

public:
    // 状態ベクトルの次元は 2^n。n が大きすぎると (a) std::size_t(1)<<n が未定義動作
    // (n>=64)、(b) 現実のメモリ(2^30 振幅 × 16B = 16GiB)を超える。実用上の上限で弾く。
    static const int MAX_QUBITS = 30;

    explicit StateVectorSimulator(int n_qubits) : n_(n_qubits) {
        if (n_qubits < 1)
            throw std::invalid_argument("n_qubits は 1 以上である必要があります。");
        if (n_qubits > MAX_QUBITS)
            throw std::invalid_argument(
                "n_qubits が上限(MAX_QUBITS=30)を超えています(状態ベクトルが巨大すぎます)。");
        dim_ = std::size_t(1) << n_;
    }
    virtual ~StateVectorSimulator() = default;

    int n() const { return n_; }
    std::size_t dim() const { return dim_; }

    // 制御ゲート(cx/cz/ccx/controlled)の実装切替(実行オプション)。
    //   true  = 疎特化(制御=1 の振幅ペアだけを直接更新。高速・低帯域)
    //   false = 汎用密行列パス(密な 2^k×2^k 制御行列を作り apply_matrix で適用)
    // どちらも数値結果は厳密一致する(検証用・比較用の切替)。
    void set_sparse_controlled(bool sparse) { sparse_controlled_ = sparse; }
    bool sparse_controlled() const { return sparse_controlled_; }

    // =====================================================================
    // 低レベル操作(バックエンドが実装)— 入力検証を伴う読み取り系・初期化系。
    // =====================================================================
    // 状態を |00...0> に初期化。
    virtual void reset() = 0;
    // <psi|psi>(理想は 1.0)。
    virtual double norm() const = 0;
    // 各基底の観測確率 |c_b|^2(長さ 2^n)。
    virtual std::vector<double> probabilities() const = 0;
    // 状態ベクトルの host コピー(長さ 2^n)。
    virtual std::vector<cplx> state_host() const = 0;

protected:
    // =====================================================================
    // 内部フック(バックエンドが実装)— いずれも「入力検証済み」を前提とする。
    //   範囲チェック・重複チェック・ユニタリ検証は下の便宜メソッド側で行うため、
    //   外部からの直接呼び出しを禁止する(protected)。未検証の引数で呼ぶと
    //   状態ベクトルの範囲外アクセス(CPU)/device 範囲外コピー(GPU)になり得る。
    // =====================================================================
    // 2x2 ユニタリ m を qubit q に作用(q は検証済みであること)。
    virtual void apply_1q(const mat2& m, int q) = 0;
    // 制御 1 量子ビットゲート: controls が全て 1 のとき target に m を作用。
    virtual void apply_controlled_1q(const mat2& m,
                                     const std::vector<int>& controls,
                                     int target) = 0;
    // 汎用 k 量子ビットゲート: mat は行優先 2^k x 2^k、targets[0] が局所添字の MSB。
    virtual void apply_matrix(const std::vector<cplx>& mat,
                              const std::vector<int>& targets) = 0;
    // 状態を単一基底 |index> に収縮(measure collapse 用。index < 2^n であること)。
    virtual void set_basis_state(std::size_t index) = 0;

public:
    // =====================================================================
    // 便宜メソッド(基底クラス実装・バックエンド非依存)
    // =====================================================================
    void check_qubit(int q) const {
        if (q < 0 || q >= n_)
            throw std::invalid_argument("量子ビット番号が範囲外です。");
    }

    // 任意 2x2 ユニタリ。validate=true で行列のユニタリ性を検証。
    void u(const mat2& m, int q, bool validate = true) {
        check_qubit(q);
        if (validate) check_unitary(m);
        apply_1q(m, q);
    }

    // 標準 1 量子ビットゲート(ユニタリ自明なので検証スキップ)。
    void x(int q) { u(X_MAT(), q, false); }
    void y(int q) { u(Y_MAT(), q, false); }
    void z(int q) { u(Z_MAT(), q, false); }
    void h(int q) { u(H_MAT(), q, false); }
    void s(int q) { u(S_MAT(), q, false); }
    void t(int q) { u(T_MAT(), q, false); }
    void rx(double theta, int q) { u(rx_mat(theta), q, false); }
    void ry(double theta, int q) { u(ry_mat(theta), q, false); }
    void rz(double theta, int q) { u(rz_mat(theta), q, false); }
    void phase(double theta, int q) { u(phase_mat(theta), q, false); }

    // 制御 1 量子ビットゲート。control=1 のときだけ target に m を作用。
    void controlled(const mat2& m, int control, int target, bool validate = true) {
        check_qubit(control);
        check_qubit(target);
        if (control == target)
            throw std::invalid_argument("対象量子ビットが重複しています。");
        if (validate) check_unitary(m);
        if (sparse_controlled_) {
            apply_controlled_1q(m, std::vector<int>{control}, target);
        } else {
            // 汎用密パス: 4×4 制御行列 [control(MSB), target(LSB)] を作って適用
            apply_matrix(make_controlled_dense(m, /*nc=*/1),
                         std::vector<int>{control, target});
        }
    }
    void cx(int control, int target) { controlled(X_MAT(), control, target, false); }
    void cz(int control, int target) { controlled(Z_MAT(), control, target, false); }
    void ccx(int c1, int c2, int target) {
        check_qubit(c1);
        check_qubit(c2);
        check_qubit(target);
        if (c1 == c2 || c1 == target || c2 == target)
            throw std::invalid_argument("対象量子ビットが重複しています。");
        if (sparse_controlled_) {
            apply_controlled_1q(X_MAT(), std::vector<int>{c1, c2}, target);
        } else {
            // 汎用密パス: 8×8 Toffoli 行列 [c1(MSB), c2, target(LSB)] を作って適用
            apply_matrix(make_controlled_dense(X_MAT(), /*nc=*/2),
                         std::vector<int>{c1, c2, target});
        }
    }

    // 汎用ゲートの公開 API(検証込み)。src/simulator_common.cpp
    void apply_gate(const std::vector<cplx>& mat, const std::vector<int>& targets,
                    bool validate = true);

    // ノルム / 規格化
    bool is_normalized(double atol = 1e-10) const {
        double nm = norm();
        return std::abs(nm - 1.0) < atol;
    }

    // 観測・解析(src/sampling.cpp, src/entropy.cpp, src/simulator_common.cpp)
    std::string measure(std::uint64_t seed, bool collapse = true);
    std::map<std::string, int> sample_counts(int shots, std::uint64_t seed);
    double expectation_pauli(const std::string& pauli_str);
    std::vector<cplx> reduced_density_matrix(const std::vector<int>& qubits);
    double entanglement_entropy(const std::vector<int>& qubits);
};

// バックエンド生成ファクトリ(CPU 版: statevector_cpu.cpp、GPU 版: statevector_gpu.cu)。
// リンクした実装に応じて対応するバックエンドを返す。
StateVectorSimulator* make_simulator(int n_qubits);
const char* backend_name();

}  // namespace sv

#endif  // SV_SIMULATOR_HPP
