// -*- coding: utf-8 -*-
// simulator_common.cpp
// -----------------------------------------------------------------------------
// バックエンド非依存の共通メソッド実装(その1): 汎用ゲートの検証付き適用と
// Pauli 期待値。host 側の状態コピーで完結する解析はここに置く。
// -----------------------------------------------------------------------------
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "simulator.hpp"
#include "bit_indices.hpp"
#include "gate_apply_core.hpp"

namespace sv {

namespace {
// 行優先 d×d 行列が U† U ≈ I(ユニタリ)かを検証。
void check_unitary_general(const std::vector<cplx>& m, int d, double atol = 1e-10) {
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            cplx acc(0, 0);
            for (int k = 0; k < d; ++k)
                acc += conj(m[k * d + i]) * m[k * d + j];
            cplx expected = (i == j) ? cplx(1, 0) : cplx(0, 0);
            if (std::abs(acc.real() - expected.real()) > atol ||
                std::abs(acc.imag() - expected.imag()) > atol) {
                throw std::invalid_argument(
                    "matrix はユニタリ行列ではありません(状態のノルムが崩れます)。");
            }
        }
    }
}

// Pauli 文字 → 2x2 行列
mat2 pauli_mat(char ch) {
    switch (ch) {
        case 'I': return I_MAT();
        case 'X': return X_MAT();
        case 'Y': return Y_MAT();
        case 'Z': return Z_MAT();
    }
    throw std::invalid_argument("Pauli 文字列は I/X/Y/Z のみで構成してください。");
}

// host の状態ベクトル phi の qubit q に 2x2 行列 m を作用させる(逐次)。
void apply_1q_host(std::vector<cplx>& phi, const mat2& m, int q) {
    const std::size_t half = phi.size() >> 1;
    cplx* s = phi.data();
    for (std::size_t tt = 0; tt < half; ++tt) {
        std::size_t i0, i1;
        pair_index(tt, q, i0, i1);
        apply2x2(s, i0, i1, m[0], m[1], m[2], m[3]);
    }
}
}  // namespace

void StateVectorSimulator::apply_gate(const std::vector<cplx>& mat,
                                      const std::vector<int>& targets,
                                      bool validate) {
    const int k = static_cast<int>(targets.size());
    if (k < 1) throw std::invalid_argument("targets が空です。");
    if (k > SV_MAX_K)
        throw std::invalid_argument(
            "汎用ゲートの対象量子ビット数が上限(SV_MAX_K)を超えています。");
    std::vector<char> seen(n_, 0);
    for (int q : targets) {
        check_qubit(q);
        if (seen[q]) throw std::invalid_argument("対象量子ビットが重複しています。");
        seen[q] = 1;
    }
    const std::size_t d = std::size_t(1) << k;
    if (mat.size() != d * d)
        throw std::invalid_argument("ゲート行列の形状が対象量子ビット数と一致しません。");
    if (validate) check_unitary_general(mat, static_cast<int>(d));
    apply_matrix(mat, targets);
}

double StateVectorSimulator::expectation_pauli(const std::string& pauli_str_in) {
    std::string p = pauli_str_in;
    for (char& c : p) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (static_cast<int>(p.size()) != n_)
        throw std::invalid_argument("Pauli 文字列の長さが量子ビット数と一致しません。");

    // P|psi> を host で構成(Python 版: 文字列左端 = qubit(n-1)、q = n-1-i)
    std::vector<cplx> psi = state_host();
    std::vector<cplx> phi = psi;  // コピーに Pauli を作用
    for (int i = 0; i < n_; ++i) {
        char ch = p[i];
        if (ch == 'I') continue;
        int q = n_ - 1 - i;
        apply_1q_host(phi, pauli_mat(ch), q);
    }
    // <psi| (P|psi>) の実部。P は Hermitian なので期待値は理論上実数で、
    // 虚部は数値誤差(~1e-16)。その虚部は破棄して実部のみ返す。
    double re = 0.0;
    for (std::size_t idx = 0; idx < psi.size(); ++idx) {
        cplx v = conj(psi[idx]) * phi[idx];
        re += v.real();
    }
    return re;
}

}  // namespace sv
