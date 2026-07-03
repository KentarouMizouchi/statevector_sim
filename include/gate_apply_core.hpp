// -*- coding: utf-8 -*-
// gate_apply_core.hpp
// -----------------------------------------------------------------------------
// ★共通中核(HD): ゲート適用の「数値本体」。CPU(OpenMP)版と CUDA 版で完全共有する。
//
//   これらの関数は 1 個のペア/グループ分の演算しか行わない(並列化はしない)。
//   並列化はバックエンドの責務:
//     - CUDA: 1 スレッド = 1 ペア/グループ (blockIdx*blockDim+threadIdx)
//     - CPU : #pragma omp parallel for の 1 反復 = 1 ペア/グループ
//   両者が同一の per-element 関数を呼ぶため、CPU 版テストが通れば GPU 版の数値
//   ロジックも(起動構成を除き)正当であることが担保される。
//
// 【右掛け規約】Python の psi @ matrix.T ⇔ new[b'] = Σ_b matrix[b',b] * old[b]。
//   行優先 mat[r*dim + c] = matrix[r][c] を同じ向きで使う。
// -----------------------------------------------------------------------------
#ifndef SV_GATE_APPLY_CORE_HPP
#define SV_GATE_APPLY_CORE_HPP

#include <cassert>
#include <cstddef>
#include "complex_ops.hpp"
#include "bit_indices.hpp"

namespace sv {

// 汎用ゲートで局所的に確保する振幅バッファの上限。2^SV_MAX_K 個まで(k <= 6)。
static const int SV_MAX_K = 6;

// -----------------------------------------------------------------------------
// 単一量子ビットゲート(2x2)を 1 ペア (i0, i1) に作用させる。
//   new[i0] = g00*old[i0] + g01*old[i1]
//   new[i1] = g10*old[i0] + g11*old[i1]
// -----------------------------------------------------------------------------
template <class C>
HD inline void apply2x2(C* s, std::size_t i0, std::size_t i1,
                        C g00, C g01, C g10, C g11) {
    C a0 = s[i0];
    C a1 = s[i1];
    s[i0] = g00 * a0 + g01 * a1;
    s[i1] = g10 * a0 + g11 * a1;
}

// -----------------------------------------------------------------------------
// 汎用 k 量子ビットゲート(2^k x 2^k)を 1 グループに作用させる。
//   base    : target ビットがすべて 0 の絶対添字(insert_zero_bits の結果)
//   targets : matrix の入力ビット順序(targets[0] = 局所添字の MSB)
//   mat     : 行優先 2^k x 2^k のゲート行列
// 局所に 2^k 個の振幅を読み込み、行列積 new = mat・old を計算して書き戻す。
// -----------------------------------------------------------------------------
template <class C>
HD inline void apply_matrix_group(C* s, std::size_t base,
                                  const int* targets, int k, const C* mat) {
    // 契約: k<=SV_MAX_K(ローカルバッファ in/idx が 2^SV_MAX_K 固定長のため)。
    // 呼び出し側(apply_gate)で検証済みだが、低レベル経路の踏み外しをここでも捕捉。
    assert(k <= SV_MAX_K);
    const int dim = 1 << k;
    C in[1 << SV_MAX_K];
    std::size_t idx[1 << SV_MAX_K];
    for (int b = 0; b < dim; ++b) {
        idx[b] = compose_index(base, static_cast<std::size_t>(b), targets, k);
        in[b] = s[idx[b]];
    }
    for (int r = 0; r < dim; ++r) {
        C acc = C(0.0);
        for (int c = 0; c < dim; ++c) {
            acc += mat[r * dim + c] * in[c];
        }
        s[idx[r]] = acc;
    }
}

}  // namespace sv

#endif  // SV_GATE_APPLY_CORE_HPP
