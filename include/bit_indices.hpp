// -*- coding: utf-8 -*-
// bit_indices.hpp
// -----------------------------------------------------------------------------
// ★共通中核(HD): 状態ベクトルの添字計算。CPU(OpenMP)版と CUDA 版で完全共有する。
//
// 【ビット順序の規約(Python 版と厳密一致)】
//   状態ベクトルの添字 b を 2 進数とみなし、qubit q のビットは重み 2^q に対応する
//   (little-endian, qubit 0 = 最下位)。よって idx のビット q は (idx >> q) & 1。
//
// 【多量子ビットゲートの target 順序】
//   Python の _apply_gate は状態を (2,)*n テンソルに reshape し、target 軸を末尾に
//   moveaxis してから reshape(rest, 2^k) で畳む。この結果、局所 k ビット添字 b では
//   targets[0] が最上位ビット (MSB)、targets[k-1] が最下位ビット (LSB) になる。
//   compose_index() はこの規約を厳守する。
//
//   なお「どのグループを先に処理するか(rest の列挙順)」は数値結果に影響しない。
//   重要なのは (a) 同一グループが同じ非 target ビットを共有すること、(b) グループ内
//   局所添字 b の target ビット割り当てが上記規約に従うこと、の 2 点のみ。本実装は
//   ゼロビット挿入によりこの 2 点を保証する。
// -----------------------------------------------------------------------------
#ifndef SV_BIT_INDICES_HPP
#define SV_BIT_INDICES_HPP

#include <cstddef>
#include "complex_ops.hpp"  // HD マクロ

namespace sv {

// -----------------------------------------------------------------------------
// 単一量子ビットゲート用: 2^(n-1) 個の独立ペア添字。
//   t を「qubit q 以外のビットが作るインデックス」とみなし、q の位置に 0 を挿入した
//   i0 と、q ビットを 1 にした i1 を返す。i0/i1 は 2x2 行列を作用させるペア。
// -----------------------------------------------------------------------------
HD inline void pair_index(std::size_t t, int q, std::size_t& i0, std::size_t& i1) {
    std::size_t low  = t & ((std::size_t(1) << q) - 1);   // q より下位はそのまま
    std::size_t high = (t >> q) << (q + 1);               // q 以上は 1 ビット上へ
    i0 = high | low;                                      // qubit q = 0
    i1 = i0 | (std::size_t(1) << q);                      // qubit q = 1
}

// -----------------------------------------------------------------------------
// 汎用: 昇順ソート済みの位置集合 sorted_pos[0..k) それぞれに 0 ビットを挿入する。
//   g は残り (n-k) ビットが作るインデックス。返り値は指定位置がすべて 0 の絶対添字
//   (base)。sorted_pos は昇順であること(昇順なら各挿入で下位側の整合が保たれる)。
// -----------------------------------------------------------------------------
HD inline std::size_t insert_zero_bits(std::size_t g, const int* sorted_pos, int k) {
    std::size_t r = g;
    for (int j = 0; j < k; ++j) {
        int p = sorted_pos[j];
        std::size_t lo = r & ((std::size_t(1) << p) - 1);
        std::size_t hi = (r >> p) << (p + 1);
        r = hi | lo;
    }
    return r;
}

// -----------------------------------------------------------------------------
// 局所 k ビット添字 b を絶対添字へ合成する。
//   base: target ビットがすべて 0 の絶対添字(insert_zero_bits の結果)。
//   targets: matrix の入力ビット順序(高位 → 低位)。targets[0] が b の MSB。
// -----------------------------------------------------------------------------
HD inline std::size_t compose_index(std::size_t base, std::size_t b,
                                    const int* targets, int k) {
    std::size_t idx = base;
    for (int m = 0; m < k; ++m) {
        std::size_t bit = (b >> (k - 1 - m)) & std::size_t(1);  // targets[0] = MSB
        idx |= bit << targets[m];
    }
    return idx;
}

}  // namespace sv

#endif  // SV_BIT_INDICES_HPP
