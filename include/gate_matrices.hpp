// -*- coding: utf-8 -*-
// gate_matrices.hpp
// -----------------------------------------------------------------------------
// ゲート行列の定数と生成関数、ユニタリ検証。すべて host 側(回路構築時に評価)。
// Python 版 statevector_simulator.py のゲート定義と厳密一致させる。
//
//   行列は行優先の std::array<cplx,4>(2x2)で保持し、m[0]=(0,0), m[1]=(0,1),
//   m[2]=(1,0), m[3]=(1,1)。gate_apply_core.hpp の apply2x2 に g00,g01,g10,g11 と
//   して渡す。3量子ビットの Toffoli 等は 8x8 行優先の std::array<cplx,64>。
// -----------------------------------------------------------------------------
#ifndef SV_GATE_MATRICES_HPP
#define SV_GATE_MATRICES_HPP

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "complex_ops.hpp"

namespace sv {

using mat2 = std::array<cplx, 4>;   // 行優先 2x2

// ----- 1 量子ビット標準ゲート(2x2)---------------------------------------
inline mat2 I_MAT() { return { cplx(1,0), cplx(0,0), cplx(0,0), cplx(1,0) }; }
inline mat2 X_MAT() { return { cplx(0,0), cplx(1,0), cplx(1,0), cplx(0,0) }; }
inline mat2 Y_MAT() { return { cplx(0,0), cplx(0,-1), cplx(0,1), cplx(0,0) }; }
inline mat2 Z_MAT() { return { cplx(1,0), cplx(0,0), cplx(0,0), cplx(-1,0) }; }
inline mat2 H_MAT() {
    const double s = 1.0 / M_SQRT2;
    return { cplx(s,0), cplx(s,0), cplx(s,0), cplx(-s,0) };
}
inline mat2 S_MAT() { return { cplx(1,0), cplx(0,0), cplx(0,0), cplx(0,1) }; }
inline mat2 T_MAT() {
    return { cplx(1,0), cplx(0,0), cplx(0,0),
             cplx(std::cos(M_PI/4), std::sin(M_PI/4)) };
}

// ----- 回転ゲート ---------------------------------------------------------
// Rx(θ) = exp(-iθ/2 X) = [[c, -i s],[-i s, c]]  (c=cos θ/2, s=sin θ/2)
inline mat2 rx_mat(double theta) {
    double c = std::cos(theta / 2), s = std::sin(theta / 2);
    return { cplx(c,0), cplx(0,-s), cplx(0,-s), cplx(c,0) };
}
// Ry(θ) = [[c, -s],[s, c]]
inline mat2 ry_mat(double theta) {
    double c = std::cos(theta / 2), s = std::sin(theta / 2);
    return { cplx(c,0), cplx(-s,0), cplx(s,0), cplx(c,0) };
}
// Rz(θ) = diag(e^{-iθ/2}, e^{+iθ/2})  ※大域位相まで Python 版と一致(QFT の DFT 一致に必須)
inline mat2 rz_mat(double theta) {
    cplx e(std::cos(theta / 2), std::sin(theta / 2));  // e^{+iθ/2}
    return { conj(e), cplx(0,0), cplx(0,0), e };
}
// 位相ゲート diag(1, e^{iθ})。制御版が QFT の制御位相回転。
inline mat2 phase_mat(double theta) {
    return { cplx(1,0), cplx(0,0), cplx(0,0),
             cplx(std::cos(theta), std::sin(theta)) };
}

// ----- 密制御行列の構築(汎用密パス用)-----------------------------------
// nc 個の制御 + 1 個の標的からなる 2^(nc+1) × 2^(nc+1) の密な制御ゲート行列。
// 全制御ビットが 1(局所添字の上位 nc ビットが全て 1)のブロックにだけ 2x2 の m を
// 置き、それ以外は恒等。ビット順序は [controls..., target](controls が上位=MSB、
// target が最下位=LSB)で、apply_matrix の targets[0]=MSB 規約と一致する。
//   例) nc=1: 4x4 の右下 2x2 ブロックに m(Python の controlled と同じ)
//       nc=2: 8x8 の右下 2x2 ブロックに m(Toffoli 相当)
inline std::vector<cplx> make_controlled_dense(const mat2& m, int nc) {
    const std::size_t d = std::size_t(1) << (nc + 1);
    std::vector<cplx> full(d * d, cplx(0, 0));
    for (std::size_t i = 0; i < d; ++i) full[i * d + i] = cplx(1, 0);  // 単位行列
    const std::size_t b = d - 2;   // 全制御=1 の最下位 2x2 ブロック先頭
    full[(b + 0) * d + (b + 0)] = m[0];
    full[(b + 0) * d + (b + 1)] = m[1];
    full[(b + 1) * d + (b + 0)] = m[2];
    full[(b + 1) * d + (b + 1)] = m[3];
    return full;
}

// ----- ユニタリ検証(U† U ≈ I)-------------------------------------------
// Python の check_unitary 相当。2x2 に限定(ユーザー定義 1 量子ビット行列の検証用)。
inline void check_unitary(const mat2& m, double atol = 1e-10) {
    // (U† U)[i][j] = Σ_k conj(U[k][i]) U[k][j]
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            cplx acc(0, 0);
            for (int k = 0; k < 2; ++k) {
                acc += conj(m[k * 2 + i]) * m[k * 2 + j];
            }
            cplx expected = (i == j) ? cplx(1, 0) : cplx(0, 0);
            if (std::abs(acc.real() - expected.real()) > atol ||
                std::abs(acc.imag() - expected.imag()) > atol) {
                throw std::invalid_argument(
                    "matrix はユニタリ行列ではありません(状態のノルムが崩れます)。");
            }
        }
    }
}

}  // namespace sv

#endif  // SV_GATE_MATRICES_HPP
