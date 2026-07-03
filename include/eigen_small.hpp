// -*- coding: utf-8 -*-
// eigen_small.hpp
// -----------------------------------------------------------------------------
// 小さな Hermitian 行列の固有値計算(LAPACK 不要)。エンタングルメントエントロピー
// 用に縮約密度行列 ρ_A(2^|A| × 2^|A|、通常 2〜4 次元)の実固有値を求める。
//
//   - d == 1 : そのまま対角成分。
//   - d == 2 : 閉形式  λ± = (a+d)/2 ± sqrt(((a-d)/2)^2 + |w|^2)。
//   - d >= 3 : 複素 Hermitian 用の循環 Jacobi 法(値のみ)。小行列なので数スイープで収束。
//
//   固有値は昇順で返す。ρ_A は Hermitian かつ半正定・トレース 1 なので固有値は実数。
// -----------------------------------------------------------------------------
#ifndef SV_EIGEN_SMALL_HPP
#define SV_EIGEN_SMALL_HPP

#include <algorithm>
#include <cmath>
#include <vector>
#include "complex_ops.hpp"

namespace sv {

// A は行優先の d×d Hermitian 行列(コピーを受け取り破壊的に対角化する)。
inline std::vector<double> eigvalsh(std::vector<cplx> A, int d,
                                    double tol = 1e-15, int max_sweeps = 100) {
    std::vector<double> ev;
    if (d == 1) {
        ev.push_back(A[0].real());
        return ev;
    }
    if (d == 2) {
        double a = A[0].real();
        double dd = A[3].real();
        double w2 = abs2(A[1]);                     // |A[0][1]|^2
        double mean = (a + dd) / 2.0;
        double diff = (a - dd) / 2.0;
        double root = std::sqrt(diff * diff + w2);
        ev.push_back(mean - root);
        ev.push_back(mean + root);
        return ev;
    }

    // ----- 一般: 複素 Hermitian の循環 Jacobi 法 -----
    // 注: 収束は「非対角成分の二乗和 off < tol^2」で判定する。想定用途(ρ_A は
    // 通常 d<=16 程度)なら数スイープで収束する。d が大きく max_sweeps 内に
    // off が tol^2 未満へ落ちない場合は近似固有値が返る(呼び出し側の
    // entanglement_entropy は [0,1] クリップで軽微な誤差を吸収する)。
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < d; ++p)
            for (int q = p + 1; q < d; ++q)
                off += abs2(A[p * d + q]);
        if (off < tol * tol) break;

        for (int p = 0; p < d; ++p) {
            for (int q = p + 1; q < d; ++q) {
                cplx apq = A[p * d + q];
                double r = std::sqrt(abs2(apq));
                if (r < 1e-300) continue;

                double phi = std::atan2(apq.imag(), apq.real());  // apq = r e^{iφ}
                double app = A[p * d + p].real();
                double aqq = A[q * d + q].real();

                // 実対称 [[app, r],[r, aqq]] を回す Jacobi 角(数値安定形)
                double t;  // tan θ
                double denom = aqq - app;
                if (denom == 0.0) {
                    t = 1.0;
                } else {
                    double tau = denom / (2.0 * r);
                    double sign = (tau >= 0.0) ? 1.0 : -1.0;
                    t = sign / (std::abs(tau) + std::sqrt(tau * tau + 1.0));
                }
                double c = 1.0 / std::sqrt(t * t + 1.0);
                double s = t * c;

                cplx eip(std::cos(phi), std::sin(phi));  // e^{iφ}
                cplx eim = conj(eip);                    // e^{-iφ}

                // G: 単位行列に (p,q) の 2x2 ブロックだけ以下を埋めたユニタリ。
                //   G[p][p]=c, G[p][q]=s e^{iφ}, G[q][p]=-s e^{-iφ}, G[q][q]=c
                // A <- G† A G を列更新 → 行更新 の順で適用する。

                // (1) 列更新: A[:,p], A[:,q]
                for (int i = 0; i < d; ++i) {
                    cplx aip = A[i * d + p];
                    cplx aiq = A[i * d + q];
                    A[i * d + p] = c * aip + (-s * eim) * aiq;
                    A[i * d + q] = (s * eip) * aip + c * aiq;
                }
                // (2) 行更新: A[p,:], A[q,:]
                for (int j = 0; j < d; ++j) {
                    cplx apj = A[p * d + j];
                    cplx aqj = A[q * d + j];
                    A[p * d + j] = c * apj + (-s * eip) * aqj;
                    A[q * d + j] = (s * eim) * apj + c * aqj;
                }
            }
        }
    }

    ev.reserve(d);
    for (int i = 0; i < d; ++i) ev.push_back(A[i * d + i].real());
    std::sort(ev.begin(), ev.end());
    return ev;
}

}  // namespace sv

#endif  // SV_EIGEN_SMALL_HPP
