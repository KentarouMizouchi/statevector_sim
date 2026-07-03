// -*- coding: utf-8 -*-
// complex_ops.hpp
// -----------------------------------------------------------------------------
// 倍精度複素数型 sv::cplx とホスト/デバイス両対応の演算、HD マクロ。
//
// 【設計の肝】
//   sv::cplx は「自前の倍精度複素数 struct」を g++ でも nvcc でも無条件に使う。
//   演算子はすべて HD(nvcc では __host__ __device__、g++ では空)。これにより:
//     - GPU カーネル(statevector_gpu.cu)とホスト側(*.cpp)が同一の型・同一の
//       per-element ロジックを共有できる。
//     - どの翻訳単位を g++/nvcc どちらでコンパイルしても cplx の定義が一致するため、
//       .cu と .cpp を混在リンクしても ABI が食い違わない(nvcc が .cpp で __CUDACC__
//       を定義するか否かに依存しない)。
//
//   状態ベクトル法シミュレータは atol=1e-12 の検証を通すため、複素は必ず倍精度。
//   ※ 標準ライブラリの std::complex は device 非対応のことがあるため使わない。
//     magnitude が必要な箇所は std::abs ではなく sv::abs(cplx) を使うこと。
// -----------------------------------------------------------------------------
#ifndef SV_COMPLEX_OPS_HPP
#define SV_COMPLEX_OPS_HPP

#include <cmath>

// HD: ホスト/デバイス両対応マクロ。nvcc のときだけ __host__ __device__ を付与する。
#ifdef __CUDACC__
  #define HD __host__ __device__
#else
  #define HD
#endif

namespace sv {

struct cplx {
    double re;
    double im;

    HD cplx() : re(0.0), im(0.0) {}
    HD cplx(double r) : re(r), im(0.0) {}
    HD cplx(double r, double i) : re(r), im(i) {}

    HD double real() const { return re; }
    HD double imag() const { return im; }
};

HD inline cplx operator+(cplx a, cplx b) { return cplx(a.re + b.re, a.im + b.im); }
HD inline cplx operator-(cplx a, cplx b) { return cplx(a.re - b.re, a.im - b.im); }
HD inline cplx operator*(cplx a, cplx b) {
    return cplx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
HD inline cplx operator*(double s, cplx a) { return cplx(s * a.re, s * a.im); }
HD inline cplx operator*(cplx a, double s) { return cplx(s * a.re, s * a.im); }
HD inline cplx& operator+=(cplx& a, cplx b) { a.re += b.re; a.im += b.im; return a; }

HD inline cplx conj(cplx a) { return cplx(a.re, -a.im); }
// |z|^2(確率・ノルム計算で使用。平方根不要な場面はこちらを使う)
HD inline double abs2(cplx a) { return a.re * a.re + a.im * a.im; }
// |z|(絶対値。std::abs(std::complex) の代替)
HD inline double abs(cplx a) { return std::sqrt(a.re * a.re + a.im * a.im); }

}  // namespace sv

#endif  // SV_COMPLEX_OPS_HPP
