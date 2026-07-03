// -*- coding: utf-8 -*-
// entropy.cpp
// -----------------------------------------------------------------------------
// バックエンド非依存のもつれ解析: 縮約密度行列とエンタングルメントエントロピー。
// host コピーで ρ_A = M M† を構成し、eigen_small.hpp の Hermitian 固有値で
// エントロピーを計算する(小行列なので LAPACK 不要)。
//
//   Python 版と一致: qubits[0] が ρ_A の最上位ビット、ρ_A[a][a'] = Σ_b M[a,b] conj(M[a',b])。
// -----------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "simulator.hpp"
#include "bit_indices.hpp"
#include "eigen_small.hpp"

namespace sv {

std::vector<cplx> StateVectorSimulator::reduced_density_matrix(
    const std::vector<int>& qubits) {
    const int k = static_cast<int>(qubits.size());
    if (k < 1) throw std::invalid_argument("qubits が空です。");
    std::vector<char> seen(n_, 0);
    for (int q : qubits) {
        check_qubit(q);
        if (seen[q]) throw std::invalid_argument("量子ビットが重複しています。");
        seen[q] = 1;
    }

    std::vector<cplx> psi = state_host();
    std::vector<int> sortedA = qubits;
    std::sort(sortedA.begin(), sortedA.end());

    const std::size_t dA = std::size_t(1) << k;          // 2^|A|
    const std::size_t dB = dim_ >> k;                    // 2^|B|

    // M[a][g] = state[ compose_index(base(g), a) ]  (a: A の局所添字、qubits[0]=MSB)
    std::vector<cplx> M(dA * dB);
    for (std::size_t g = 0; g < dB; ++g) {
        std::size_t base = insert_zero_bits(g, sortedA.data(), k);
        for (std::size_t a = 0; a < dA; ++a) {
            std::size_t full = compose_index(base, a, qubits.data(), k);
            M[a * dB + g] = psi[full];
        }
    }

    // ρ[a][a'] = Σ_g M[a][g] conj(M[a'][g])
    std::vector<cplx> rho(dA * dA, cplx(0.0, 0.0));
    for (std::size_t a = 0; a < dA; ++a) {
        for (std::size_t ap = 0; ap < dA; ++ap) {
            cplx acc(0.0, 0.0);
            for (std::size_t g = 0; g < dB; ++g) {
                acc += M[a * dB + g] * conj(M[ap * dB + g]);
            }
            rho[a * dA + ap] = acc;
        }
    }
    return rho;
}

double StateVectorSimulator::entanglement_entropy(const std::vector<int>& qubits) {
    std::vector<cplx> rho = reduced_density_matrix(qubits);
    const int d = static_cast<int>(std::size_t(1) << qubits.size());
    std::vector<double> ev = eigvalsh(rho, d);

    double S = 0.0;
    for (double lam : ev) {
        double x = std::min(1.0, std::max(0.0, lam));  // clip [0,1]
        if (x > 1e-15) S -= x * std::log2(x);
    }
    return S;
}

}  // namespace sv
