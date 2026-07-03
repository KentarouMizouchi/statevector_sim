// -*- coding: utf-8 -*-
// circuits.cpp
// -----------------------------------------------------------------------------
// bell_state / ghz_state / qft の実装(バックエンド非依存)。Python 版の回路と
// ゲート順序・ビット順序規約を厳密一致させる。
// -----------------------------------------------------------------------------
#include <cmath>
#include <stdexcept>
#include <vector>

#include "circuits.hpp"
#include "gate_matrices.hpp"

namespace sv {

StateVectorSimulator* bell_state() {
    StateVectorSimulator* sim = make_simulator(2);
    sim->h(0);        // qubit 0 を重ね合わせに
    sim->cx(0, 1);    // qubit 0 を制御に qubit 1 を反転 → 量子もつれ
    return sim;
}

StateVectorSimulator* ghz_state(int n) {
    StateVectorSimulator* sim = make_simulator(n);
    sim->h(0);
    for (int q = 0; q < n - 1; ++q) sim->cx(q, q + 1);
    return sim;
}

void qft(StateVectorSimulator& sim, const std::vector<int>& qubits_in) {
    std::vector<int> qubits = qubits_in;
    if (qubits.empty())
        for (int q = 0; q < sim.n(); ++q) qubits.push_back(q);

    // ゲートを 1 つでも適用する前に全 qubit を検証する。範囲外・重複があれば
    // ここで throw し、状態が部分的に変更されたまま抜けることを防ぐ。
    std::vector<char> seen(sim.n(), 0);
    for (int q : qubits) {
        sim.check_qubit(q);  // 範囲外なら throw(seen[q] へのアクセス前に弾かれる)
        if (seen[q]) throw std::invalid_argument("QFT: 量子ビットが重複しています。");
        seen[q] = 1;
    }

    const int m = static_cast<int>(qubits.size());
    // order = reversed(qubits): 高位ビット(教科書 QFT の先頭ワイヤ)から処理
    std::vector<int> order(qubits.rbegin(), qubits.rend());

    for (int j = 0; j < m; ++j) {
        sim.h(order[j]);
        for (int k = j + 1; k < m; ++k) {
            double theta = 2.0 * M_PI / std::pow(2.0, k - j + 1);
            sim.controlled(phase_mat(theta), order[k], order[j], /*validate=*/false);
        }
    }
    // ビット順序の反転(SWAP = CNOT 3 回)
    for (int j = 0; j < m / 2; ++j) {
        int a = order[j], b = order[m - 1 - j];
        sim.cx(a, b);
        sim.cx(b, a);
        sim.cx(a, b);
    }
}

}  // namespace sv
