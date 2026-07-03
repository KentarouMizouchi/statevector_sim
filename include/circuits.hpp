// -*- coding: utf-8 -*-
// circuits.hpp
// -----------------------------------------------------------------------------
// 代表的な量子回路・アルゴリズム(バックエンド非依存)。Python 版の
// bell_state / ghz_state / qft に対応する。
// -----------------------------------------------------------------------------
#ifndef SV_CIRCUITS_HPP
#define SV_CIRCUITS_HPP

#include <vector>
#include "simulator.hpp"

namespace sv {

// Bell 状態 (|00> + |11>)/√2 を生成して返す(呼び出し側が delete する)。
StateVectorSimulator* bell_state();

// n 量子ビットの GHZ 状態 (|0...0> + |1...1>)/√2 を生成して返す。
StateVectorSimulator* ghz_state(int n);

// 量子フーリエ変換(QFT)を sim の指定量子ビットに適用する。
// qubits が空なら全量子ビット。ビット順序規約は Python 版と一致。
void qft(StateVectorSimulator& sim, const std::vector<int>& qubits = {});

}  // namespace sv

#endif  // SV_CIRCUITS_HPP
