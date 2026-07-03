# -*- coding: utf-8 -*-
"""statevector_simulator.py の検証テスト(numpy のみ、pytest 実行)。

  1. 正規化保存          → 任意ゲート列でも Σ|c|^2 = 1
  2. ゲートの対合性      → X·X = I, H·H = I(状態が元に戻る)
  3. Bell / GHZ 状態     → もつれ状態の確率分布
  4. CNOT / Toffoli      → 真理値表どおりの基底反転
  5. 回転・期待値        → Rx(π)=X 相当、Pauli 期待値の符号
  6. QFT                 → 基底状態 → 一様分布
  7. 測定サンプリング    → 固定 seed で理論値近傍
"""
import numpy as np
from statevector_simulator import (
    StateVectorSimulator, bell_state, ghz_state, qft, X_MAT, H_MAT,
)


def test_normalization_preserved():
    """ランダムなゲート列を適用しても状態は規格化されたまま。"""
    sim = StateVectorSimulator(3)
    sim.h(0); sim.rx(0.7, 1); sim.cx(0, 2); sim.t(1); sim.ccx(0, 1, 2)
    norm = np.sum(sim.probabilities())
    print(f"[1] 正規化 Σ|c|^2 = {norm:.12f}")
    np.testing.assert_allclose(norm, 1.0, atol=1e-12)


def test_gate_involution():
    """X·X = I, H·H = I:同じゲートを 2 回かけると元の状態に戻る。"""
    sim = StateVectorSimulator(1)
    sim.x(0); sim.x(0)
    np.testing.assert_allclose(sim.state, [1, 0], atol=1e-12)

    sim.reset()
    sim.h(0); sim.h(0)
    np.testing.assert_allclose(sim.state, [1, 0], atol=1e-12)


def test_bell_state():
    """Bell 状態は |00> と |11> がそれぞれ確率 1/2、|01>/|10> は 0。"""
    probs = bell_state().probabilities()
    print(f"[3] Bell 確率 = {np.round(probs, 3)}")
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-12)


def test_ghz_state():
    """GHZ(3) は |000> と |111> がそれぞれ確率 1/2。"""
    probs = ghz_state(3).probabilities()
    expected = np.zeros(8)
    expected[0] = expected[7] = 0.5
    np.testing.assert_allclose(probs, expected, atol=1e-12)


def test_cnot_truth_table():
    """CNOT 真理値表:制御=1 でターゲット反転、制御=0 で不変。"""
    # |10> (qubit1=1, qubit0=0) を制御 qubit0... ここでは control=1, target=0
    sim = StateVectorSimulator(2)
    sim.x(1)              # qubit1 = 1
    sim.cx(1, 0)          # control=qubit1=1 → qubit0 を反転 → |11>
    np.testing.assert_allclose(sim.probabilities(), [0, 0, 0, 1], atol=1e-12)

    sim.reset()
    sim.cx(1, 0)          # control=qubit1=0 → 不変 → |00>
    np.testing.assert_allclose(sim.probabilities(), [1, 0, 0, 0], atol=1e-12)


def test_toffoli_truth_table():
    """Toffoli:|110> -> |111>(両制御が 1 のときだけ反転)。"""
    sim = StateVectorSimulator(3)
    sim.x(2); sim.x(1)        # qubit2=1, qubit1=1 → 状態 |110> (整数 6)
    sim.ccx(2, 1, 0)          # → |111> (整数 7)
    probs = sim.probabilities()
    assert np.argmax(probs) == 7
    np.testing.assert_allclose(probs[7], 1.0, atol=1e-12)

    sim.reset()
    sim.x(2)                  # qubit2=1, qubit1=0 → 制御不成立
    sim.ccx(2, 1, 0)
    assert np.argmax(sim.probabilities()) == 4   # |100> のまま


def test_rx_pi_equals_x():
    """Rx(π) は大域位相を除いて X と同じ作用(|0> -> |1>)。"""
    sim = StateVectorSimulator(1)
    sim.rx(np.pi, 0)
    np.testing.assert_allclose(sim.probabilities(), [0, 1], atol=1e-12)


def test_pauli_expectation():
    """期待値: <Z> は |0>で+1 / |1>で-1、H|0> に対する <X> = +1。"""
    sim = StateVectorSimulator(1)
    assert abs(sim.expectation_pauli("Z") - 1.0) < 1e-12     # |0>
    sim.x(0)
    assert abs(sim.expectation_pauli("Z") + 1.0) < 1e-12     # |1>
    sim.reset(); sim.h(0)
    assert abs(sim.expectation_pauli("X") - 1.0) < 1e-12     # |+>


def test_qft_uniform():
    """QFT は基底状態 |000> を全基底等確率(1/8)に写す。"""
    sim = StateVectorSimulator(3)
    qft(sim)              # 入力 |000>
    probs = sim.probabilities()
    print(f"[6] QFT(|000>) 確率 = {np.round(probs, 4)}")
    np.testing.assert_allclose(probs, np.full(8, 1 / 8), atol=1e-12)


def test_qft_matches_dft():
    """QFT が全基底入力で離散フーリエ変換 (1/√N) e^{2πi xy/N} と一致すること。

    |000> だけでは位相回転を検証できないため、全 2^n 入力を DFT 行列と突き合わせる。
    """
    n = 3
    N = 2 ** n
    # little-endian 基底での標準 QFT 行列  F[y, x] = (1/√N) e^{2πi x y / N}
    F = np.array([[np.exp(2j * np.pi * x * y / N) for x in range(N)]
                  for y in range(N)]) / np.sqrt(N)
    for x in range(N):
        sim = StateVectorSimulator(n)
        for q in range(n):           # 入力 |x> を little-endian で準備
            if (x >> q) & 1:
                sim.x(q)
        qft(sim)
        np.testing.assert_allclose(sim.state, F[:, x], atol=1e-12,
                                   err_msg=f"QFT が入力 x={x} で DFT と一致しません")


def test_entanglement_entropy_bell():
    """Bell 状態は最大もつれ:片方の縮約密度行列が完全混合(エントロピー = 1)。"""
    bell = bell_state()
    rho = bell.reduced_density_matrix(0)
    np.testing.assert_allclose(rho, np.eye(2) * 0.5, atol=1e-12)   # 完全混合
    assert abs(bell.entanglement_entropy(0) - 1.0) < 1e-12
    assert abs(bell.entanglement_entropy(1) - 1.0) < 1e-12         # 対称


def test_entanglement_entropy_product_state():
    """積状態(H|0>⊗|0>)は分離可能:エントロピー = 0。"""
    sim = StateVectorSimulator(2)
    sim.h(1)
    assert abs(sim.entanglement_entropy(0)) < 1e-12
    assert abs(sim.entanglement_entropy(1)) < 1e-12


def test_reduced_density_matrix_trace_and_purity():
    """縮約密度行列は Tr=1 のエルミート行列。純粋状態なら部分系トレースで純度が低下。"""
    sim = StateVectorSimulator(3)
    sim.h(0); sim.cx(0, 1); sim.t(2)        # qubit0-1 がもつれ、qubit2 は分離
    rho = sim.reduced_density_matrix([0, 1])
    np.testing.assert_allclose(np.trace(rho).real, 1.0, atol=1e-12)
    np.testing.assert_allclose(rho, rho.conj().T, atol=1e-12)       # エルミート
    # 分離している qubit2 のエントロピーは 0
    assert abs(sim.entanglement_entropy(2)) < 1e-12


def test_sample_counts_nondestructive():
    """sample_counts は固定 seed で |00>/|11> がほぼ半々、かつ状態を壊さない。"""
    bell = bell_state()
    counts = bell.sample_counts(shots=10000, seed=42)
    print(f"[7] Bell サンプリング = {counts}")
    assert set(counts.keys()) <= {"00", "11"}
    assert abs(counts.get("00", 0) - 5000) < 300
    assert abs(counts.get("11", 0) - 5000) < 300
    # 非破壊:サンプリング後も元の重ね合わせが保たれている
    np.testing.assert_allclose(bell.probabilities(), [0.5, 0, 0, 0.5], atol=1e-12)


def test_measure_collapse():
    """measure(collapse=True) は単一結果を返し、状態をその基底へ収縮させる。"""
    bell = bell_state()
    outcome = bell.measure(seed=0)
    assert outcome in ("00", "11")
    # 収縮後は観測した基底のみ確率 1(再測定すると必ず同じ結果)
    assert bell.is_normalized()
    idx = int(outcome, 2)
    expected = np.zeros(4); expected[idx] = 1.0
    np.testing.assert_allclose(bell.probabilities(), expected, atol=1e-12)
    assert bell.measure(seed=123) == outcome      # 収縮済みなので不変

    # collapse=False なら状態は不変
    sup = bell_state()
    sup.measure(seed=1, collapse=False)
    np.testing.assert_allclose(sup.probabilities(), [0.5, 0, 0, 0.5], atol=1e-12)


def test_norm_and_is_normalized():
    """norm/is_normalized:ユニタリ操作後もノルム 1、手動で崩すと検知できる。"""
    sim = StateVectorSimulator(2)
    sim.h(0).cx(0, 1).ry(0.9, 1)        # メソッドチェーン
    assert abs(sim.norm() - 1.0) < 1e-12
    assert sim.is_normalized()
    sim.state = sim.state * 2.0          # 強制的に規格化を破壊
    assert not sim.is_normalized()


def test_unitary_validation():
    """u()/controlled() は非ユニタリ行列を弾き、validate=False で素通しできる。"""
    sim = StateVectorSimulator(2)
    bad = np.array([[1, 0], [0, 2]], dtype=complex)   # 非ユニタリ
    try:
        sim.u(bad, 0)
        assert False, "非ユニタリ行列で例外が出ませんでした"
    except ValueError:
        pass
    try:
        sim.controlled(bad, 0, 1)
        assert False, "非ユニタリ制御行列で例外が出ませんでした"
    except ValueError:
        pass
    # validate=False なら検証をスキップ(ノルムは崩れる)
    sim.h(0)                              # qubit0 に |1> 成分を作る
    sim.u(bad, 0, validate=False)         # |1> 成分が 2 倍 → ノルムが 1 を超える
    assert not sim.is_normalized()


def test_apply_gate_validation():
    """不正な量子ビット指定で例外が出ること。"""
    sim = StateVectorSimulator(2)
    for bad in (lambda: sim.x(5), lambda: sim.cx(0, 0)):
        try:
            bad()
            assert False, "例外が送出されませんでした"
        except ValueError:
            pass
