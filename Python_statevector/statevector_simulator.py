# -*- coding: utf-8 -*-
"""
状態ベクトル(State Vector)法による量子回路シミュレータ(スクラッチ実装)

量子計算で最も基本的なシミュレーション方式である「状態ベクトル法」を、
外部の量子計算ライブラリ(Qiskit 等)に依存せず numpy のみで実装した教育用コード。

  - n 量子ビットの状態は 2^n 次元の複素ベクトル |psi> で完全に表される。
        |psi> = Σ_b  c_b |b>      (b は n ビットの基底状態、Σ|c_b|^2 = 1)
  - 各ゲートは状態ベクトルへのユニタリ変換 |psi> -> U|psi> として作用する。

【効率のポイント】
  1 量子ビットゲート U(2x2)を n 量子ビット系に作用させるとき、素朴には
  2^n × 2^n の巨大行列 (I⊗...⊗U⊗...⊗I) を作ってかけ算するが、これは O(4^n)。
  本実装では状態を (2,)*n 形状のテンソルに reshape し、対象ビットの軸だけを末尾に
  集めてから小さなゲート行列(2x2)を右から行列積で掛ける。これにより 1 量子ビット
  ゲートは O(2^n) で済む。
  これが「状態ベクトル法」が実機規模(〜数十量子ビット)まで使える理由である。

【ビット順序の規約】
  状態ベクトルの添字 b を 2 進数 b_{n-1} ... b_1 b_0 とみなし、
  qubit q のビットは「重み 2^q」に対応する(qubit 0 が最下位ビット = little-endian)。
  テンソル reshape 後は axis 0 が qubit (n-1)、axis (n-1) が qubit 0 に対応するため、
  内部では axis = (n - 1 - q) で対象軸を扱う。
"""

import numpy as np


# ===========================================================================
# 1. ゲート行列(モジュール定数)
# ===========================================================================
# 1 量子ビットゲート(2x2)
I_MAT = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X_MAT = np.array([[0, 1], [1, 0]], dtype=np.complex128)            # Pauli-X (NOT)
Y_MAT = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)         # Pauli-Y
Z_MAT = np.array([[1, 0], [0, -1]], dtype=np.complex128)           # Pauli-Z
H_MAT = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)   # Hadamard
S_MAT = np.array([[1, 0], [0, 1j]], dtype=np.complex128)           # 位相 π/2
T_MAT = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)  # π/4

# Pauli 文字 → 行列(期待値計算で使用)
_PAULI = {"I": I_MAT, "X": X_MAT, "Y": Y_MAT, "Z": Z_MAT}


def rx_mat(theta):
    """X 軸まわりの回転 Rx(θ) = exp(-i θ/2 X)。"""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def ry_mat(theta):
    """Y 軸まわりの回転 Ry(θ) = exp(-i θ/2 Y)。"""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def rz_mat(theta):
    """Z 軸まわりの回転 Rz(θ) = exp(-i θ/2 Z)。"""
    e = np.exp(1j * theta / 2)
    return np.array([[np.conj(e), 0], [0, e]], dtype=np.complex128)


def phase_mat(theta):
    """位相ゲート diag(1, e^{iθ})。制御版が QFT の制御位相回転になる。"""
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=np.complex128)


def check_unitary(matrix, atol=1e-10):
    """matrix がユニタリ行列(U† U = I)かを検証する。違反なら ValueError。"""
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("ゲート行列は正方行列である必要があります。")
    eye = np.eye(matrix.shape[0], dtype=np.complex128)
    if not np.allclose(matrix.conj().T @ matrix, eye, atol=atol):
        raise ValueError("matrix はユニタリ行列ではありません(状態のノルムが崩れます)。")


# ===========================================================================
# 2. 状態ベクトルシミュレータ本体
# ===========================================================================
class StateVectorSimulator:
    """n 量子ビットの状態ベクトルを保持し、ゲート適用・測定を行うシミュレータ。"""

    def __init__(self, n_qubits):
        if n_qubits < 1:
            raise ValueError("n_qubits は 1 以上である必要があります。")
        self.n = int(n_qubits)
        self.reset()

    # ----- 状態管理 --------------------------------------------------------
    def reset(self):
        """状態を |00...0> に初期化する。"""
        self.state = np.zeros(2 ** self.n, dtype=np.complex128)
        self.state[0] = 1.0
        return self

    # ----- 汎用ゲート適用(全ゲートの基盤)--------------------------------
    def _apply_gate(self, matrix, targets):
        """k 量子ビットゲート行列 (2^k × 2^k) を targets で指定した量子ビットに適用する。

        状態を (2,)*n テンソルに reshape し、対象軸だけを末尾に集めて行列を縮約する。
        targets は matrix の入力ビット順序(高位 → 低位)に対応する。
        """
        targets = list(targets)
        k = len(targets)
        if matrix.shape != (2 ** k, 2 ** k):
            raise ValueError("ゲート行列の形状が対象量子ビット数と一致しません。")
        for q in targets:
            if not 0 <= q < self.n:
                raise ValueError(f"量子ビット番号が範囲外です: {q}")
        if len(set(targets)) != k:
            raise ValueError("対象量子ビットが重複しています。")

        # qubit q  ->  テンソル軸 (n - 1 - q)
        axes = [self.n - 1 - q for q in targets]
        psi = self.state.reshape((2,) * self.n)

        # 対象軸を末尾に移動 → (..., 2^k) に畳んでゲート行列を右からかける
        psi = np.moveaxis(psi, axes, range(self.n - k, self.n))
        rest = 2 ** (self.n - k)
        psi = psi.reshape(rest, 2 ** k)
        # gate 行列 G に対し out[i,b'] = Σ_b psi[i,b] G[b',b]  =>  psi @ G^T
        psi = psi @ matrix.T
        psi = psi.reshape((2,) * self.n)
        psi = np.moveaxis(psi, range(self.n - k, self.n), axes)

        self.state = psi.reshape(-1)
        return self

    # ----- 1 量子ビットゲート ---------------------------------------------
    def u(self, matrix, q, validate=True):
        """任意の 2x2 ユニタリ行列 matrix を量子ビット q に適用する。

        validate=True(既定)で行列がユニタリかを検証する。非ユニタリ行列を渡すと
        状態のノルムが崩れるため、ユーザー定義の行列では検証を推奨。組み込みの標準
        ゲートはユニタリであることが自明なので validate=False で呼ぶ。
        """
        matrix = np.asarray(matrix, dtype=np.complex128)
        if validate:
            check_unitary(matrix)
        return self._apply_gate(matrix, [q])

    def x(self, q): return self.u(X_MAT, q, validate=False)
    def y(self, q): return self.u(Y_MAT, q, validate=False)
    def z(self, q): return self.u(Z_MAT, q, validate=False)
    def h(self, q): return self.u(H_MAT, q, validate=False)
    def s(self, q): return self.u(S_MAT, q, validate=False)
    def t(self, q): return self.u(T_MAT, q, validate=False)
    def rx(self, theta, q): return self.u(rx_mat(theta), q, validate=False)
    def ry(self, theta, q): return self.u(ry_mat(theta), q, validate=False)
    def rz(self, theta, q): return self.u(rz_mat(theta), q, validate=False)
    def phase(self, theta, q): return self.u(phase_mat(theta), q, validate=False)

    # ----- 制御ゲート ------------------------------------------------------
    def controlled(self, matrix, control, target, validate=True):
        """制御 1 量子ビットゲート。control=1 のときだけ target に matrix を作用させる。

        2 量子ビット行列 (control を高位、target を低位) として構成して適用する:
            |0><0| ⊗ I  +  |1><1| ⊗ matrix
        validate=True(既定)でターゲット行列 matrix がユニタリかを検証する。
        """
        matrix = np.asarray(matrix, dtype=np.complex128)
        if validate:
            check_unitary(matrix)
        full = np.eye(4, dtype=np.complex128)
        full[2:, 2:] = matrix          # control=1 のブロックだけ matrix に置換
        return self._apply_gate(full, [control, target])

    def cx(self, control, target):
        """CNOT(制御 NOT)。"""
        return self.controlled(X_MAT, control, target, validate=False)

    def cz(self, control, target):
        """制御 Z。"""
        return self.controlled(Z_MAT, control, target, validate=False)

    def ccx(self, c1, c2, target):
        """Toffoli(CCX)。c1=c2=1 のときだけ target を反転する。"""
        # 3 量子ビット行列 (c1, c2, target の順)。|11>_{c1c2} のブロックだけ X。
        full = np.eye(8, dtype=np.complex128)
        full[6:, 6:] = X_MAT           # c1=c2=1 (上位 2 ビット = 11) のブロック
        return self._apply_gate(full, [c1, c2, target])

    # ----- ノルム / 規格化 -------------------------------------------------
    def norm(self):
        """状態ベクトルのノルム <psi|psi>(理想は 1.0)。"""
        return float(np.vdot(self.state, self.state).real)

    def is_normalized(self, atol=1e-10):
        """状態が規格化されているか(<psi|psi> ≈ 1)を返す。"""
        return abs(self.norm() - 1.0) < atol

    # ----- 観測 ------------------------------------------------------------
    def probabilities(self):
        """各基底状態 |b> の観測確率 |c_b|^2 を長さ 2^n の配列で返す。"""
        return np.abs(self.state) ** 2

    def sample_counts(self, shots=1024, seed=None):
        """計算基底での測定を shots 回サンプリングし、{ビット列: 回数} を返す(非破壊)。

        状態は崩壊させず、確率分布からの統計サンプリングのみを行う。
        ビット列は qubit (n-1) ... qubit 0 の順(状態添字の 2 進表現)。
        実機の「測定して終わり」ではなく「同じ回路を多数回実行した観測ヒストグラム」に相当。
        """
        rng = np.random.default_rng(seed)
        probs = self.probabilities()
        probs = probs / probs.sum()    # 数値誤差の正規化
        outcomes = rng.choice(2 ** self.n, size=shots, p=probs)
        counts = {}
        for o in outcomes:
            key = format(int(o), "0{}b".format(self.n))
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def measure(self, seed=None, collapse=True):
        """計算基底で 1 回の射影測定を行い、観測ビット列(qubit n-1 ... qubit 0)を返す。

        collapse=True(既定)のときは測定後の状態を観測結果 |b> に収縮させる(波束の収縮)。
        統計ヒストグラムが欲しい場合は非破壊の sample_counts() を使う。
        """
        rng = np.random.default_rng(seed)
        probs = self.probabilities()
        probs = probs / probs.sum()
        outcome = int(rng.choice(2 ** self.n, p=probs))
        if collapse:
            self.state = np.zeros_like(self.state)
            self.state[outcome] = 1.0
        return format(outcome, "0{}b".format(self.n))

    def expectation_pauli(self, pauli_str):
        """Pauli 文字列(例 "ZIX")の期待値 <psi| P |psi> を返す。

        pauli_str は左から qubit (n-1), ..., qubit 0 の順に I/X/Y/Z を並べる。
        """
        pauli_str = pauli_str.upper()
        if len(pauli_str) != self.n:
            raise ValueError("Pauli 文字列の長さが量子ビット数と一致しません。")
        if any(ch not in _PAULI for ch in pauli_str):
            raise ValueError("Pauli 文字列は I/X/Y/Z のみで構成してください。")

        # P|psi> を計算(各量子ビットに対応する Pauli を順に適用)
        tmp = StateVectorSimulator(self.n)
        tmp.state = self.state.copy()
        for i, ch in enumerate(pauli_str):
            if ch == "I":
                continue
            q = self.n - 1 - i        # 文字列左端が qubit (n-1)
            tmp.u(_PAULI[ch], q)
        val = np.vdot(self.state, tmp.state)   # <psi| (P|psi>)
        return float(np.real(val))

    # ----- もつれ(エンタングルメント)解析 -------------------------------
    def reduced_density_matrix(self, qubits):
        """指定した量子ビット集合 A の縮約密度行列 ρ_A = Tr_{残り}(|psi><psi|) を返す。

        系を A(指定 qubits)と残り B に分け、状態を行列 M[a, b] に並べ替えて
        ρ_A = M M† で計算する(B の自由度をトレースアウト)。
        返り値は 2^|A| × 2^|A| のエルミート行列。qubits の並び順が ρ_A の
        ビット順序(qubits[0] が最上位)になる。
        """
        if isinstance(qubits, int):
            qubits = [qubits]
        qubits = list(qubits)
        for q in qubits:
            if not 0 <= q < self.n:
                raise ValueError(f"量子ビット番号が範囲外です: {q}")
        if len(set(qubits)) != len(qubits):
            raise ValueError("量子ビットが重複しています。")

        psi = self.state.reshape((2,) * self.n)
        axes = [self.n - 1 - q for q in qubits]            # qubit -> テンソル軸
        k = len(qubits)
        # A の軸を先頭へ集めて (2^|A|, 2^|B|) に整形
        psi = np.moveaxis(psi, axes, range(k)).reshape(2 ** k, -1)
        return psi @ psi.conj().T

    def entanglement_entropy(self, qubits):
        """部分系 A(指定 qubits)と残りの間のエンタングルメントエントロピー(底 2)。

            S(ρ_A) = -Σ λ_i log2 λ_i        (λ_i は ρ_A の固有値)

        0 なら A と残りは分離可能(積状態)、1 量子ビット分割で最大値 1 なら最大もつれ。
        """
        rho = self.reduced_density_matrix(qubits)
        ev = np.clip(np.linalg.eigvalsh(rho).real, 0.0, 1.0)
        ev = ev[ev > 1e-15]                                # log(0) を回避
        return float(-np.sum(ev * np.log2(ev)))


# ===========================================================================
# 3. 代表的な量子回路・アルゴリズムの例
# ===========================================================================
def bell_state():
    """Bell 状態 (|00> + |11>)/√2 を生成して返す。"""
    sim = StateVectorSimulator(2)
    sim.h(0)            # qubit 0 を重ね合わせに
    sim.cx(0, 1)        # qubit 0 を制御に qubit 1 を反転 → 量子もつれ
    return sim


def ghz_state(n):
    """n 量子ビットの GHZ 状態 (|0...0> + |1...1>)/√2 を生成して返す。"""
    sim = StateVectorSimulator(n)
    sim.h(0)
    for q in range(n - 1):
        sim.cx(q, q + 1)
    return sim


def qft(sim, qubits=None):
    """量子フーリエ変換(QFT)を sim の指定量子ビットに適用する。

        QFT|x> = (1/√N) Σ_y exp(2πi x y / N) |y>      (N = 2^m)

    各量子ビットに Hadamard をかけ、後続ビットからの制御位相回転 R_k = diag(1, e^{2πi/2^k})
    を順に適用する。最後に量子ビットの並びを反転(SWAP)して標準的な QFT 順序に整える。

    【ビット順序の注意】
      本シミュレータは little-endian(qubit 0 = 最下位ビット)規約。QFT の教科書回路は
      先頭ワイヤを最上位ビットとして扱うため、ここでは qubits を「高位ビットから」処理する
      (order = qubits を逆順)。これにより状態添字 |x>, |y> の重み付けが他のゲート・
      measure()・期待値計算と一致する。
    """
    if qubits is None:
        qubits = list(range(sim.n))
    m = len(qubits)
    # 例: qubits=[0,1,2] のとき整数 x のビット列は q2 q1 q0(q2 が最上位)。
    # 教科書的 QFT は最上位ビットから処理するので、高位側 = qubits の末尾から処理する。
    order = list(reversed(qubits))         # 高位ビット(qubit m-1)から処理
    for j in range(m):
        sim.h(order[j])
        for k in range(j + 1, m):
            theta = 2 * np.pi / (2 ** (k - j + 1))
            # phase_mat はユニタリが自明なので検証スキップ
            sim.controlled(phase_mat(theta), order[k], order[j], validate=False)
    # ビット順序の反転(SWAP = 3 回の CNOT)
    for j in range(m // 2):
        a, b = order[j], order[m - 1 - j]
        sim.cx(a, b)
        sim.cx(b, a)
        sim.cx(a, b)
    return sim


# ===========================================================================
# 4. デモ
# ===========================================================================
def _print_state(sim, title):
    print(f"\n=== {title} ===")
    probs = sim.probabilities()
    for b in range(2 ** sim.n):
        amp = sim.state[b]
        if abs(amp) > 1e-9:
            label = format(b, "0{}b".format(sim.n))
            print(f"  |{label}>  振幅 = {amp:+.3f}   確率 = {probs[b]:.3f}")


if __name__ == "__main__":
    print("状態ベクトル法 量子回路シミュレータ — デモ")

    # --- Bell 状態 ---
    bell = bell_state()
    _print_state(bell, "Bell 状態 (|00> + |11>)/√2")
    print("  サンプリング (1000 shots):", bell.sample_counts(shots=1000, seed=0))
    print("  規格化されているか:", bell.is_normalized(), "(ノルム =", round(bell.norm(), 6), ")")
    print("  1 回の射影測定 (状態が収縮):", bell.measure(seed=0), "-> 測定後状態",
          format(int(np.argmax(bell.probabilities())), "02b"))
    bell = bell_state()   # 収縮したので再生成
    print("  期待値 <ZZ> =", round(bell.expectation_pauli("ZZ"), 6))
    print("  もつれエントロピー S(qubit0) =", round(bell.entanglement_entropy(0), 6),
          "(1.0 = 最大もつれ)")

    # 比較: 分離可能な積状態 H|0>⊗|0> はエントロピー 0
    prod = StateVectorSimulator(2); prod.h(1)
    print("  参考: 積状態 H|0>⊗|0> の S(qubit0) =",
          round(prod.entanglement_entropy(0), 6), "(0.0 = 分離可能)")

    # --- GHZ 状態 ---
    ghz = ghz_state(3)
    _print_state(ghz, "GHZ 状態 (3 量子ビット)")
    print("  もつれエントロピー S(qubit0) =", round(ghz.entanglement_entropy(0), 6))

    # --- QFT ---
    qsim = StateVectorSimulator(3)
    qsim.x(0)           # 入力 |001> (= 整数 1)
    qft(qsim)
    _print_state(qsim, "QFT(|001>)  — 全基底が等振幅・位相回転")
    print("\n各基底の確率はすべて 1/8 =", round(1 / 8, 4), "(QFT は基底状態を一様分布に写す)")
