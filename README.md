# 状態ベクトル量子回路シミュレータ (C++ / CUDA)

`statevector_simulator.py`(numpy 実装)を C++ に移植し、**GPU(CUDA)並列計算**で
高速化したもの。同一アルゴリズムの **CPU(OpenMP)版**を併置し、CPU 版で数値正当性を
検証する。ビット順序・ゲート規約・数値意味論は Python 版と厳密一致(`atol=1e-12`)。

## 設計の肝: CPU/GPU で数値本体を共有

ゲート適用の「インデックス計算」と「per-element の数値演算」を `__host__ __device__`
対応の共通ヘッダに切り出し、CPU 版(OpenMP)と GPU 版(CUDA)で**完全共有**する。

- `include/complex_ops.hpp` — 倍精度複素数 `sv::cplx`(g++/nvcc 共通の自前 struct)と HD マクロ
- `include/bit_indices.hpp` — `pair_index` / `insert_zero_bits` / `compose_index`(添字計算)
- `include/gate_apply_core.hpp` — `apply2x2` / `apply_matrix_group`(数値本体)

CPU 版はこれらを `#pragma omp parallel for` で、GPU 版は「1 スレッド = 1 ペア/グループ」の
カーネルで呼ぶ。呼ぶ関数が同一なので、**この環境で CPU テストが全通過すれば GPU 版の
per-element ロジックの正当性も担保される**(GPU 固有の未検証点はカーネル起動構成・
reduction・device メモリ管理のみで、それは `make test-gpu` で吸収する)。

`sv::cplx` は g++/nvcc どちらでも同一の struct なので、`.cu` と `.cpp` を混在リンクしても
ABI が食い違わない(nvcc が `.cpp` で `__CUDACC__` を定義するか否かに依存しない)。

## ファイル構成

```
include/   complex_ops.hpp bit_indices.hpp gate_apply_core.hpp
           gate_matrices.hpp eigen_small.hpp simulator.hpp circuits.hpp
src/       statevector_cpu.cpp   (OpenMP バックエンド)
           statevector_gpu.cu    (CUDA バックエンド)
           simulator_common.cpp circuits.cpp sampling.cpp entropy.cpp  (共通)
tests/     test_statevector.cpp  (pytest 相当 + 追加検証・21 ケース)
bench/     main_bench.cpp        (デモ + ベンチマーク)
Makefile
```

## ビルドと実行

### CPU 版(この環境で動作。GPU 不要)

```sh
make test      # pytest 相当のテストをビルド&実行(21 ケース / 379 チェック)
make cpu       # デモ + ベンチ実行体 build/bench_cpu をビルド
./build/bench_cpu            # デモ + n=24 のベンチ(疎特化制御ゲート)
./build/bench_cpu 26 20      # n=26, depth=20 層でベンチ
./build/bench_cpu --demo-only
./build/bench_cpu --dense 24     # 制御ゲートを汎用密行列パスで実行
./build/bench_cpu --compare 22   # 疎特化 vs 汎用密 の時間比較 & 結果一致検証
```

### GPU 版(nvcc のある GPU マシンで)

```sh
make gpu CUARCH=sm_120        # build/bench_gpu をビルド(CUARCH は GPU 世代に合わせる)
make test-gpu CUARCH=sm_120   # GPU バックエンドで同じテストを実行(GPU 正当性チェック)
./build/bench_gpu 28 20      # n=28 の大規模ベンチ
```

`nvcc` が無い環境では `make gpu` / `make test-gpu` は警告を出してスキップし、
`make cpu` / `make test` は常に動作する。

## 対応機能(Python 版と全機能パリティ)

- 1 量子ビットゲート: `x y z h s t rx ry rz phase`、任意 2x2 ユニタリ `u`(ユニタリ検証付き)
- 制御ゲート: `cx cz ccx`、任意制御 `controlled`、汎用 k 量子ビットゲート `apply_gate`
  - **実装切替**: `set_sparse_controlled(bool)` で「疎特化(既定・高速)」と「汎用密行列パス」を
    実行時に選択可能。両者は数値結果が厳密一致(ベンチ実測で疎特化が約 5x 高速)。
- 観測: `norm` `probabilities` `sample_counts` `measure`(波束収縮対応)
- 解析: `expectation_pauli`、`reduced_density_matrix`、`entanglement_entropy`
- 回路: `bell_state` `ghz_state(n)` `qft`

## 制御ゲート: 疎特化 vs 汎用密パス

制御ゲート(`cx` `cz` `ccx` `controlled`)は 2 通りの実装を持ち、`set_sparse_controlled(bool)`
または実行オプション(`--sparse` / `--dense` / `--compare`)で切り替えられる。
**両者は数値結果が厳密一致**する(テスト・ベンチとも最大振幅差 0)。既定は疎特化。

### 何が違うのか

- **疎特化**: 密行列を作らず、「制御ビットが全て 1 の振幅ペア `(i0, i1)`」だけをビット演算で
  列挙し、標的の 2×2 を直接作用させる。制御=0 の恒等部分は**列挙すらしない**。
- **汎用密**: Python 版と同じく密な `2^k × 2^k` 制御行列(全制御=1 のブロックにだけ 2×2 を置いた
  もの)を構築し、汎用ゲート適用 `apply_matrix` で処理する。恒等部分も行列積に含まれる。

### 比較表

| 観点 | 疎特化(既定) | 汎用密パス |
|---|---|---|
| 演算量(nc 制御) | 制御成立ペアのみ ~`O(2^{n-nc})` | グループごと `4^{nc+1}` 積 ≈ **約 4^{nc} 倍** |
| メモリ帯域 | 制御=1 部分空間 `2^{n-nc}` 振幅のみ | **全 `2^n` 振幅**を読み書き |
| 実測速度(n=20, ccx 込み) | 基準(約 5x 速い) | 約 1/5 |
| 制御数の上限 | 実質なし(ビット列挙) | **nc ≤ 5**(`SV_MAX_K=6` = k=nc+1 の上限) |
| GPU オーバーヘッド | カーネル起動のみ | **ゲート毎に `cudaMalloc`/同期**、局所メモリ圧迫 |
| コードの単純さ | ビット演算が複雑・要専用テスト | 行列を作って汎用パス 1 本に集約 |
| 数値精度 | — 両者厳密一致(差 0) — | |

### メリット・デメリット

**疎特化** — ✅ 高速・低帯域・制御数無制限。量子回路で頻出する制御ゲート(CX/CZ/CCX/QFT の
制御位相)を実効作用範囲だけで処理できる。❌ ビット演算(添字合成)が複雑でバグを埋め込みやすく、
汎用密パスとは別系統のコード・テストが要る。

**汎用密** — ✅ 実装が単純で、任意の密ゲートと同じ 1 本のコードに集約でき、疎特化版の
リファレンス(正当性の突き合わせ相手)になる。❌ 恒等部分まで計算するため遅く帯域も食う。
`SV_MAX_K` により制御数に上限があり、GPU ではゲート毎のメモリ確保がオーバーヘッドになる。

**使い分け**: 常用は疎特化(既定)。汎用密は「疎特化の結果検証」「任意密ゲートとの実装統一」の
用途。ワークロードが制御構造を持たない任意密ゲート主体なら、汎用密一本に絞る方が単純で妥当。

## 検証

- `make test`(CPU環境):Python の `test_statevector.py` 相当の全ケースに加え、
  汎用 k-qubit 経路 vs 疎特化 CX の全振幅一致、**疎特化 vs 汎用密パスの厳密一致**、
  複素 Hermitian Jacobi 固有値を検証(計 21 ケース / 379 チェック)。
- `make test-gpu`(GPU 環境):同じテストを GPU バックエンドで実行。CPU 版と同じく
  全通過することで、カーネル起動・reduction・device メモリ管理を含めて検証できる。
