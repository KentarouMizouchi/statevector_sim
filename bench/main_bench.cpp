// -*- coding: utf-8 -*-
// main_bench.cpp
// -----------------------------------------------------------------------------
// デモ + ベンチマークドライバ。CPU 版は g++、GPU 版は nvcc でビルドされ、同じ
// ソースがリンクするバックエンド(make_simulator/backend_name)に応じて動く。
//
//   使い方:
//     ./bench_cpu               # デモ + n=24 のベンチ(疎特化制御ゲート)
//     ./bench_cpu 26            # n=26 でベンチ
//     ./bench_cpu 26 20         # n=26, depth=20 層
//     ./bench_cpu --demo-only   # デモのみ(Python __main__ 相当の出力)
//     ./bench_cpu --dense       # 制御ゲートを汎用密行列パスで実行
//     ./bench_cpu --sparse      # 制御ゲートを疎特化で実行(既定)
//     ./bench_cpu --compare 26  # 疎特化版と密版を両方実行し、時間比較 & 結果一致検証
// -----------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "simulator.hpp"
#include "circuits.hpp"

using namespace sv;
using Sim = std::unique_ptr<StateVectorSimulator>;

static void print_state(StateVectorSimulator& s, const char* title) {
    std::printf("\n=== %s ===\n", title);
    auto st = s.state_host();
    auto pr = s.probabilities();
    for (std::size_t b = 0; b < s.dim(); ++b) {
        if (sv::abs(st[b]) > 1e-9) {
            std::string label(s.n(), '0');
            for (int i = 0; i < s.n(); ++i)
                label[i] = char('0' + ((b >> (s.n() - 1 - i)) & 1));
            std::printf("  |%s>  振幅 = %+.3f%+.3fi   確率 = %.3f\n",
                        label.c_str(), st[b].real(), st[b].imag(), pr[b]);
        }
    }
}

static void demo() {
    std::printf("状態ベクトル法 量子回路シミュレータ (%s) — デモ\n", backend_name());

    // Bell 状態
    Sim bell(bell_state());
    print_state(*bell, "Bell 状態 (|00> + |11>)/√2");
    auto counts = bell->sample_counts(1000, 0);
    std::printf("  サンプリング (1000 shots):");
    for (auto& kv : counts) std::printf(" %s=%d", kv.first.c_str(), kv.second);
    std::printf("\n  規格化: norm = %.6f\n", bell->norm());
    std::printf("  期待値 <ZZ> = %.6f\n", bell->expectation_pauli("ZZ"));
    std::printf("  もつれエントロピー S(qubit0) = %.6f (1.0 = 最大もつれ)\n",
                bell->entanglement_entropy({0}));

    Sim prod(make_simulator(2));
    prod->h(1);
    std::printf("  参考: 積状態 H|0>⊗|0> の S(qubit0) = %.6f (0.0 = 分離可能)\n",
                prod->entanglement_entropy({0}));

    // GHZ 状態
    Sim ghz(ghz_state(3));
    print_state(*ghz, "GHZ 状態 (3 量子ビット)");
    std::printf("  もつれエントロピー S(qubit0) = %.6f\n", ghz->entanglement_entropy({0}));

    // QFT
    Sim q(make_simulator(3));
    q->x(0);  // 入力 |001>
    qft(*q);
    print_state(*q, "QFT(|001>) — 全基底が等振幅・位相回転");
    std::printf("\n各基底の確率はすべて 1/8 = %.4f\n", 1.0 / 8.0);
}

// 制御ゲートを多用するワークロードを 1 回実行し、経過秒と最終状態を返す。
static double run_workload(int n, int depth, bool sparse, long long& gate_count,
                           std::vector<sv::cplx>* out_state = nullptr) {
    Sim s(make_simulator(n));
    s->set_sparse_controlled(sparse);

    // ウォームアップ(GPU の初回起動コストを除外)
    for (int q = 0; q < n; ++q) s->h(q);
    (void)s->norm();
    s->reset();

    auto t0 = std::chrono::high_resolution_clock::now();
    gate_count = 0;
    for (int d = 0; d < depth; ++d) {
        for (int q = 0; q < n; ++q) { s->h(q); ++gate_count; }
        for (int q = 0; q + 1 < n; ++q) { s->cx(q, q + 1); ++gate_count; }
        for (int q = 0; q + 2 < n; ++q) { s->ccx(q, q + 1, q + 2); ++gate_count; }
        for (int q = 0; q < n; ++q) { s->rz(0.1 * (q + 1), q); ++gate_count; }
    }
    double nrm = s->norm();  // GPU の非同期処理を確実に完了させる
    auto t1 = std::chrono::high_resolution_clock::now();
    (void)nrm;
    if (out_state) *out_state = s->state_host();
    return std::chrono::duration<double>(t1 - t0).count();
}

static void report(const char* mode, int n, double sec, long long gc) {
    if (gc <= 0 || sec <= 0.0) {
        std::printf("[%s] ゲート数=%lld  時間=%.4f 秒  (計測対象なし)\n", mode, gc, sec);
        return;
    }
    double amp_updates = double(gc) * double(std::size_t(1) << n);
    std::printf("[%s] ゲート数=%lld  時間=%.4f 秒  (%.3f ミリ秒/ゲート)  %.1f M振幅更新/秒\n",
                mode, gc, sec, sec / gc * 1e3, amp_updates / sec / 1e6);
}

static void benchmark(int n, int depth, bool sparse) {
    std::printf("\n===== ベンチマーク (%s) =====\n", backend_name());
    std::printf("量子ビット数 n = %d  (状態次元 2^%d = %zu)  層数 depth = %d  制御ゲート=%s\n",
                n, n, (std::size_t(1) << n), depth, sparse ? "疎特化" : "汎用密");
    long long gc = 0;
    double sec = run_workload(n, depth, sparse, gc);
    report(sparse ? "疎特化" : "汎用密", n, sec, gc);
}

// 疎特化版と汎用密版を両方実行し、時間比較 & 全振幅一致を検証。
static void benchmark_compare(int n, int depth) {
    std::printf("\n===== 比較ベンチマーク (%s) =====\n", backend_name());
    std::printf("量子ビット数 n = %d  層数 depth = %d\n", n, depth);

    long long gc_s = 0, gc_d = 0;
    std::vector<sv::cplx> st_s, st_d;
    double sec_s = run_workload(n, depth, /*sparse=*/true, gc_s, &st_s);
    double sec_d = run_workload(n, depth, /*sparse=*/false, gc_d, &st_d);
    report("疎特化", n, sec_s, gc_s);
    report("汎用密", n, sec_d, gc_d);
    if (sec_s > 0.0) std::printf("速度比(密/疎) = %.2fx\n", sec_d / sec_s);

    double maxerr = 0.0;
    for (std::size_t i = 0; i < st_s.size(); ++i) {
        maxerr = std::max(maxerr, sv::abs(st_s[i] - st_d[i]));
    }
    std::printf("結果一致検証: 最大振幅差 = %.3e  → %s\n",
                maxerr, (maxerr < 1e-12) ? "一致 ✓" : "不一致 ✗");
}

int main(int argc, char** argv) {
    bool demo_only = false;
    bool compare = false;
    bool sparse = true;  // 既定は疎特化
    int n = 24, depth = 10;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--demo-only") == 0) demo_only = true;
        else if (std::strcmp(argv[i], "--dense") == 0) sparse = false;
        else if (std::strcmp(argv[i], "--sparse") == 0) sparse = true;
        else if (std::strcmp(argv[i], "--compare") == 0) compare = true;
        else pos.push_back(argv[i]);
    }
    if (pos.size() >= 1) n = std::stoi(pos[0]);
    if (pos.size() >= 2) depth = std::stoi(pos[1]);

    demo();
    if (demo_only) return 0;

    // ベンチは n を使う計算(1<<n など)を行う。範囲外だとシフトが未定義動作に
    // なるため、実行前に検証する。
    if (n < 1 || n > StateVectorSimulator::MAX_QUBITS) {
        std::fprintf(stderr, "n は 1..%d の範囲で指定してください(指定値: %d)。\n",
                     StateVectorSimulator::MAX_QUBITS, n);
        return 1;
    }
    if (depth < 0) {
        std::fprintf(stderr, "depth は 0 以上で指定してください(指定値: %d)。\n", depth);
        return 1;
    }

    if (compare) benchmark_compare(n, depth);
    else benchmark(n, depth, sparse);
    return 0;
}
