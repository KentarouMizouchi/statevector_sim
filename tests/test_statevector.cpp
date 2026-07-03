// -*- coding: utf-8 -*-
// test_statevector.cpp
// -----------------------------------------------------------------------------
// Python の test_statevector.py 相当を C++ に移植した検証(外部依存なし)。
// CPU(OpenMP)バックエンドをリンクしてこの環境で実行し、数値意味論を確定させる。
// GPU 版でも同じテストをリンクして実行できる(バックエンド差し替えのみ)。
//
//   許容誤差は Python 版と同じ 1e-12(特に QFT=DFT 全入力比較)。
// -----------------------------------------------------------------------------
#include <cmath>
#include <complex>
#include <cstdio>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "simulator.hpp"
#include "circuits.hpp"
#include "gate_matrices.hpp"
#include "eigen_small.hpp"

using namespace sv;

// ----- 軽量テストハーネス --------------------------------------------------
static int g_failures = 0;
static int g_checks = 0;
static const char* g_current = "";

static void fail(const char* expr, const char* file, int line, const std::string& extra) {
    ++g_failures;
    std::printf("  [FAIL] %s:%d  (%s)  %s\n", file, line, expr, extra.c_str());
}

#define EXPECT_TRUE(cond)                                                   \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(cond)) fail(#cond, __FILE__, __LINE__, "");                   \
    } while (0)

#define EXPECT_NEAR(a, b, atol)                                             \
    do {                                                                    \
        ++g_checks;                                                         \
        double _d = std::abs((a) - (b));                                    \
        if (!(_d <= (atol))) {                                              \
            char _buf[128];                                                 \
            std::snprintf(_buf, sizeof(_buf), "|%.17g - %.17g| = %.3g > %.3g", \
                          (double)(a), (double)(b), _d, (double)(atol));    \
            fail(#a " ~ " #b, __FILE__, __LINE__, _buf);                    \
        }                                                                   \
    } while (0)

#define EXPECT_THROW(stmt)                                                  \
    do {                                                                    \
        ++g_checks;                                                         \
        bool _threw = false;                                                \
        try { stmt; } catch (const std::exception&) { _threw = true; }      \
        if (!_threw) fail("expected exception: " #stmt, __FILE__, __LINE__, ""); \
    } while (0)

using Sim = std::unique_ptr<StateVectorSimulator>;
static Sim mk(int n) { return Sim(make_simulator(n)); }

static void expect_probs(StateVectorSimulator& s, const std::vector<double>& exp,
                         double atol = 1e-12) {
    std::vector<double> p = s.probabilities();
    EXPECT_TRUE(p.size() == exp.size());
    for (std::size_t i = 0; i < exp.size(); ++i) EXPECT_NEAR(p[i], exp[i], atol);
}

// ---------------------------------------------------------------------------
static void test_normalization_preserved() {
    Sim s = mk(3);
    s->h(0); s->rx(0.7, 1); s->cx(0, 2); s->t(1); s->ccx(0, 1, 2);
    std::vector<double> p = s->probabilities();
    double sum = 0; for (double v : p) sum += v;
    EXPECT_NEAR(sum, 1.0, 1e-12);
}

static void test_gate_involution() {
    Sim s = mk(1);
    s->x(0); s->x(0);
    auto st = s->state_host();
    EXPECT_NEAR(st[0].real(), 1.0, 1e-12);
    EXPECT_NEAR(sv::abs(st[1]), 0.0, 1e-12);
    s->reset();
    s->h(0); s->h(0);
    st = s->state_host();
    EXPECT_NEAR(st[0].real(), 1.0, 1e-12);
    EXPECT_NEAR(sv::abs(st[1]), 0.0, 1e-12);
}

static void test_bell_state() {
    Sim s(bell_state());
    expect_probs(*s, {0.5, 0.0, 0.0, 0.5});
}

static void test_ghz_state() {
    Sim s(ghz_state(3));
    std::vector<double> exp(8, 0.0); exp[0] = 0.5; exp[7] = 0.5;
    expect_probs(*s, exp);
}

static void test_cnot_truth_table() {
    Sim s = mk(2);
    s->x(1); s->cx(1, 0);
    expect_probs(*s, {0, 0, 0, 1});
    s->reset();
    s->cx(1, 0);
    expect_probs(*s, {1, 0, 0, 0});
}

static void test_toffoli_truth_table() {
    Sim s = mk(3);
    s->x(2); s->x(1); s->ccx(2, 1, 0);
    auto p = s->probabilities();
    int amax = 0; for (int i = 1; i < 8; ++i) if (p[i] > p[amax]) amax = i;
    EXPECT_TRUE(amax == 7);
    EXPECT_NEAR(p[7], 1.0, 1e-12);
    s->reset();
    s->x(2); s->ccx(2, 1, 0);
    p = s->probabilities();
    amax = 0; for (int i = 1; i < 8; ++i) if (p[i] > p[amax]) amax = i;
    EXPECT_TRUE(amax == 4);
}

static void test_rx_pi_equals_x() {
    Sim s = mk(1);
    s->rx(M_PI, 0);
    expect_probs(*s, {0, 1});
}

static void test_pauli_expectation() {
    Sim s = mk(1);
    EXPECT_NEAR(s->expectation_pauli("Z"), 1.0, 1e-12);
    s->x(0);
    EXPECT_NEAR(s->expectation_pauli("Z"), -1.0, 1e-12);
    s->reset(); s->h(0);
    EXPECT_NEAR(s->expectation_pauli("X"), 1.0, 1e-12);
}

static void test_qft_uniform() {
    Sim s = mk(3);
    qft(*s);
    std::vector<double> exp(8, 1.0 / 8.0);
    expect_probs(*s, exp);
}

static void test_qft_matches_dft() {
    const int n = 3;
    const int N = 1 << n;
    // F[y][x] = (1/√N) e^{2πi x y / N}
    std::vector<std::vector<std::complex<double>>> F(N, std::vector<std::complex<double>>(N));
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x)
            F[y][x] = std::exp(std::complex<double>(0, 2.0 * M_PI * x * y / N)) / std::sqrt((double)N);

    for (int x = 0; x < N; ++x) {
        Sim s = mk(n);
        for (int q = 0; q < n; ++q) if ((x >> q) & 1) s->x(q);  // 入力 |x> (little-endian)
        qft(*s);
        auto st = s->state_host();
        for (int y = 0; y < N; ++y) {
            EXPECT_NEAR(st[y].real(), F[y][x].real(), 1e-12);
            EXPECT_NEAR(st[y].imag(), F[y][x].imag(), 1e-12);
        }
    }
}

static void test_entanglement_entropy_bell() {
    Sim s(bell_state());
    auto rho = s->reduced_density_matrix({0});
    // 完全混合 eye*0.5
    EXPECT_NEAR(rho[0].real(), 0.5, 1e-12);
    EXPECT_NEAR(sv::abs(rho[1]), 0.0, 1e-12);
    EXPECT_NEAR(sv::abs(rho[2]), 0.0, 1e-12);
    EXPECT_NEAR(rho[3].real(), 0.5, 1e-12);
    EXPECT_NEAR(s->entanglement_entropy({0}), 1.0, 1e-12);
    EXPECT_NEAR(s->entanglement_entropy({1}), 1.0, 1e-12);
}

static void test_entanglement_entropy_product_state() {
    Sim s = mk(2);
    s->h(1);
    EXPECT_NEAR(s->entanglement_entropy({0}), 0.0, 1e-12);
    EXPECT_NEAR(s->entanglement_entropy({1}), 0.0, 1e-12);
}

static void test_reduced_density_matrix_trace_and_purity() {
    Sim s = mk(3);
    s->h(0); s->cx(0, 1); s->t(2);
    auto rho = s->reduced_density_matrix({0, 1});
    // Tr = 1
    std::complex<double> tr = std::complex<double>(rho[0].real(), rho[0].imag())
                            + std::complex<double>(rho[5].real(), rho[5].imag())
                            + std::complex<double>(rho[10].real(), rho[10].imag())
                            + std::complex<double>(rho[15].real(), rho[15].imag());
    EXPECT_NEAR(tr.real(), 1.0, 1e-12);
    // Hermitian: rho[i][j] == conj(rho[j][i])
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            cplx a = rho[i * 4 + j];
            cplx b = conj(rho[j * 4 + i]);
            EXPECT_NEAR(a.real(), b.real(), 1e-12);
            EXPECT_NEAR(a.imag(), b.imag(), 1e-12);
        }
    EXPECT_NEAR(s->entanglement_entropy({2}), 0.0, 1e-12);
}

static void test_sample_counts_nondestructive() {
    Sim s(bell_state());
    auto counts = s->sample_counts(10000, 42);
    std::set<std::string> keys;
    for (auto& kv : counts) keys.insert(kv.first);
    for (auto& k : keys) EXPECT_TRUE(k == "00" || k == "11");
    int c00 = counts.count("00") ? counts["00"] : 0;
    int c11 = counts.count("11") ? counts["11"] : 0;
    EXPECT_TRUE(std::abs(c00 - 5000) < 300);
    EXPECT_TRUE(std::abs(c11 - 5000) < 300);
    // 非破壊
    expect_probs(*s, {0.5, 0, 0, 0.5});
}

static void test_measure_collapse() {
    Sim s(bell_state());
    std::string outcome = s->measure(0);
    EXPECT_TRUE(outcome == "00" || outcome == "11");
    EXPECT_TRUE(s->is_normalized());
    int idx = std::stoi(outcome, nullptr, 2);
    std::vector<double> exp(4, 0.0); exp[idx] = 1.0;
    expect_probs(*s, exp);
    EXPECT_TRUE(s->measure(123) == outcome);  // 収縮済みなので不変

    Sim sup(bell_state());
    sup->measure(1, /*collapse=*/false);
    expect_probs(*sup, {0.5, 0, 0, 0.5});
}

static void test_norm_and_is_normalized() {
    Sim s = mk(2);
    s->h(0); s->cx(0, 1); s->ry(0.9, 1);
    EXPECT_NEAR(s->norm(), 1.0, 1e-12);
    EXPECT_TRUE(s->is_normalized());
}

static void test_unitary_validation() {
    Sim s = mk(2);
    mat2 bad = { cplx(1,0), cplx(0,0), cplx(0,0), cplx(2,0) };  // 非ユニタリ
    EXPECT_THROW(s->u(bad, 0));
    EXPECT_THROW(s->controlled(bad, 0, 1));
    // validate=false なら素通し(ノルムが崩れる)
    s->h(0);
    s->u(bad, 0, /*validate=*/false);
    EXPECT_TRUE(!s->is_normalized());
}

static void test_apply_gate_validation() {
    Sim s = mk(2);
    EXPECT_THROW(s->x(5));       // 範囲外
    EXPECT_THROW(s->cx(0, 0));   // 重複
}

// ----- 追加: 共通 index 合成の検証(汎用 k-qubit 経路が疎特化と一致するか)------
static void test_general_gate_matches_sparse_cx() {
    // 4x4 CNOT (control=MSB=qubit a, target=LSB=qubit b) を汎用 apply_gate で適用し、
    // 疎特化 cx() の結果と全振幅一致することを確認(compose_index/insert_zero_bits の検証)。
    std::vector<cplx> cnot4 = {
        cplx(1,0), cplx(0,0), cplx(0,0), cplx(0,0),
        cplx(0,0), cplx(1,0), cplx(0,0), cplx(0,0),
        cplx(0,0), cplx(0,0), cplx(0,0), cplx(1,0),
        cplx(0,0), cplx(0,0), cplx(1,0), cplx(0,0),
    };
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            if (a == b) continue;
            Sim s1 = mk(3), s2 = mk(3);
            // 適当な初期状態を作る
            s1->h(0); s1->rx(0.5, 1); s1->ry(1.1, 2);
            s2->h(0); s2->rx(0.5, 1); s2->ry(1.1, 2);
            s1->apply_gate(cnot4, {a, b}, /*validate=*/false);  // 汎用 (targets[0]=control=MSB)
            s2->cx(a, b);                                       // 疎特化
            auto st1 = s1->state_host(), st2 = s2->state_host();
            for (std::size_t i = 0; i < st1.size(); ++i) {
                EXPECT_NEAR(st1[i].real(), st2[i].real(), 1e-12);
                EXPECT_NEAR(st1[i].imag(), st2[i].imag(), 1e-12);
            }
        }
    }
}

// ----- 追加: 疎特化 vs 汎用密パスの制御ゲートが厳密一致するか --------------
static void test_dense_matches_sparse_controlled() {
    // 同じ回路(制御ゲートを多用)を疎特化モードと密パスモードで実行し、
    // 全振幅が 1e-12 で一致することを確認する。
    auto run = [](bool sparse) {
        Sim s = mk(4);
        s->set_sparse_controlled(sparse);
        s->h(0); s->rx(0.6, 1); s->ry(1.2, 2); s->rz(0.4, 3);
        s->cx(0, 1); s->cz(2, 3); s->ccx(0, 1, 2);
        s->cx(3, 0); s->controlled(H_MAT(), 1, 3, false);
        qft(*s);  // 内部の制御位相ゲートもモードに従う
        return s->state_host();
    };
    auto a = run(true);
    auto b = run(false);
    EXPECT_TRUE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i].real(), b[i].real(), 1e-12);
        EXPECT_NEAR(a[i].imag(), b[i].imag(), 1e-12);
    }
}

// ----- 追加: 一般 Hermitian 固有値(複素 Jacobi)の検証 --------------------
static void test_eigvalsh_general() {
    // 既知固有値 {1,2,4} を持つ 3x3 Hermitian をユニタリ回転で作る代わりに、
    // 手作りの Hermitian で eigvalsh の和・積(trace/det)不変量を確認する。
    // A = [[2, i, 0],[-i, 2, 0],[0,0,5]] → 固有値 {1, 3, 5}
    std::vector<cplx> A = {
        cplx(2,0), cplx(0,1), cplx(0,0),
        cplx(0,-1), cplx(2,0), cplx(0,0),
        cplx(0,0), cplx(0,0), cplx(5,0),
    };
    auto ev = eigvalsh(A, 3);
    EXPECT_TRUE(ev.size() == 3);
    EXPECT_NEAR(ev[0], 1.0, 1e-10);
    EXPECT_NEAR(ev[1], 3.0, 1e-10);
    EXPECT_NEAR(ev[2], 5.0, 1e-10);
}

// ---------------------------------------------------------------------------
struct Case { const char* name; void (*fn)(); };

int main() {
    Case cases[] = {
        {"normalization_preserved", test_normalization_preserved},
        {"gate_involution", test_gate_involution},
        {"bell_state", test_bell_state},
        {"ghz_state", test_ghz_state},
        {"cnot_truth_table", test_cnot_truth_table},
        {"toffoli_truth_table", test_toffoli_truth_table},
        {"rx_pi_equals_x", test_rx_pi_equals_x},
        {"pauli_expectation", test_pauli_expectation},
        {"qft_uniform", test_qft_uniform},
        {"qft_matches_dft", test_qft_matches_dft},
        {"entanglement_entropy_bell", test_entanglement_entropy_bell},
        {"entanglement_entropy_product_state", test_entanglement_entropy_product_state},
        {"reduced_density_matrix_trace_and_purity", test_reduced_density_matrix_trace_and_purity},
        {"sample_counts_nondestructive", test_sample_counts_nondestructive},
        {"measure_collapse", test_measure_collapse},
        {"norm_and_is_normalized", test_norm_and_is_normalized},
        {"unitary_validation", test_unitary_validation},
        {"apply_gate_validation", test_apply_gate_validation},
        {"general_gate_matches_sparse_cx", test_general_gate_matches_sparse_cx},
        {"dense_matches_sparse_controlled", test_dense_matches_sparse_controlled},
        {"eigvalsh_general", test_eigvalsh_general},
    };
    std::printf("状態ベクトルシミュレータ テスト  (backend: %s)\n", backend_name());
    for (auto& c : cases) {
        int before = g_failures;
        g_current = c.name;
        c.fn();
        std::printf("  %-42s %s\n", c.name, (g_failures == before) ? "OK" : "FAILED");
    }
    std::printf("\n%d チェック中 %d 失敗\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("全テスト通過 ✓\n");
    return g_failures == 0 ? 0 : 1;
}
