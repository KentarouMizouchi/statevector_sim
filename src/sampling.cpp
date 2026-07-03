// -*- coding: utf-8 -*-
// sampling.cpp
// -----------------------------------------------------------------------------
// バックエンド非依存の測定・サンプリング。probabilities()(host コピー)から
// host 側 RNG で inverse-CDF サンプリングする。
//
//   Python 版の numpy 乱数列と厳密一致はしない(テストは集合メンバシップ・統計的
//   近傍・collapse 後の決定性のみを検証)。ビット列は幅 n のゼロ埋め、MSB = qubit(n-1)。
// -----------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "simulator.hpp"

namespace sv {

namespace {
// 状態添字 o を幅 n の 2 進文字列(MSB = qubit(n-1))に変換。
std::string to_bitstring(std::size_t o, int n) {
    std::string s(n, '0');
    for (int i = 0; i < n; ++i) {
        int bit = static_cast<int>((o >> (n - 1 - i)) & std::size_t(1));
        s[i] = static_cast<char>('0' + bit);
    }
    return s;
}

// 正規化済み確率の CDF から一様乱数 u ∈ [0,1) に対応する添字を二分探索で返す。
std::size_t sample_index(const std::vector<double>& cdf, double u) {
    // cdf は昇順・末尾 1.0。u < cdf[i] となる最小 i。
    std::size_t lo = 0, hi = cdf.size() - 1;
    while (lo < hi) {
        std::size_t mid = (lo + hi) / 2;
        if (u < cdf[mid]) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

std::vector<double> make_cdf(const std::vector<double>& probs) {
    std::vector<double> cdf(probs.size());
    double sum = 0.0;
    for (double p : probs) sum += p;
    // 合計が 0/非有限だと正規化で NaN になり二分探索が破綻する。
    // (validate=false で非ユニタリ行列を適用しノルムが崩れた状態など)
    if (!(sum > 0.0) || !std::isfinite(sum))
        throw std::runtime_error(
            "確率の合計が 0 または非有限です(状態のノルムが崩れています)。"
            "測定・サンプリングの前に規格化された状態が必要です。");
    double acc = 0.0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i] / sum;  // 数値誤差の正規化
        cdf[i] = acc;
    }
    cdf.back() = 1.0;  // 末尾を厳密に 1.0 に
    return cdf;
}
}  // namespace

std::string StateVectorSimulator::measure(std::uint64_t seed, bool collapse) {
    std::vector<double> probs = probabilities();
    std::vector<double> cdf = make_cdf(probs);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::size_t outcome = sample_index(cdf, dist(rng));
    if (collapse) set_basis_state(outcome);
    return to_bitstring(outcome, n_);
}

std::map<std::string, int> StateVectorSimulator::sample_counts(int shots,
                                                               std::uint64_t seed) {
    if (shots < 0)
        throw std::invalid_argument("shots は 0 以上で指定してください。");
    std::vector<double> probs = probabilities();
    std::vector<double> cdf = make_cdf(probs);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::map<std::string, int> counts;  // std::map はキー昇順(Python の sorted 相当)
    for (int i = 0; i < shots; ++i) {
        std::size_t o = sample_index(cdf, dist(rng));
        counts[to_bitstring(o, n_)] += 1;
    }
    return counts;
}

}  // namespace sv
