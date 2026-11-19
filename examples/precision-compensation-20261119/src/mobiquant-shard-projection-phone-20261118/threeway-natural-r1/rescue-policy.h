#pragma once
#include <algorithm>
#include <cmath>

// Predeclared bounded exploration, evaluated only at the ordinary stopping point.
struct rescue_candidate {
    int nodes = 0;
    double cost = 0, rate = 0, covered = 0;
    rescue_candidate() = default;
    rescue_candidate(int n, double c, double r, double p) : nodes(n), cost(c), rate(r), covered(p) {}
};

inline bool rescue_eligible(bool enabled, bool used, int capacity, double tail_ms,
                            double current_rate, const rescue_candidate & c) {
    return enabled && !used && c.nodes >= 1 && c.nodes <= 4 && c.nodes <= capacity &&
        std::isfinite(tail_ms) && tail_ms > 0 && std::isfinite(current_rate) && current_rate >= 0 &&
        std::isfinite(c.cost) && c.cost >= 0 && std::isfinite(c.rate) && c.rate >= 0 &&
        std::isfinite(c.covered) && c.covered >= 0 &&
        c.cost <= std::min(100.0, 0.10 * tail_ms) && c.rate >= 0.8 * current_rate;
}

inline bool rescue_prefer(const rescue_candidate & candidate, const rescue_candidate & best) {
    return candidate.rate > best.rate || (candidate.rate == best.rate && candidate.covered > best.covered);
}
