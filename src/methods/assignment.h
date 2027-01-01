#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

using Assignment = std::vector<std::vector<std::vector<int>>>;

inline bool fractional_assignments(const std::vector<double>& solution, int n_x) {
    return std::any_of(solution.begin(), solution.begin() + n_x,
                       [](double v) { return std::abs(v - std::round(v)) > 1e-7; });
}

inline void unpack_integral(const std::vector<double>& solution, Assignment& x, int n, int models) {
    for (size_t k = 0; k < x.size(); ++k)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < models; ++j)
                x[k][i][j] = int(std::round(solution[(k*n+i)*models+j]));
}

// With the active machines fixed, each arrival independently chooses its
// cheapest allowed model or rejection (zero). The last K costs are the
// nonnegative machine activation penalties. Enumerate only for small K.
inline Assignment exact_active_sets(int machines, int n, int models, const std::vector<double>& cost) {
    const int width = n * models;
    std::vector<int> best_model(machines*n);
    for (int a = 0; a < machines*n; ++a) {
        auto first = cost.begin() + a*models;
        best_model[a] = std::min_element(first, first+models) - cost.begin();
    }
    double best = 0;
    std::vector<int> winner(n, -1), current(n);
    for (int mask = 1; mask < (1 << machines); ++mask) {
        double value = 0;
        std::fill(current.begin(), current.end(), -1);
        for (int k = 0; k < machines; ++k) {
            if (!(mask & (1 << k))) continue;
            value += cost[machines*width+k];
            for (int i = 0; i < n; ++i) {
                int candidate = best_model[k*n+i];
                if (cost[candidate] < (current[i] < 0 ? 0 : cost[current[i]]))
                    current[i] = candidate;
            }
        }
        for (auto pos : current) if (pos >= 0) value += cost[pos];
        if (value < best) {
            best = value;
            winner = current;
        }
    }
    Assignment x(machines, std::vector<std::vector<int>>(n, std::vector<int>(models)));
    for (int pos : winner)
        if (pos >= 0) x[pos/width][(pos%width)/models][pos%models] = 1;
    return x;
}
