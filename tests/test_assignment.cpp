#include "methods/assignment.h"
#include <random>
#include <stdexcept>
#include <iostream>

// Independently try every combination of reject or (machine, model).
int main() {
    if (!fractional_assignments({.5, .5, 0}, 3) || fractional_assignments({1, 0, .5}, 2))
        throw std::runtime_error("Check fractional values before rounding");
    constexpr int k = 3, n = 4, models = 2, options = 1 + k*models;
    std::mt19937 rng(17);
    for (int test = 0; test < 100; ++test) {
        std::vector<double> cost(k*n*models + k);
        for (int i = 0; i < k*n*models; ++i) cost[i] = int(rng()%21)-10;
        for (int i = 0; i < k; ++i) cost[k*n*models+i] = rng()%15;
        const auto solution = exact_active_sets(k, n, models, cost);
        double value = 0, best = 0;
        int served[n] = {};
        for (int m = 0; m < k; ++m) {
            bool used = false;
            for (int d = 0; d < n; ++d)
                for (int j = 0; j < models; ++j)
                    if (solution[m][d][j]) {
                        if (++served[d] > 1) throw std::runtime_error("Duplicate assignment");
                        used = true;
                        value += cost[(m*n+d)*models+j];
                    }
            if (used) value += cost[k*n*models+m];
        }
        for (int code = 0; code < options*options*options*options; ++code) {
            int digits = code;
            double total = 0;
            bool used[k] = {};
            for (int d = 0; d < n; ++d) {
                int choice = digits % options;
                digits /= options;
                if (!choice) continue;
                int m = (choice-1)/models, j = (choice-1)%models;
                if (!used[m]) total += cost[k*n*models+m];
                used[m] = true;
                total += cost[(m*n+d)*models+j];
            }
            best = std::min(best, total);
        }
        if (value != best) throw std::runtime_error("Suboptimal assignment");
    }
    std::cout << "100 exhaustive comparisons passed\n";
}
