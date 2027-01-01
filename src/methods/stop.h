#include "Highs.h"
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include "assignment.h"
#include <tuple>

using namespace std;
using namespace chrono;

tuple<vector<vector<vector<int>>>, vector<double>, double> getSTOPSolution(
    int n_machines, int n_demands, int n_models, double V,
    const vector<vector<double>>& omega,
    const vector<double>& Z_k, const vector<double>& CI_k, const vector<double>& PUE_k, const vector<double>& e_k, double C_avg,
    const vector<double>& W_k, const vector<double>& FLOPS_k, double R_avg, const vector<double>& Q_k,
    const vector<double>& sigma, const vector<double>& B_k,
    double Y, const vector<double>& delta_j, double P_avg,
    const vector<double>& eta_k, const vector<double>& alpha_k, double normalization_constant, double performance_count, double accuracy_normalization
) {

    auto global_start = high_resolution_clock::now();

    vector<vector<vector<int>>> x(n_machines, vector<vector<int>>(n_demands, vector<int>(n_models, 0)));
    vector<double> gamma_k(n_machines, 0.0);

    double Y_coefficient = 1000.0;


    if (n_demands > 0){
        auto it = find(alpha_k.begin(), alpha_k.end(), 0.0);

        if (it != alpha_k.end()) {
            vector<int> k_empty;
            for (int idx = 0; idx < (int)alpha_k.size(); ++idx) {
                if (alpha_k[idx] == 0.0) k_empty.push_back(idx);
            }
            int k = k_empty[0];
            double max_flops = FLOPS_k[k];
            for (int idx : k_empty) {
                if (FLOPS_k[idx] > max_flops) {
                    max_flops = FLOPS_k[idx];
                    k = idx;
                }
            }
            for (int i = 0; i < n_demands; ++i) {
                x[k][i][n_models-1] = 1;
            }

        } else {
            vector<double> c;
            // x_{k,i,j} terms
            for (int k = 0; k < n_machines; ++k) {
                for (int i = 0; i < n_demands; ++i) {
                    for (int j = 0; j < n_models; ++j) {
                        double val = -V
                            + omega[i][j] * (Z_k[k] * 1e-3 * CI_k[k] * PUE_k[k] * e_k[k] * 100.0 / C_avg
                            + 100.0 * W_k[k] / (FLOPS_k[k] * R_avg)
                            + (Q_k[k] / normalization_constant))
                            + W_k[k] * 100.0 * sigma[i] / (B_k[k] * R_avg)
                            + Y_coefficient * Y * (P_avg - delta_j[j]) / (performance_count * accuracy_normalization);
                            c.push_back(val);
                    }
                }
            }
            // gamma_k terms
            for (int k = 0; k < n_machines; ++k) {
                c.push_back(eta_k[k] * 100.0 / R_avg);
            }

            Highs highs;
            highs.setOptionValue("output_flag", false);
            highs.setOptionValue("threads", 1);
            
            int n_x = n_machines * n_demands * n_models;
            int n_vars = n_x + n_machines;
            int n_rows = n_demands + n_machines * n_demands * n_models;
            vector<int> Astart(n_vars + 1, 0);
            vector<int> Aindex;
            vector<double> Avalue;
            for (int col = 0; col < n_x; ++col) {
                int k = col / (n_demands * n_models);
                int rem = col % (n_demands * n_models);
                int i = rem / n_models;
                int j = rem % n_models;
                Aindex.push_back(i);
                Avalue.push_back(1.0);
                int row_gamma = n_demands + k * (n_demands * n_models) + i * n_models + j;
                Aindex.push_back(row_gamma);
                Avalue.push_back(1.0);
                Astart[col + 1] = (int)Aindex.size();
            }
            for (int k = 0; k < n_machines; ++k) {
                int start_row = n_demands + k * n_demands * n_models;
                vector<int> rows(n_demands * n_models);
                iota(rows.begin(), rows.end(), start_row);
                Aindex.insert(Aindex.end(), rows.begin(), rows.end());
                Avalue.insert(Avalue.end(), n_demands * n_models, -1.0);
                Astart[n_x + k + 1] = (int)Aindex.size();
            }
            vector<double> b_ub;
            b_ub.insert(b_ub.end(), n_demands, 1.0);
            b_ub.insert(b_ub.end(), n_machines * n_demands * n_models, 0.0);

            HighsModel model_relaxed;
            model_relaxed.lp_.num_col_ = n_vars;
            model_relaxed.lp_.num_row_ = n_rows;
            model_relaxed.lp_.a_matrix_.start_ = Astart;
            model_relaxed.lp_.a_matrix_.index_ = Aindex;
            model_relaxed.lp_.a_matrix_.value_ = Avalue;
            model_relaxed.lp_.col_cost_ = c;
            model_relaxed.lp_.col_lower_ = vector<double>(n_vars, 0.0);
            model_relaxed.lp_.col_upper_ = vector<double>(n_vars, 1.0);
            model_relaxed.lp_.row_lower_ = vector<double>(n_rows, -kHighsInf);
            model_relaxed.lp_.row_upper_ = b_ub;
            const bool optimal = highs.passModel(model_relaxed) != HighsStatus::kError &&
                highs.run() == HighsStatus::kOk && highs.getModelStatus() == HighsModelStatus::kOptimal;
            if (!optimal && (n_machines > 10 || !all_of(c.begin(), c.end(),
                    [](double cost) { return isfinite(cost); })))
                throw runtime_error("STOP relaxation failed");
            if (!optimal || fractional_assignments(highs.getSolution().col_value, n_x)) {
                if (n_machines <= 10) {
                    if (!optimal) cerr << "STOP relaxation failed, using exact active sets" << endl;
                    x = exact_active_sets(n_machines, n_demands, n_models, c);
                } else {
                    // For large fleets avoid enumerating all machine subsets.
                    model_relaxed.lp_.integrality_.assign(n_vars, HighsVarType::kInteger);
                    highs.setOptionValue("mip_rel_gap", 0.0);
                    if (highs.passModel(model_relaxed) == HighsStatus::kError ||
                        highs.run() != HighsStatus::kOk || highs.getModelStatus() != HighsModelStatus::kOptimal)
                        throw runtime_error("STOP integer assignment failed");
                    unpack_integral(highs.getSolution().col_value, x, n_demands, n_models);
                }
            } else {
                unpack_integral(highs.getSolution().col_value, x, n_demands, n_models);
            }
        }
    }

    auto global_end = high_resolution_clock::now();
    double elapsed_time_global = duration<double>(global_end - global_start).count();

    for (int k_idx = 0; k_idx < n_machines; ++k_idx) {
        int max_val = 0;
        for (int i = 0; i < n_demands; ++i)
            for (int j = 0; j < n_models; ++j)
                if (x[k_idx][i][j] > max_val) max_val = x[k_idx][i][j];
        gamma_k[k_idx] = max_val;
    }

    return make_tuple(x, gamma_k, elapsed_time_global);
}
