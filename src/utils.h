#include <vector>
#include <random>

using namespace std;

// Carbon emission model

inline vector<double> Z_k_const(const vector<double>& CI_k, const vector<double>& PUE_k, const vector<double>& e_k) {
    vector<double> result(CI_k.size());
    for (size_t k = 0; k < CI_k.size(); ++k) {
        result[k] = 1e-3 * CI_k[k] * PUE_k[k] * e_k[k];
    }
    return result;
}

inline vector<double> c_k(
    const vector<double>& CI_k,
    const vector<double>& PUE_k,
    const vector<double>& e_k,
    const vector<double>& x_at_omega) {
    vector<double> z = Z_k_const(CI_k, PUE_k, e_k);
    vector<double> result(CI_k.size());
    for (size_t k = 0; k < CI_k.size(); ++k) {
        result[k] = z[k] * x_at_omega[k];
    }
    return result;
}


// Response time model

inline vector<double> d_k_comm(
    const vector<double>& x_at_sigma,
    const vector<double>& B_k,
    const vector<double>& epsilon_k,
    const vector<int>& D_k,
    const vector<double>& const_k,
    const vector<double>& gamma_k) {
    vector<double> result(x_at_sigma.size());
    for (size_t k = 0; k < x_at_sigma.size(); ++k) {
        result[k] = x_at_sigma[k] / B_k[k] + (epsilon_k[k] * D_k[k] + const_k[k]) * gamma_k[k];
    }
    return result;
}

inline vector<double> d_k_proc(
    const vector<double>& x_at_omega,
    const vector<double>& FLOPS_k) {
    vector<double> result(x_at_omega.size());
    for (size_t k = 0; k < x_at_omega.size(); ++k) {
        result[k] = x_at_omega[k] / FLOPS_k[k];
    }
    return result;
}

inline vector<double> d_k_queue(
    const vector<double>& Q_k,
    const vector<double>& FLOPS_k,
    const vector<double>& gamma_k) {
    vector<double> result(Q_k.size());
    for (size_t k = 0; k < Q_k.size(); ++k) {
        result[k] = (Q_k[k] / FLOPS_k[k]) * gamma_k[k];
    }
    return result;
}

inline vector<double> R_k(
    const vector<double>& x_at_sigma,
    const vector<double>& B_k,
    const vector<double>& epsilon_k,
    const vector<int>& D_k,
    const vector<double>& const_k,
    const vector<double>& gamma_k,
    const vector<double>& x_at_omega,
    const vector<double>& FLOPS_k,
    const vector<double>& Q_k
) {
    auto comm = d_k_comm(x_at_sigma, B_k, epsilon_k, D_k, const_k, gamma_k);
    auto proc = d_k_proc(x_at_omega, FLOPS_k);
    auto queue = d_k_queue(Q_k, FLOPS_k, gamma_k);
    vector<double> result(comm.size());
    for (size_t k = 0; k < comm.size(); ++k) {
        result[k] = comm[k] + proc[k] + queue[k];
    }
    return result;
}

// Both constraints use the same percentage update with the logged outcome.
inline vector<double> update_constraint(const vector<double>& queue,
                                        const vector<double>& observed, double target) {
    vector<double> result(queue.size());
    for (size_t i = 0; i < queue.size(); ++i)
        result[i] = max(queue[i] + observed[i] * 100.0 / target - 100.0, 0.0);
    return result;
}

// Real queue update
vector<double> update_Q(const vector<double>& Q_k, const vector<double>& FLOPS_k, const vector<double>& x_at_omega) {
    vector<double> result(Q_k.size(), 0.0);
    for (size_t i = 0; i < Q_k.size(); ++i) {
        result[i] = max(Q_k[i] + x_at_omega[i] - FLOPS_k[i], 0.0);
    }
    return result;
}

// Performance virtual queue update
double update_Y_Perc(
    double Y,
    double x_at_delta,
    double performance_count,
    double accuracy_normalization
) {
    if (performance_count == 0) {
        return Y;
    }
    return max(Y + (x_at_delta * 100.0) / (performance_count * accuracy_normalization), 0.0);
}

vector<double> alpha(
    const vector<double>& Q_k,
    const vector<double>& Z_k,
    const vector<double>& W_k,
    const vector<double>& FLOPS_k,
    const vector<double>& CI_k,
    const vector<double>& PUE_k,
    const vector<double>& e_k
) {
    vector<double> Z_k_const_ = Z_k_const(CI_k, PUE_k, e_k);
    vector<double> result(Q_k.size(), 0.0);
    for (size_t i = 0; i < Q_k.size(); ++i) {
        result[i] = Q_k[i] + Z_k[i] * Z_k_const_[i] + W_k[i] / FLOPS_k[i];
    }
    return result;
}

vector<double> eta(
    const vector<double>& W_k,
    const vector<double>& epsilon_k,
    const vector<int>& D_k,
    const vector<double>& const_k,
    const vector<double>& Q_k,
    const vector<double>& FLOPS_k
) {
    vector<double> result(W_k.size(), 0.0);
    for (size_t i = 0; i < W_k.size(); ++i) {
        result[i] = W_k[i] * (epsilon_k[i] * D_k[i] + const_k[i] + Q_k[i] / FLOPS_k[i]);
    }
    return result;
}