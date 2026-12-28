// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "chrono/fea/multiphysics/ChMaterial3DStressCreep.h"

namespace chrono {
namespace fea {

namespace {

constexpr double kSqrt3Over2 = 1.2247448713915890491;  // sqrt(3/2)
constexpr double kSqrt2Over3 = 0.8164965809277260327;  // sqrt(2/3)
constexpr double kLogMax = 700.0;
constexpr double kLogMin = -740.0;

inline void FillElasticTangent(ChMatrixNM<double, 6, 6>& C, double kappa, double G) {
    static constexpr int vi[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int vj[6] = {0, 1, 2, 2, 2, 1};
    const ChMatrix33d I = ChMatrix33d::Identity();
    C.setZero();
    for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < 6; ++b) {
            const double Isym = 0.5 * (I(vi[a], vi[b]) * I(vj[a], vj[b]) + I(vi[a], vj[b]) * I(vj[a], vi[b]));
            const double one = I(vi[a], vj[a]) * I(vi[b], vj[b]);
            C(a, b) = kappa * one + 2.0 * G * (Isym - one / 3.0);
        }
    }
}

inline double ComputeEffectiveTime(double t_n, double dt, double M) {
    if (dt <= 0.0)
        return 0.0;
    if (M == 0.0)
        return dt;
    const double mp1 = M + 1.0;
    const double t0 = std::max(0.0, t_n);
    if (t0 == 0.0)
        return std::pow(dt, mp1) / mp1;
    const double ratio = dt / t0;
    if (ratio < 1e-3)
        return (std::pow(t0, mp1) / mp1) * std::expm1(mp1 * std::log1p(ratio));
    return (std::pow(t0 + dt, mp1) - std::pow(t0, mp1)) / mp1;
}

// Evaluate equivalent creep strain increment d_eps(q) and its derivative h_q = d(d_eps)/dq for q > 0.
// Returns false if d_eps overflows double precision (treated as +infinity by the bracketed solver).
inline bool
EvalCreepIncrement(ChMaterial3DStressCreep::CreepLaw law, double A, double N, double M, double dt_eff, double dt, double eps_c_n, double q, double& d_eps, double& h_q) {
    if (q <= 0.0 || A <= 0.0) {
        d_eps = 0.0;
        h_q = 0.0;
        return true;
    }

    const double log_A = std::log(A);
    const double log_q = std::log(q);

    if (law == ChMaterial3DStressCreep::CreepLaw::Norton || law == ChMaterial3DStressCreep::CreepLaw::TimeHardening) {
        if (dt_eff <= 0.0) {
            d_eps = 0.0;
            h_q = 0.0;
            return true;
        }
        const double log_d_eps = std::log(dt_eff) + log_A + N * log_q;
        if (log_d_eps > kLogMax)
            return false;
        if (log_d_eps < kLogMin) {
            d_eps = 0.0;
            h_q = 0.0;
            return true;
        }
        d_eps = std::exp(log_d_eps);
        const double log_hq = std::log(N) + log_d_eps - log_q;
        if (log_hq > kLogMax)
            return false;
        h_q = (log_hq < kLogMin) ? 0.0 : std::exp(log_hq);
        return true;
    }

    // StrainHardening: exact constant-stress integral over [t_n, t_n + dt]
    //   eps_{c,n+1} = [eps_{c,n}^p + (A * q^N / (M + 1))^p * dt]^(M + 1),  p = 1 / (M + 1).
    if (dt <= 0.0) {
        d_eps = 0.0;
        h_q = 0.0;
        return true;
    }
    const double mp1 = M + 1.0;
    const double p = 1.0 / mp1;
    const double log_u = p * (log_A - std::log(mp1) + N * log_q) + std::log(dt);

    if (eps_c_n <= 0.0) {
        const double log_d_eps = mp1 * log_u;
        if (log_d_eps > kLogMax)
            return false;
        if (log_d_eps < kLogMin) {
            d_eps = 0.0;
            h_q = 0.0;
            return true;
        }
        d_eps = std::exp(log_d_eps);
        const double log_hq = std::log(N) + log_d_eps - log_q;
        if (log_hq > kLogMax)
            return false;
        h_q = (log_hq < kLogMin) ? 0.0 : std::exp(log_hq);
        return true;
    }

    const double log_b = p * std::log(eps_c_n);
    if (log_u > kLogMax || (mp1 * log_u > kLogMax))
        return false;
    if (log_u < kLogMin) {
        d_eps = 0.0;
        h_q = 0.0;
        return true;
    }

    const double log_ratio = log_u - log_b;
    double log_w = 0.0;
    if (log_ratio < -7.0) {
        const double ratio = std::exp(log_ratio);
        d_eps = eps_c_n * std::expm1(mp1 * std::log1p(ratio));
        log_w = log_b + std::log1p(ratio);
    } else if (log_ratio > 35.0) {
        const double log_eps_next = mp1 * log_u;
        if (log_eps_next > kLogMax)
            return false;
        d_eps = std::max(0.0, std::exp(log_eps_next) - eps_c_n);
        log_w = log_u + std::log1p(std::exp(-log_ratio));
    } else {
        const double b = std::exp(log_b);
        const double u = std::exp(log_u);
        const double w = b + u;
        log_w = std::log(w);
        const double log_eps_next = mp1 * log_w;
        if (log_eps_next > kLogMax)
            return false;
        d_eps = std::max(0.0, std::exp(log_eps_next) - eps_c_n);
    }

    const double log_hq = std::log(N) + M * log_w + log_u - log_q;
    if (log_hq > kLogMax)
        return false;
    h_q = (log_hq < kLogMin) ? 0.0 : std::exp(log_hq);
    return true;
}

}  // namespace

ChFieldDataCreep::ChFieldDataCreep() : eps_c(0.0), t_committed(0.0), eps_c_trial(0.0), t_trial(0.0) {
    E_c.setZero();
    E_c_trial.setZero();
}

ChMaterial3DStressCreep::ChMaterial3DStressCreep(double young, double poisson, double A, double N, double M, CreepLaw law)
    : m_E(young), m_poisson(poisson), m_A(0.0), m_N(1.0), m_M(0.0), m_law(law), m_dt(0.0), m_step_end_time(0.0), m_use_end_time(false) {
    SetCreepCoefficient(A);
    SetStressExponent(N);
    SetTimeExponent(M);
}

ChMaterial3DStressCreep::~ChMaterial3DStressCreep() = default;

void ChMaterial3DStressCreep::SetCreepCoefficient(double A) {
    if (!std::isfinite(A) || A < 0.0)
        throw std::invalid_argument("ChMaterial3DStressCreep: creep coefficient A must be finite and non-negative");
    m_A = A;
}

void ChMaterial3DStressCreep::SetStressExponent(double N) {
    if (!std::isfinite(N) || N <= 0.0)
        throw std::invalid_argument("ChMaterial3DStressCreep: stress exponent N must be finite and positive");
    m_N = N;
}

void ChMaterial3DStressCreep::SetTimeExponent(double M) {
    if (!std::isfinite(M) || M <= -1.0)
        throw std::invalid_argument("ChMaterial3DStressCreep: time exponent M must be finite and greater than -1");
    m_M = M;
}

void ChMaterial3DStressCreep::SetTimeStep(double dt) {
    if (!std::isfinite(dt) || dt < 0.0)
        throw std::invalid_argument("ChMaterial3DStressCreep: time step dt must be finite and non-negative");
    m_dt = dt;
    m_use_end_time = false;
}

void ChMaterial3DStressCreep::SetStepEndTime(double t_end) {
    if (!std::isfinite(t_end))
        throw std::invalid_argument("ChMaterial3DStressCreep: step end time must be finite");
    m_step_end_time = t_end;
    m_use_end_time = true;
}

std::unique_ptr<ChFieldData> ChMaterial3DStressCreep::CreateMaterialPointData() const {
    return std::make_unique<ChFieldDataCreep>();
}

void ChMaterial3DStressCreep::ResolveStepInterval(const ChFieldDataCreep* data, double& t_n, double& dt) const {
    t_n = data ? data->t_committed : 0.0;
    if (m_use_end_time) {
        dt = std::max(0.0, m_step_end_time - t_n);
    } else {
        dt = m_dt;
    }
}

void ChMaterial3DStressCreep::ReturnMapping(const ChMatrix33d& F, double t_n, double dt, ChFieldDataCreep* data, ChStressTensor<>& S_stress, ChMatrixNM<double, 6, 6>* C) const {
    const double G = GetShearModulus();
    const double lambda = GetLameFirstParam();
    const double kappa = GetBulkModulus();
    const ChMatrix33d I = ChMatrix33d::Identity();

    ChMatrix33d E_c_n = ChMatrix33d::Zero();
    double eps_c_n = 0.0;
    if (data) {
        E_c_n = data->E_c;
        eps_c_n = data->eps_c;
    }

    const double t_start = std::max(0.0, t_n);
    const double dt_step = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
    const double t_end = t_start + dt_step;

    if (!F.allFinite() || !std::isfinite(G) || !std::isfinite(lambda) || !std::isfinite(kappa) || G <= 0.0) {
        S_stress.setZero();
        if (data) {
            data->E_c_trial = E_c_n;
            data->eps_c_trial = eps_c_n;
            data->t_trial = t_start;
        }
        if (C)
            FillElasticTangent(*C, std::isfinite(kappa) ? kappa : 0.0, (std::isfinite(G) && G > 0.0) ? G : 0.0);
        return;
    }

    const ChMatrix33d E = 0.5 * (F.transpose() * F - I);
    const ChMatrix33d E_e = E - E_c_n;
    const ChMatrix33d S_tr = lambda * E_e.trace() * I + 2.0 * G * E_e;
    const ChMatrix33d s_tr = S_tr - (S_tr.trace() / 3.0) * I;
    const double s_norm = s_tr.norm();
    const double q_tr = kSqrt3Over2 * s_norm;

    if (!S_tr.allFinite() || !std::isfinite(q_tr)) {
        S_stress.setZero();
        if (data) {
            data->E_c_trial = E_c_n;
            data->eps_c_trial = eps_c_n;
            data->t_trial = t_start;
        }
        if (C)
            FillElasticTangent(*C, kappa, G);
        return;
    }

    const double dt_eff = (m_law == CreepLaw::Norton) ? dt_step : ((m_law == CreepLaw::TimeHardening) ? ComputeEffectiveTime(t_start, dt_step, m_M) : dt_step);

    double q = q_tr;
    double d_eps = 0.0;
    double h_q = 0.0;
    double theta = 1.0;
    double theta_bar = 0.0;

    if (m_A > 0.0 && dt_step > 0.0 && dt_eff > 0.0) {
        if (q_tr <= 0.0 || s_norm <= 0.0) {
            // Exact small-perturbation tangent at q = 0 for linear creep (N = 1, M = 0 or Norton/TimeHardening N = 1).
            if (m_N == 1.0 && (m_law != CreepLaw::StrainHardening || m_M == 0.0)) {
                const double c = 3.0 * G * dt_eff * m_A;
                theta = 1.0 / (1.0 + c);
            }
        } else {
            double d_eps_tr = 0.0;
            double h_q_tr = 0.0;
            const bool tr_ok = EvalCreepIncrement(m_law, m_A, m_N, m_M, dt_eff, dt_step, eps_c_n, q_tr, d_eps_tr, h_q_tr);
            if (!tr_ok || d_eps_tr > 0.0) {
                // Solve monotone r(q) = q + 3 * G * d_eps(q) - q_tr = 0 on [0, q_tr] with safeguarded Newton-bisection.
                double q_lo = 0.0;
                double q_hi = q_tr;

                // Initial guess: asymptotic balance 3 * G * d_eps(q) = q_tr when very stiff, else q_tr.
                if (m_law == CreepLaw::Norton || m_law == CreepLaw::TimeHardening) {
                    const double log_q_est = (std::log(q_tr) - std::log(3.0 * G * dt_eff * m_A)) / m_N;
                    if (log_q_est < std::log(q_tr) && log_q_est > kLogMin)
                        q = std::exp(log_q_est);
                    else
                        q = 0.5 * q_tr;
                } else if (eps_c_n <= 0.0) {
                    const double mp1 = m_M + 1.0;
                    const double log_coeff = std::log(3.0 * G * m_A / mp1) + mp1 * std::log(dt_step);
                    const double log_q_est = (std::log(q_tr) - log_coeff) / m_N;
                    if (log_q_est < std::log(q_tr) && log_q_est > kLogMin)
                        q = std::exp(log_q_est);
                    else
                        q = 0.5 * q_tr;
                } else {
                    q = (!tr_ok || 3.0 * G * d_eps_tr > q_tr) ? 0.5 * q_tr : q_tr / (1.0 + 3.0 * G * d_eps_tr / q_tr);
                }
                q = std::clamp(q, std::numeric_limits<double>::min(), q_tr);

                bool converged = false;
                for (int iter = 0; iter < 120; ++iter) {
                    double d_eps_i = 0.0;
                    double h_q_i = 0.0;
                    const bool ok = EvalCreepIncrement(m_law, m_A, m_N, m_M, dt_eff, dt_step, eps_c_n, q, d_eps_i, h_q_i);
                    const double r = ok ? (q + 3.0 * G * d_eps_i - q_tr) : std::numeric_limits<double>::infinity();

                    if (ok && std::abs(r) <= 1e-13 * q_tr) {
                        d_eps = d_eps_i;
                        h_q = h_q_i;
                        converged = true;
                        break;
                    }

                    if (r > 0.0) {
                        q_hi = q;
                    } else {
                        q_lo = q;
                    }

                    const double dr = ok ? (1.0 + 3.0 * G * h_q_i) : std::numeric_limits<double>::infinity();
                    double q_next = 0.0;
                    if (ok && std::isfinite(dr) && dr > 0.0) {
                        const double step = -r / dr;
                        const double cand = q + step;
                        if (cand > q_lo && cand < q_hi && std::isfinite(cand)) {
                            q_next = cand;
                            if (std::abs(step) <= 1e-14 * (std::abs(cand) + 1e-30 * q_tr)) {
                                q = cand;
                                EvalCreepIncrement(m_law, m_A, m_N, m_M, dt_eff, dt_step, eps_c_n, q, d_eps, h_q);
                                converged = true;
                                break;
                            }
                        } else {
                            q_next = (q_lo > 0.0 && q_hi > 10.0 * q_lo) ? std::sqrt(q_lo * q_hi) : 0.5 * (q_lo + q_hi);
                        }
                    } else {
                        q_next = (q_lo > 0.0 && q_hi > 10.0 * q_lo) ? std::sqrt(q_lo * q_hi) : 0.5 * (q_lo + q_hi);
                    }

                    if (q_next == q || (q_hi - q_lo) <= 1e-14 * (q_hi + 1e-30 * q_tr)) {
                        q = 0.5 * (q_lo + q_hi);
                        EvalCreepIncrement(m_law, m_A, m_N, m_M, dt_eff, dt_step, eps_c_n, q, d_eps, h_q);
                        converged = true;
                        break;
                    }
                    q = q_next;
                }

                if (!converged) {
                    EvalCreepIncrement(m_law, m_A, m_N, m_M, dt_eff, dt_step, eps_c_n, q, d_eps, h_q);
                }

                // For stiff relaxation (q << q_tr), recover d_eps from equilibrium to stay consistent with q.
                // Otherwise keep d_eps from EvalCreepIncrement to avoid cancellation in q_tr - q.
                if (q < 0.5 * q_tr)
                    d_eps = (q_tr - q) / (3.0 * G);
                theta = q / q_tr;
                const double denom = 1.0 + 3.0 * G * h_q;
                theta_bar = theta - ((std::isfinite(denom) && denom > 0.0) ? (1.0 / denom) : 0.0);
            }
        }
    }

    ChMatrix33d n = ChMatrix33d::Zero();
    ChMatrix33d S = S_tr;
    ChMatrix33d E_c = E_c_n;
    double eps_c = eps_c_n;

    if (d_eps > 0.0 && s_norm > 0.0) {
        n = s_tr / s_norm;
        E_c = E_c_n + (kSqrt3Over2 * d_eps) * n;
        eps_c = eps_c_n + d_eps;
        S = (S_tr.trace() / 3.0) * I + (kSqrt2Over3 * q) * n;
    }

    S_stress.ConvertFromMatrix(S);

    if (data) {
        if (E_c.allFinite() && std::isfinite(eps_c) && std::isfinite(t_end)) {
            data->E_c_trial = E_c;
            data->eps_c_trial = eps_c;
            data->t_trial = t_end;
        } else {
            data->E_c_trial = E_c_n;
            data->eps_c_trial = eps_c_n;
            data->t_trial = t_start;
        }
    }

    if (!C)
        return;

    // Consistent algorithmic tangent:
    //   C = kappa * (I x I) + 2 * G * theta * P_dev - 2 * G * theta_bar * (n x n)
    // in Voigt engineering notation {E11, E22, E33, 2*E23, 2*E13, 2*E12}.
    static constexpr int vi[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int vj[6] = {0, 1, 2, 2, 2, 1};
    C->setZero();
    for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < 6; ++b) {
            const double Isym = 0.5 * (I(vi[a], vi[b]) * I(vj[a], vj[b]) + I(vi[a], vj[b]) * I(vj[a], vi[b]));
            const double one = I(vi[a], vj[a]) * I(vi[b], vj[b]);
            (*C)(a, b) = kappa * one + 2.0 * G * theta * (Isym - one / 3.0) - 2.0 * G * theta_bar * n(vi[a], vj[a]) * n(vi[b], vj[b]);
        }
    }
}

void ChMaterial3DStressCreep::ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, const ChMatrix33d* l, ChFieldData* data_per_point, ChElementData* data_per_element) {
    auto* data = dynamic_cast<ChFieldDataCreep*>(data_per_point);
    double t_n = 0.0;
    double dt = 0.0;
    ResolveStepInterval(data, t_n, dt);
    ReturnMapping(F, t_n, dt, data, S_stress, nullptr);
}

void ChMaterial3DStressCreep::ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, double t_n, double dt, ChFieldData* data_per_point, ChElementData* data_per_element) {
    ReturnMapping(F, t_n, dt, dynamic_cast<ChFieldDataCreep*>(data_per_point), S_stress, nullptr);
}

void ChMaterial3DStressCreep::ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                                    ChMatrixNM<double, 6, 6>* D,
                                                    const ChMatrix33d& F,
                                                    const ChMatrix33d* l,
                                                    ChFieldData* data_per_point,
                                                    ChElementData* data_per_element) {
    auto* data = dynamic_cast<ChFieldDataCreep*>(data_per_point);
    double t_n = 0.0;
    double dt = 0.0;
    ResolveStepInterval(data, t_n, dt);
    ChStressTensor<> S_stress;
    ReturnMapping(F, t_n, dt, data, S_stress, &C);
    if (D)
        D->setZero();
}

void ChMaterial3DStressCreep::ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                                    ChMatrixNM<double, 6, 6>* D,
                                                    const ChMatrix33d& F,
                                                    double t_n,
                                                    double dt,
                                                    ChFieldData* data_per_point,
                                                    ChElementData* data_per_element) {
    ChStressTensor<> S_stress;
    ReturnMapping(F, t_n, dt, dynamic_cast<ChFieldDataCreep*>(data_per_point), S_stress, &C);
    if (D)
        D->setZero();
}

void ChMaterial3DStressCreep::ComputeCreepResponse(const ChMatrix33d& F,
                                                   double t_n,
                                                   double dt,
                                                   ChFieldData* data_per_point,
                                                   ChStressTensor<>& S_stress,
                                                   ChMatrixNM<double, 6, 6>* C) const {
    ReturnMapping(F, t_n, dt, dynamic_cast<ChFieldDataCreep*>(data_per_point), S_stress, C);
}

void ChMaterial3DStressCreep::ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) {
    auto* data = dynamic_cast<ChFieldDataCreep*>(data_per_point);
    if (!data)
        return;
    data->E_c = data->E_c_trial;
    data->eps_c = data->eps_c_trial;
    data->t_committed = data->t_trial;
}

}  // end namespace fea
}  // end namespace chrono
