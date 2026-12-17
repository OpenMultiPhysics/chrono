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

#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/functions/ChFunctionBase.h"

namespace chrono {
namespace fea {

namespace {

inline void EvalNonNegativeFunc(const std::shared_ptr<ChFunction>& func, double scalar, double T, bool need_der, double& out_val, double& out_der) {
    if (!func) {
        out_val = scalar;
        out_der = 0.0;
        return;
    }
    const double val = func->GetVal(T);
    if (!std::isfinite(val) || val <= 0.0) {
        out_val = 0.0;
        out_der = 0.0;
        return;
    }
    out_val = val;
    if (need_der) {
        const double der = func->GetDer(T);
        out_der = std::isfinite(der) ? der : 0.0;
    } else {
        out_der = 0.0;
    }
}

}  // namespace

ChFieldDataPlasticJ2::ChFieldDataPlasticJ2() : alpha(0), w_p(0), alpha_trial(0), dw_p_trial(0) {
    E_p.setZero();
    beta.setZero();
    E_p_trial.setZero();
    beta_trial.setZero();
}

ChMaterial3DStressPlasticJ2::ChMaterial3DStressPlasticJ2(double young, double poisson, double yield_stress)
    : m_E(young), m_poisson(poisson), m_yield(yield_stress), m_H_iso(0), m_sigma_inf(yield_stress), m_delta(0), m_H_kin(0), m_ref_temp(0) {}

ChMaterial3DStressPlasticJ2::~ChMaterial3DStressPlasticJ2() = default;

ChMaterial3DStressPlasticJ2::MaterialParams ChMaterial3DStressPlasticJ2::EvaluateParameters(double T, bool need_T_derivs) const {
    MaterialParams p;
    if (!m_E_func) {
        p.E = m_E;
        p.dE = 0.0;
    } else {
        const double val = m_E_func->GetVal(T);
        if (std::isfinite(val) && val > 0.0) {
            p.E = val;
            if (need_T_derivs) {
                const double der = m_E_func->GetDer(T);
                p.dE = std::isfinite(der) ? der : 0.0;
            } else {
                p.dE = 0.0;
            }
        } else {
            p.E = 1e-12 * std::max(1.0, m_E);
            p.dE = 0.0;
        }
    }

    const double inv_2_1pnu = 1.0 / (2.0 * (1.0 + m_poisson));
    const double nu_factor = m_poisson / ((1.0 + m_poisson) * (1.0 - 2.0 * m_poisson));
    const double kappa_factor = 1.0 / (3.0 * (1.0 - 2.0 * m_poisson));
    p.mu = p.E * inv_2_1pnu;
    p.dmu = p.dE * inv_2_1pnu;
    p.lambda = p.E * nu_factor;
    p.dlambda = p.dE * nu_factor;
    p.kappa = p.E * kappa_factor;
    p.dkappa = p.dE * kappa_factor;

    EvalNonNegativeFunc(m_yield_func, m_yield, T, need_T_derivs, p.sigma_y, p.dsigma_y);
    EvalNonNegativeFunc(m_H_iso_func, m_H_iso, T, need_T_derivs, p.H_iso, p.dH_iso);
    EvalNonNegativeFunc(m_sigma_inf_func, m_sigma_inf, T, need_T_derivs, p.sigma_inf, p.dsigma_inf);
    EvalNonNegativeFunc(m_H_kin_func, m_H_kin, T, need_T_derivs, p.H_kin, p.dH_kin);
    return p;
}

double ChMaterial3DStressPlasticJ2::GetYoungModulus(double T) const {
    if (!m_E_func)
        return m_E;
    const double val = m_E_func->GetVal(T);
    return (std::isfinite(val) && val > 0.0) ? val : 1e-12 * std::max(1.0, m_E);
}

double ChMaterial3DStressPlasticJ2::GetYieldStress(double T) const {
    double val = 0.0, der = 0.0;
    EvalNonNegativeFunc(m_yield_func, m_yield, T, false, val, der);
    return val;
}

double ChMaterial3DStressPlasticJ2::GetIsotropicHardeningModulus(double T) const {
    double val = 0.0, der = 0.0;
    EvalNonNegativeFunc(m_H_iso_func, m_H_iso, T, false, val, der);
    return val;
}

double ChMaterial3DStressPlasticJ2::GetSaturationStress(double T) const {
    double val = 0.0, der = 0.0;
    EvalNonNegativeFunc(m_sigma_inf_func, m_sigma_inf, T, false, val, der);
    return val;
}

double ChMaterial3DStressPlasticJ2::GetKinematicHardeningModulus(double T) const {
    double val = 0.0, der = 0.0;
    EvalNonNegativeFunc(m_H_kin_func, m_H_kin, T, false, val, der);
    return val;
}

double ChMaterial3DStressPlasticJ2::ComputeYieldStress(double alpha) const {
    if (!HasTemperatureDependence())
        return m_yield + m_H_iso * alpha + (m_sigma_inf - m_yield) * (1 - std::exp(-m_delta * alpha));
    return ComputeYieldStress(alpha, m_ref_temp);
}

double ChMaterial3DStressPlasticJ2::ComputeYieldStress(double alpha, double T) const {
    const double sy = GetYieldStress(T);
    const double H = GetIsotropicHardeningModulus(T);
    const double sinf = GetSaturationStress(T);
    return sy + H * alpha + (sinf - sy) * (1 - std::exp(-m_delta * alpha));
}

std::unique_ptr<ChFieldData> ChMaterial3DStressPlasticJ2::CreateMaterialPointData() const {
    return std::make_unique<ChFieldDataPlasticJ2>();
}

void ChMaterial3DStressPlasticJ2::ReturnMapping(const ChMatrix33d& F,
                                                double T,
                                                ChFieldDataPlasticJ2* data,
                                                ChStressTensor<>& S_stress,
                                                ChMatrixNM<double, 6, 6>* C,
                                                ChStressTensor<>* dS_dT,
                                                ChStressTensor<>* ddw_p_dE,
                                                double* ddw_p_dT) const {
    const bool need_T_derivs = (dS_dT != nullptr || ddw_p_dT != nullptr);
    const MaterialParams p = EvaluateParameters(T, need_T_derivs);
    const double mu = p.mu;
    const double lambda = p.lambda;
    const double kappa = p.kappa;
    const double sqrt23 = std::sqrt(2.0 / 3.0);
    const ChMatrix33d I = ChMatrix33d::Identity();

    // Committed plastic state (virgin material if no per-point data)
    ChMatrix33d E_p_n = ChMatrix33d::Zero();
    ChMatrix33d beta_n = ChMatrix33d::Zero();
    double alpha_n = 0;
    if (data) {
        E_p_n = data->E_p;
        beta_n = data->beta;
        alpha_n = data->alpha;
    }

    // Green-Lagrange strain and elastic trial stress
    ChMatrix33d E = 0.5 * (F.transpose() * F - I);
    ChMatrix33d E_e = E - E_p_n;
    ChMatrix33d S = lambda * E_e.trace() * I + 2.0 * mu * E_e;

    // Relative stress of the trial state and yield function
    ChMatrix33d xi = S - (S.trace() / 3.0) * I - beta_n;
    double xi_norm = xi.norm();

    ChMatrix33d E_p = E_p_n;
    ChMatrix33d beta = beta_n;
    double alpha = alpha_n;
    double dgamma = 0;
    double dw_p = 0;
    ChMatrix33d n = ChMatrix33d::Zero();

    if (!F.allFinite() || !S.allFinite() || !std::isfinite(xi_norm)) {
        S_stress.setZero();
        if (data) {
            data->E_p_trial = E_p_n;
            data->beta_trial = beta_n;
            data->alpha_trial = alpha_n;
            data->dw_p_trial = 0.0;
        }
        if (dS_dT)
            dS_dT->setZero();
        if (ddw_p_dE)
            ddw_p_dE->setZero();
        if (ddw_p_dT)
            *ddw_p_dT = 0.0;
        if (!C)
            return;
        const int vi[6] = {0, 1, 2, 1, 0, 0};
        const int vj[6] = {0, 1, 2, 2, 2, 1};
        C->setZero();
        for (int a = 0; a < 6; ++a) {
            for (int b = 0; b < 6; ++b) {
                double Isym = 0.5 * (I(vi[a], vi[b]) * I(vj[a], vj[b]) + I(vi[a], vj[b]) * I(vj[a], vi[b]));
                double one = I(vi[a], vj[a]) * I(vi[b], vj[b]);
                (*C)(a, b) = kappa * one + 2.0 * mu * (Isym - one / 3.0);
            }
        }
        return;
    }

    const double exp_n = std::exp(-m_delta * alpha_n);
    const double K_n = p.sigma_y + p.H_iso * alpha_n + (p.sigma_inf - p.sigma_y) * (1.0 - exp_n);
    double K = K_n;
    double dK = p.H_iso + (p.sigma_inf - p.sigma_y) * m_delta * exp_n;
    double f_trial = xi_norm - sqrt23 * K_n;
    if (f_trial > 0 && xi_norm > 0) {
        // Radial return: solve g(dgamma) = |xi_trial| - sqrt(2/3) K(alpha_n + sqrt(2/3) dgamma, T) - (2 mu + 2/3 H_kin) dgamma = 0
        // by Newton iterations (one iteration for linear hardening, monotone convergence for Voce hardening)
        n = xi / xi_norm;
        for (int iter = 0; iter < 50; ++iter) {
            alpha = alpha_n + sqrt23 * dgamma;
            double exp_term = std::exp(-m_delta * alpha);
            if (!std::isfinite(exp_term))
                break;
            K = p.sigma_y + p.H_iso * alpha + (p.sigma_inf - p.sigma_y) * (1.0 - exp_term);
            double g = xi_norm - sqrt23 * K - (2.0 * mu + 2.0 / 3.0 * p.H_kin) * dgamma;
            dK = p.H_iso + (p.sigma_inf - p.sigma_y) * m_delta * exp_term;
            double dg = -(2.0 * mu + 2.0 / 3.0 * (dK + p.H_kin));
            if (!std::isfinite(g) || !std::isfinite(dg) || !(dg < 0.0))
                break;
            double step = -g / dg;
            if (!std::isfinite(step))
                break;
            dgamma = std::max(0.0, dgamma + step);
            if (std::abs(step) <= 1e-14 * (std::abs(dgamma) + 1e-30))
                break;
        }
        alpha = alpha_n + sqrt23 * dgamma;
        const double exp_term = std::exp(-m_delta * alpha);
        if (!std::isfinite(alpha) || !std::isfinite(exp_term) || dgamma < 0.0) {
            dgamma = 0.0;
            alpha = alpha_n;
            K = K_n;
            dK = p.H_iso + (p.sigma_inf - p.sigma_y) * m_delta * exp_n;
        } else {
            K = p.sigma_y + p.H_iso * alpha + (p.sigma_inf - p.sigma_y) * (1.0 - exp_term);
            dK = p.H_iso + (p.sigma_inf - p.sigma_y) * m_delta * exp_term;
            E_p = E_p_n + dgamma * n;
            beta = beta_n + (2.0 / 3.0 * p.H_kin * dgamma) * n;
            S -= (2.0 * mu * dgamma) * n;

            // Midpoint plastic work increment (exact for linear isotropic + linear kinematic hardening)
            const double dalpha = sqrt23 * dgamma;
            const double beta_n_dot_n = beta_n.cwiseProduct(n).sum();
            dw_p = 0.5 * (K_n + K) * dalpha + dgamma * beta_n_dot_n + (1.0 / 3.0) * p.H_kin * dgamma * dgamma;
        }
    }

    S_stress.ConvertFromMatrix(S);

    if (data) {
        if (std::isfinite(alpha) && E_p.allFinite() && beta.allFinite() && std::isfinite(dw_p)) {
            data->E_p_trial = E_p;
            data->beta_trial = beta;
            data->alpha_trial = alpha;
            data->dw_p_trial = dw_p;
        } else {
            data->E_p_trial = E_p_n;
            data->beta_trial = beta_n;
            data->alpha_trial = alpha_n;
            data->dw_p_trial = 0.0;
        }
    }

    if (dS_dT || ddw_p_dE || ddw_p_dT) {
        if (dgamma > 0 && xi_norm > 0 && mu > 0) {
            const double exp_term = std::exp(-m_delta * alpha);
            const double dalpha = sqrt23 * dgamma;
            const double D_g = 2.0 * mu + (2.0 / 3.0) * (dK + p.H_kin);
            const double inv_Dg = (std::isfinite(D_g) && std::abs(D_g) > 1e-30) ? (1.0 / D_g) : 0.0;
            const double beta_n_dot_n = beta_n.cwiseProduct(n).sum();
            const double ddw_ddg = sqrt23 * 0.5 * (K_n + K + dK * dalpha) + beta_n_dot_n + (2.0 / 3.0) * p.H_kin * dgamma;

            if (ddw_p_dE) {
                ChMatrix33d ddw_dE_mat = (ddw_ddg * 2.0 * mu * inv_Dg) * n + (2.0 * mu * dgamma / xi_norm) * (beta_n - beta_n_dot_n * n);
                ddw_p_dE->ConvertFromMatrix(ddw_dE_mat);
            }

            if (dS_dT || ddw_p_dT) {
                const double n_dot_Ee = n.cwiseProduct(E_e).sum();
                ChMatrix33d dn_dT_mat = ChMatrix33d::Zero();
                if (p.dmu != 0.0) {
                    ChMatrix33d dev_Ee = E_e - (E_e.trace() / 3.0) * I;
                    dn_dT_mat = (2.0 * p.dmu / xi_norm) * (dev_Ee - n_dot_Ee * n);
                }
                const double K_T_n = p.dsigma_y * exp_n + p.dH_iso * alpha_n + p.dsigma_inf * (1.0 - exp_n);
                const double K_T = p.dsigma_y * exp_term + p.dH_iso * alpha + p.dsigma_inf * (1.0 - exp_term);
                const double ddg_dT = inv_Dg * (2.0 * p.dmu * n_dot_Ee - sqrt23 * K_T - (2.0 * p.dmu + (2.0 / 3.0) * p.dH_kin) * dgamma);

                if (dS_dT) {
                    ChMatrix33d dS_dT_mat = p.dlambda * E_e.trace() * I + 2.0 * p.dmu * E_e - (2.0 * p.dmu * dgamma + 2.0 * mu * ddg_dT) * n - (2.0 * mu * dgamma) * dn_dT_mat;
                    dS_dT->ConvertFromMatrix(dS_dT_mat);
                }
                if (ddw_p_dT) {
                    *ddw_p_dT = 0.5 * (K_T_n + K_T) * dalpha + (1.0 / 3.0) * p.dH_kin * dgamma * dgamma + ddw_ddg * ddg_dT + dgamma * beta_n.cwiseProduct(dn_dT_mat).sum();
                }
            }
        } else {
            if (dS_dT) {
                ChMatrix33d dS_dT_mat = p.dlambda * E_e.trace() * I + 2.0 * p.dmu * E_e;
                dS_dT->ConvertFromMatrix(dS_dT_mat);
            }
            if (ddw_p_dE)
                ddw_p_dE->setZero();
            if (ddw_p_dT)
                *ddw_p_dT = 0.0;
        }
    }

    if (!C)
        return;

    // Tangent modulus dS = C * dE, with E in Voigt "engineering" notation {E11 E22 E33 2E23 2E13 2E12}:
    //   C = kappa 1x1 + 2 mu theta I_dev - 2 mu theta_bar n x n
    // with theta = 1 - 2 mu dgamma / |xi_trial| and theta_bar = 1 / (1 + (K' + H_kin) / (3 mu)) - (1 - theta)
    // (theta = 1, theta_bar = 0 in the elastic case).
    double theta = 1;
    double theta_bar = 0;
    if (dgamma > 0 && xi_norm > 0 && mu > 0) {
        double denom = 1.0 + (dK + p.H_kin) / (3.0 * mu);
        theta = 1 - 2.0 * mu * dgamma / xi_norm;
        theta_bar = (std::isfinite(denom) && std::abs(denom) > 1e-30 ? 1.0 / denom : 0.0) - (1 - theta);
    }
    const int vi[6] = {0, 1, 2, 1, 0, 0};
    const int vj[6] = {0, 1, 2, 2, 2, 1};
    C->setZero();
    for (int a = 0; a < 6; ++a) {
        for (int b = 0; b < 6; ++b) {
            // symmetric 4th order identity I_ijkl = (d_ik d_jl + d_il d_jk) / 2 and 1x1
            double Isym = 0.5 * (I(vi[a], vi[b]) * I(vj[a], vj[b]) + I(vi[a], vj[b]) * I(vj[a], vi[b]));
            double one = I(vi[a], vj[a]) * I(vi[b], vj[b]);
            (*C)(a, b) = kappa * one + 2.0 * mu * theta * (Isym - one / 3.0) - 2.0 * mu * theta_bar * n(vi[a], vj[a]) * n(vi[b], vj[b]);
        }
    }
}

void ChMaterial3DStressPlasticJ2::ComputeStress(ChStressTensor<>& S_stress,
                                                const ChMatrix33d& F,
                                                const ChMatrix33d* l,
                                                ChFieldData* data_per_point,
                                                ChElementData* data_per_element) {
    ReturnMapping(F, m_ref_temp, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, nullptr, nullptr, nullptr, nullptr);
}

void ChMaterial3DStressPlasticJ2::ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, double T, ChFieldData* data_per_point, ChElementData* data_per_element) {
    ReturnMapping(F, T, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, nullptr, nullptr, nullptr, nullptr);
}

void ChMaterial3DStressPlasticJ2::ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                                        ChMatrixNM<double, 6, 6>* D,
                                                        const ChMatrix33d& F,
                                                        const ChMatrix33d* l,
                                                        ChFieldData* data_per_point,
                                                        ChElementData* data_per_element) {
    ChStressTensor<> S_stress;
    ReturnMapping(F, m_ref_temp, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, &C, nullptr, nullptr, nullptr);

    // Rate independent: no damping tangent. It must be initialized whenever the caller provides it.
    if (D)
        D->setZero();
}

void ChMaterial3DStressPlasticJ2::ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                                        ChMatrixNM<double, 6, 6>* D,
                                                        const ChMatrix33d& F,
                                                        double T,
                                                        ChFieldData* data_per_point,
                                                        ChElementData* data_per_element) {
    ChStressTensor<> S_stress;
    ReturnMapping(F, T, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, &C, nullptr, nullptr, nullptr);

    if (D)
        D->setZero();
}

void ChMaterial3DStressPlasticJ2::ComputeThermoMechanicalResponse(const ChMatrix33d& F,
                                                                  double T,
                                                                  ChFieldData* data_per_point,
                                                                  ChStressTensor<>& S_stress,
                                                                  ChMatrixNM<double, 6, 6>* C,
                                                                  ChStressTensor<>* dS_dT,
                                                                  ChStressTensor<>* ddw_p_dE,
                                                                  double* ddw_p_dT) const {
    ReturnMapping(F, T, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, C, dS_dT, ddw_p_dE, ddw_p_dT);
}

void ChMaterial3DStressPlasticJ2::ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) {
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point);
    if (!data)
        return;
    data->E_p = data->E_p_trial;
    data->beta = data->beta_trial;
    data->alpha = data->alpha_trial;
    data->w_p += data->dw_p_trial;
    data->dw_p_trial = 0.0;
}

}  // end namespace fea
}  // end namespace chrono
