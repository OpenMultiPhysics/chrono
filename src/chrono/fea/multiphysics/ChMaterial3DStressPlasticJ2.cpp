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

#include <cmath>

#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"

namespace chrono {
namespace fea {

ChFieldDataPlasticJ2::ChFieldDataPlasticJ2() : alpha(0), alpha_trial(0) {
    E_p.setZero();
    beta.setZero();
    E_p_trial.setZero();
    beta_trial.setZero();
}

ChMaterial3DStressPlasticJ2::ChMaterial3DStressPlasticJ2(double young, double poisson, double yield_stress)
    : m_E(young), m_poisson(poisson), m_yield(yield_stress), m_H_iso(0), m_sigma_inf(yield_stress), m_delta(0), m_H_kin(0) {}

double ChMaterial3DStressPlasticJ2::ComputeYieldStress(double alpha) const {
    return m_yield + m_H_iso * alpha + (m_sigma_inf - m_yield) * (1 - std::exp(-m_delta * alpha));
}

std::unique_ptr<ChFieldData> ChMaterial3DStressPlasticJ2::CreateMaterialPointData() const {
    return std::make_unique<ChFieldDataPlasticJ2>();
}

void ChMaterial3DStressPlasticJ2::ReturnMapping(const ChMatrix33d& F, ChFieldDataPlasticJ2* data, ChStressTensor<>& S_stress, ChMatrixNM<double, 6, 6>* C) const {
    const double mu = GetShearModulus();
    const double lambda = GetLameFirstParam();
    const double kappa = lambda + 2.0 * mu / 3.0;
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
    ChMatrix33d n = ChMatrix33d::Zero();

    if (!F.allFinite() || !S.allFinite() || !std::isfinite(xi_norm)) {
        S_stress.setZero();
        if (data) {
            data->E_p_trial = E_p_n;
            data->beta_trial = beta_n;
            data->alpha_trial = alpha_n;
        }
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

    double f_trial = xi_norm - sqrt23 * ComputeYieldStress(alpha_n);
    if (f_trial > 0 && xi_norm > 0) {
        // Radial return: solve g(dgamma) = |xi_trial| - sqrt(2/3) K(alpha_n + sqrt(2/3) dgamma) - (2 mu + 2/3 H_kin)
        // dgamma = 0 by Newton iterations (one iteration for linear hardening, monotone convergence for Voce hardening)
        n = xi / xi_norm;
        for (int iter = 0; iter < 50; ++iter) {
            alpha = alpha_n + sqrt23 * dgamma;
            double exp_term = std::exp(-m_delta * alpha);
            if (!std::isfinite(exp_term))
                break;
            double K = m_yield + m_H_iso * alpha + (m_sigma_inf - m_yield) * (1.0 - exp_term);
            double g = xi_norm - sqrt23 * K - (2.0 * mu + 2.0 / 3.0 * m_H_kin) * dgamma;
            double dK = m_H_iso + (m_sigma_inf - m_yield) * m_delta * exp_term;
            double dg = -(2.0 * mu + 2.0 / 3.0 * (dK + m_H_kin));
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
        if (!std::isfinite(alpha) || dgamma < 0.0) {
            dgamma = 0.0;
            alpha = alpha_n;
        }
        E_p = E_p_n + dgamma * n;
        beta = beta_n + (2.0 / 3.0 * m_H_kin * dgamma) * n;
        S -= (2.0 * mu * dgamma) * n;
    }

    S_stress.ConvertFromMatrix(S);

    if (data) {
        if (std::isfinite(alpha) && E_p.allFinite() && beta.allFinite()) {
            data->E_p_trial = E_p;
            data->beta_trial = beta;
            data->alpha_trial = alpha;
        } else {
            data->E_p_trial = E_p_n;
            data->beta_trial = beta_n;
            data->alpha_trial = alpha_n;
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
        double exp_term = std::exp(-m_delta * alpha);
        double dK = std::isfinite(exp_term) ? (m_H_iso + (m_sigma_inf - m_yield) * m_delta * exp_term) : m_H_iso;
        double denom = 1.0 + (dK + m_H_kin) / (3.0 * mu);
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
    ReturnMapping(F, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, nullptr);
}

void ChMaterial3DStressPlasticJ2::ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                                        ChMatrixNM<double, 6, 6>* D,
                                                        const ChMatrix33d& F,
                                                        const ChMatrix33d* l,
                                                        ChFieldData* data_per_point,
                                                        ChElementData* data_per_element) {
    ChStressTensor<> S_stress;
    ReturnMapping(F, dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point), S_stress, &C);

    // Rate independent: no damping tangent. It must be initialized whenever the caller provides it.
    if (D)
        D->setZero();
}

void ChMaterial3DStressPlasticJ2::ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) {
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_per_point);
    if (!data)
        return;
    data->E_p = data->E_p_trial;
    data->beta = data->beta_trial;
    data->alpha = data->alpha_trial;
}

}  // end namespace fea
}  // end namespace chrono
