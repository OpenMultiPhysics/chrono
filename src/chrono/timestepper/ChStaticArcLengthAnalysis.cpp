// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "chrono/timestepper/ChStaticArcLengthAnalysis.h"

namespace chrono {

ChStaticArcLengthAnalysis::ChStaticArcLengthAnalysis()
    : ChStaticAnalysis(),
      m_verbose(false),
      m_max_steps(100),
      m_final_load_factor(1),
      m_initial_increment(0.1),
      m_min_ratio(1e-4),
      m_max_ratio(10),
      m_psi(0),
      m_desired_iters(4),
      m_max_iters(20),
      m_use_correction_test(true),
      m_reltol(1e-4),
      m_abstol(1e-8),
      m_load_factor(0),
      m_num_steps(0),
      m_final_reached(false),
      m_T(0) {}

void ChStaticArcLengthAnalysis::SetArcLengthBounds(double min_ratio, double max_ratio) {
    m_min_ratio = min_ratio;
    m_max_ratio = max_ratio;
}

void ChStaticArcLengthAnalysis::SetCorrectionTolerance(double reltol, double abstol) {
    m_use_correction_test = true;
    m_reltol = reltol;
    m_abstol = abstol;
}

void ChStaticArcLengthAnalysis::SetResidualTolerance(double tol) {
    m_use_correction_test = false;
    m_abstol = tol;
}

void ChStaticArcLengthAnalysis::EvaluateResidual(const ChState& x, double lambda, ChVectorDynamic<>& R, ChVectorDynamic<>& Qc, ChVectorDynamic<>* Fref) {
    ChIntegrableIIorder* integrable = static_cast<ChIntegrableIIorder*>(m_integrable);

    // F(lambda + 1), then F(lambda): the loads are left at lambda
    if (Fref) {
        m_callback->OnLoadScaling(lambda + 1);
        integrable->StateScatter(x, m_V, m_T, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        Fref->setZero(integrable->GetNumCoordsVelLevel());
        integrable->LoadResidual_F(*Fref, 1.0);
    }

    m_callback->OnLoadScaling(lambda);
    integrable->StateScatter(x, m_V, m_T, UpdateFlags::UPDATE_ALL_NO_VISUAL);
    R.setZero(integrable->GetNumCoordsVelLevel());
    integrable->LoadResidual_F(R, 1.0);

    if (Fref)
        *Fref -= R;

    integrable->LoadResidual_CqL(R, L, 1.0);
    Qc.setZero(integrable->GetNumConstraints());
    integrable->LoadConstraint_C(Qc, 1.0, 0.0);
}

bool ChStaticArcLengthAnalysis::Converged(const ChVectorDynamic<>& R, const ChVectorDynamic<>& Qc) const {
    double R_norm = R.size() ? R.lpNorm<Eigen::Infinity>() : 0.0;
    double Qc_norm = Qc.size() ? Qc.lpNorm<Eigen::Infinity>() : 0.0;
    if (m_verbose)
        std::cout << "      |R|_inf = " << R_norm << "  |Qc|_inf = " << Qc_norm << std::endl;
    return R_norm < m_abstol && Qc_norm < m_abstol;
}

bool ChStaticArcLengthAnalysis::Converged(const ChState& x_old, const ChState& x_new, double lambda, double dlambda) const {
    ChState correction = x_new - x_old;
    ChVectorDynamic<> ewt = (m_reltol * x_new.cwiseAbs() + m_abstol).cwiseInverse();
    double Dx_norm = correction.wrmsNorm(ewt);
    if (m_verbose)
        std::cout << "      |Dx|_wrms = " << Dx_norm << "  |Dlambda| = " << std::abs(dlambda) << std::endl;
    return Dx_norm < 1 && std::abs(dlambda) <= m_reltol * std::abs(lambda) + m_abstol;
}

bool ChStaticArcLengthAnalysis::SolveAtLoadFactor(ChState& x, double lambda) {
    ChIntegrableIIorder* integrable = static_cast<ChIntegrableIIorder*>(m_integrable);

    ChStateDelta Dx(integrable->GetNumCoordsVelLevel(), integrable);
    ChVectorDynamic<> Dl(integrable->GetNumConstraints());
    ChVectorDynamic<> R;
    ChVectorDynamic<> Qc;
    Dx.setZero(integrable->GetNumCoordsVelLevel(), integrable);
    Dl.setZero();

    for (int i = 0; i < m_max_iters; ++i) {
        EvaluateResidual(x, lambda, R, Qc, nullptr);
        if (!m_use_correction_test && Converged(R, Qc))
            return true;

        if (!integrable->StateSolveCorrection(Dx, Dl, R, Qc, 0, 0, -1.0, x, m_V, m_T, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, true, true))
            return false;

        ChState x_old = x;
        x = x + Dx;
        L += Dl;

        if (m_use_correction_test && Converged(x_old, x, lambda, 0))
            return true;
    }

    if (!m_use_correction_test) {
        EvaluateResidual(x, lambda, R, Qc, nullptr);
        return Converged(R, Qc);
    }
    return false;
}

void ChStaticArcLengthAnalysis::StaticAnalysis() {
    if (!m_callback)
        throw std::runtime_error("ChStaticArcLengthAnalysis: no load callback (see SetLoadCallback)");

    ChIntegrableIIorder* integrable = static_cast<ChIntegrableIIorder*>(m_integrable);
    const int nv = integrable->GetNumCoordsVelLevel();
    const int nc = integrable->GetNumConstraints();

    m_load_factor = 0;
    m_num_steps = 0;
    m_final_reached = false;

    // Set up main vectors, speeds set to zero
    X.resize(integrable->GetNumCoordsPosLevel());
    m_V.setZero(nv, integrable);
    integrable->StateGather(X, m_V, m_T);
    m_V.setZero(nv, integrable);
    integrable->StateScatter(X, m_V, m_T, UpdateFlags::UPDATE_ALL);
    L.setZero(nc);

    // Start of the path: equilibrium at load factor 0
    double lambda = 0;
    bool ok = SolveAtLoadFactor(X, lambda);
    m_callback->OnLoadScaling(lambda);
    integrable->StateScatter(X, m_V, m_T, UpdateFlags::UPDATE_ALL);
    integrable->StateScatterReactions(L);
    if (!ok) {
        if (m_verbose)
            std::cout << "Arc-length analysis: no equilibrium at load factor 0" << std::endl;
        return;
    }
    integrable->StateOnEndStep(m_T);
    m_callback->OnStepConverged(lambda, 0, this);

    ChState Xn = X;
    ChVectorDynamic<> Ln = L;

    ChStateDelta Dx(nv, integrable);       // increment of the step
    ChStateDelta Dx_prev(nv, integrable);  // increment of the previous step
    ChStateDelta dx(nv, integrable);
    ChStateDelta dx_R(nv, integrable);  // correction for the residual
    ChStateDelta dx_F(nv, integrable);  // correction for the reference load
    Dx.setZero(nv, integrable);
    Dx_prev.setZero(nv, integrable);
    dx.setZero(nv, integrable);
    dx_R.setZero(nv, integrable);
    dx_F.setZero(nv, integrable);
    ChVectorDynamic<> dl_R(nc);
    ChVectorDynamic<> dl_F(nc);
    ChVectorDynamic<> Qc0(nc);  // no constraint violation for the reference load
    dl_R.setZero();
    dl_F.setZero();
    Qc0.setZero();
    ChVectorDynamic<> R;
    ChVectorDynamic<> Qc;
    ChVectorDynamic<> Fref;

    const double psi2 = m_psi * m_psi;
    double Dlambda_prev = 0;
    bool have_prev = false;
    double ds = 0;
    double ds_min = 0;
    double ds_max = 0;

    for (int step = 1; step <= m_max_steps; ++step) {
        const double lambda_n = lambda;
        double Dlambda = 0;
        int iters = 0;
        bool converged = false;

        while (!converged) {
            // Predictor: tangent direction at the last converged point
            X = Xn;
            L = Ln;
            EvaluateResidual(X, lambda_n, R, Qc, &Fref);
            double Fref2 = Fref.squaredNorm();
            bool solved = integrable->StateSolveCorrection(dx_F, dl_F, Fref, Qc0, 0, 0, -1.0, X, m_V, m_T, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, true, true);
            double norm = std::sqrt(dx_F.squaredNorm() + psi2 * Fref2);
            if (!solved || !(norm > 0)) {
                if (m_verbose)
                    std::cout << "Arc-length analysis: no tangent direction at load factor " << lambda_n << std::endl;
                break;
            }
            if (ds == 0) {
                ds = std::abs(m_initial_increment) * norm;
                ds_min = std::max(m_min_ratio, 1e-12) * ds;
                ds_max = std::max(m_max_ratio, 1.0) * ds;
            }

            // Direction: towards the final load factor at the first step, then along the previous increment
            double sign = (m_final_load_factor >= lambda_n) ? 1.0 : -1.0;
            if (have_prev)
                sign = (Dx_prev.dot(dx_F) + psi2 * Dlambda_prev * Fref2 >= 0) ? 1.0 : -1.0;

            Dlambda = sign * ds / norm;
            Dx = dx_F * Dlambda;
            X = Xn + Dx;
            L = Ln + dl_F * Dlambda;
            lambda = lambda_n + Dlambda;

            if (m_verbose)
                std::cout << "Arc-length step " << step << ", arc length " << ds << ", predicted load factor " << lambda << std::endl;

            // Corrector: Newton iterations on the equilibrium and the arc-length constraint
            for (iters = 1; iters <= m_max_iters; ++iters) {
                EvaluateResidual(X, lambda, R, Qc, &Fref);
                if (!m_use_correction_test && Converged(R, Qc)) {
                    converged = true;
                    break;
                }

                // Two solves with one factorization of the tangent matrix
                if (!integrable->StateSolveCorrection(dx_R, dl_R, R, Qc, 0, 0, -1.0, X, m_V, m_T, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, true, true) ||
                    !integrable->StateSolveCorrection(dx_F, dl_F, Fref, Qc0, 0, 0, -1.0, X, m_V, m_T, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, false, false))
                    break;
                Fref2 = Fref.squaredNorm();

                // Load factor correction: |Dx + dx_R + dlambda dx_F|^2 + psi^2 (Dlambda + dlambda)^2 |Fref|^2 = ds^2
                ChVectorDynamic<> w = Dx + dx_R;
                double a1 = dx_F.squaredNorm() + psi2 * Fref2;
                double a2 = 2 * (dx_F.dot(w) + psi2 * Dlambda * Fref2);
                double a3 = w.squaredNorm() + psi2 * Dlambda * Dlambda * Fref2 - ds * ds;
                double disc = a2 * a2 - 4 * a1 * a3;
                if (!(a1 > 0) || disc < 0)
                    break;
                double root1 = (-a2 + std::sqrt(disc)) / (2 * a1);
                double root2 = (-a2 - std::sqrt(disc)) / (2 * a1);

                // Root whose step increment is closest in direction to the current one
                auto alignment = [&](double r) { return (w + dx_F * r).dot(Dx) + psi2 * (Dlambda + r) * Dlambda * Fref2; };
                double dlambda = alignment(root1) >= alignment(root2) ? root1 : root2;

                dx = dx_R + dx_F * dlambda;
                ChState X_old = X;
                X = X + dx;
                L += dl_R + dl_F * dlambda;
                Dx = Dx + dx;
                lambda += dlambda;
                Dlambda += dlambda;

                if (m_use_correction_test && Converged(X_old, X, lambda, dlambda)) {
                    converged = true;
                    break;
                }
            }

            if (!converged) {
                ds *= 0.5;
                if (m_verbose)
                    std::cout << "Arc-length step " << step << " not converged, arc length halved to " << ds << std::endl;
                if (!(ds >= ds_min))
                    break;
            }
        }

        if (!converged) {
            // Keep the last converged point of the path
            X = Xn;
            L = Ln;
            lambda = lambda_n;
            m_callback->OnLoadScaling(lambda);
            integrable->StateScatter(X, m_V, m_T, UpdateFlags::UPDATE_ALL);
            integrable->StateScatterReactions(L);
            if (m_verbose)
                std::cout << "Arc-length analysis stopped at load factor " << lambda << std::endl;
            return;
        }

        // Final load factor passed in this step: correct the point to exactly the final load factor, from the state
        // interpolated in the step
        bool crossed = lambda != lambda_n && (lambda - m_final_load_factor) * (lambda_n - m_final_load_factor) <= 0;
        if (crossed && lambda != m_final_load_factor) {
            ChState X_step = X;
            ChVectorDynamic<> L_step = L;
            double t = (m_final_load_factor - lambda_n) / (lambda - lambda_n);
            X = Xn + Dx * t;
            L = Ln + (L_step - Ln) * t;
            if (SolveAtLoadFactor(X, m_final_load_factor)) {
                lambda = m_final_load_factor;
            } else {
                X = X_step;
                L = L_step;
            }
        }

        // Accept the point
        Dx_prev = Dx;
        Dlambda_prev = lambda - lambda_n;
        have_prev = true;
        Xn = X;
        Ln = L;
        m_load_factor = lambda;
        m_num_steps = step;

        m_callback->OnLoadScaling(lambda);
        integrable->StateScatter(X, m_V, m_T, UpdateFlags::UPDATE_ALL);
        integrable->StateScatterReactions(L);
        integrable->StateOnEndStep(m_T);
        m_callback->OnStepConverged(lambda, step, this);

        if (m_verbose)
            std::cout << "Arc-length step " << step << " converged in " << iters << " iterations, load factor " << lambda << std::endl;

        if (crossed) {
            m_final_reached = true;
            break;
        }

        // Adapt the arc length to the number of Newton iterations
        double ratio = std::sqrt(static_cast<double>(m_desired_iters) / std::max(iters, 1));
        ds = std::min(std::max(ds * std::min(std::max(ratio, 0.5), 2.0), ds_min), ds_max);
    }
}

}  // end namespace chrono
