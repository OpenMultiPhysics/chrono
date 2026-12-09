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
//
// Tests for the default implicit-integration interface of ChIntegrable and ChIntegrableIIorder.
//
// User-defined integrables implement only the equations of motion; the Newton matrices of the implicit integrators
// come from the default implementations (dense matrices, Jacobians of the forces by finite differences).
// - Damped oscillator x'' = -2 zeta w x' - w^2 x defined only through StateSolveA, integrated with the trapezoidal
//   integrator, against the exact solution
//      x(t) = exp(-zeta w t) (cos(wd t) + zeta w / wd sin(wd t)),  v(t) = -w^2 / wd exp(-zeta w t) sin(wd t),
//   wd = w sqrt(1 - zeta^2) (x(0) = 1, v(0) = 0).
// - Two unit masses on springs k1 and k2 to ground, held together by the constraint C = x1 - x2 = 0, defined through
//   LoadResidual_F, LoadResidual_CqL, LoadConstraint_C and LoadConstraint_Cqv. The pair moves as one oscillator of mass
//   2 and stiffness k1 + k2: x1 = x2 = x0 cos(w t), w^2 = (k1 + k2) / 2, with the constraint force
//   lambda = (k1 - k2) / 2 x on the first mass.
// - First-order linear ODE y' = A y (ChIntegrable with StateSolve only): the default Newton correction solves
//   (a I + b A) Dy = R, and the default F is A y.
// - An integrable that defines neither StateSolveA nor LoadResidual_F is reported, not left to recurse.
//
// =============================================================================

#include <array>
#include <cmath>
#include <stdexcept>

#include "chrono/core/ChMatrix.h"
#include "chrono/timestepper/ChIntegrable.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

// Damped oscillator, defined only by its accelerations
class DampedOscillator : public ChIntegrableIIorder {
  public:
    DampedOscillator(double w, double zeta) : m_w(w), m_zeta(zeta), m_x(1), m_v(0), m_T(0) {}

    virtual unsigned int GetNumCoordsPosLevel() override { return 1; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 1; }

    virtual void StateGather(ChState& x, ChStateDelta& v, double& T) override {
        x(0) = m_x;
        v(0) = m_v;
        T = m_T;
    }

    virtual void StateScatter(const ChState& x, const ChStateDelta& v, const double T, UpdateFlags update_flags) override {
        m_x = x(0);
        m_v = v(0);
        m_T = T;
    }

    virtual bool StateSolveA(ChStateDelta& Dvdt,
                             ChVectorDynamic<>& L,
                             const ChState& x,
                             const ChStateDelta& v,
                             const double T,
                             const double dt,
                             bool force_state_scatter,
                             UpdateFlags update_flags,
                             ChLumpingParms* lumping = nullptr) override {
        if (force_state_scatter)
            StateScatter(x, v, T, update_flags);
        Dvdt(0) = -2 * m_zeta * m_w * m_v - m_w * m_w * m_x;
        return true;
    }

    double m_w;
    double m_zeta;
    double m_x;
    double m_v;
    double m_T;
};

TEST(ChIntegrableIIorder, default_implicit_ode) {
    double w = CH_2PI;
    double zeta = 0.1;
    DampedOscillator oscillator(w, zeta);
    ChTimestepperTrapezoidal stepper(&oscillator);

    double h = 1e-3;
    int num_steps = 1000;
    for (int k = 0; k < num_steps; k++)
        stepper.Advance(h);

    // trapezoidal rule: phase error of about w t (w h)^2 / 12 = 2e-5 at t = 1
    double t = num_steps * h;
    double wd = w * std::sqrt(1 - zeta * zeta);
    double x = std::exp(-zeta * w * t) * (std::cos(wd * t) + zeta * w / wd * std::sin(wd * t));
    double v = -w * w / wd * std::exp(-zeta * w * t) * std::sin(wd * t);
    EXPECT_NEAR(oscillator.m_T, t, 1e-12);
    EXPECT_NEAR(oscillator.m_x, x, 1e-4);
    EXPECT_NEAR(oscillator.m_v, v, 1e-3);
}

// Two unit masses on springs to ground, held together by a constraint
class ConstrainedPair : public ChIntegrableIIorder {
  public:
    ConstrainedPair(double k1, double k2, double x0) : m_k1(k1), m_k2(k2), m_x{x0, x0}, m_v{0, 0}, m_T(0), m_L(0) {}

    virtual unsigned int GetNumCoordsPosLevel() override { return 2; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 2; }
    virtual unsigned int GetNumConstraints() override { return 1; }

    virtual void StateGather(ChState& x, ChStateDelta& v, double& T) override {
        x(0) = m_x[0];
        x(1) = m_x[1];
        v(0) = m_v[0];
        v(1) = m_v[1];
        T = m_T;
    }

    virtual void StateScatter(const ChState& x, const ChStateDelta& v, const double T, UpdateFlags update_flags) override {
        m_x = {x(0), x(1)};
        m_v = {v(0), v(1)};
        m_T = T;
    }

    virtual void StateGatherReactions(ChVectorDynamic<>& L) override { L(0) = m_L; }
    virtual void StateScatterReactions(const ChVectorDynamic<>& L) override { m_L = L(0); }

    // F = (-k1 x1, -k2 x2)
    virtual void LoadResidual_F(ChVectorDynamic<>& R, const double c) override {
        R(0) += c * (-m_k1 * m_x[0]);
        R(1) += c * (-m_k2 * m_x[1]);
    }

    // Cq = (1, -1)
    virtual void LoadResidual_CqL(ChVectorDynamic<>& R, const ChVectorDynamic<>& L, const double c) override {
        R(0) += c * L(0);
        R(1) -= c * L(0);
    }

    virtual void LoadConstraint_C(ChVectorDynamic<>& Qc, const double c, const double c_vel, const bool do_clamp, const double mclam) override { Qc(0) += c * (m_x[0] - m_x[1]); }

    virtual void LoadConstraint_Cqv(ChVectorDynamic<>& Qc, const ChVectorDynamic<>& w, const double c) override { Qc(0) += c * (w(0) - w(1)); }

    double m_k1;
    double m_k2;
    std::array<double, 2> m_x;
    std::array<double, 2> m_v;
    double m_T;
    double m_L;
};

TEST(ChIntegrableIIorder, default_implicit_dae) {
    double k1 = 3;
    double k2 = 1;
    double x0 = 1;
    ConstrainedPair pair(k1, k2, x0);
    ChTimestepperTrapezoidal stepper(&pair);

    double h = 1e-3;
    double w = std::sqrt((k1 + k2) / 2);
    for (int k = 1; k <= 2000; k++) {
        stepper.Advance(h);
        double t = k * h;
        double x = x0 * std::cos(w * t);
        ASSERT_NEAR(pair.m_x[0], x, 1e-5) << "step " << k;
        ASSERT_NEAR(pair.m_x[1], x, 1e-5) << "step " << k;
        ASSERT_NEAR(pair.m_x[0] - pair.m_x[1], 0, 1e-9) << "step " << k;
        // the trapezoidal integrator returns the mean multiplier over the step, i.e. near t - h/2
        ASSERT_NEAR(pair.m_L, (k1 - k2) / 2 * x0 * std::cos(w * (t - h / 2)), 1e-5) << "step " << k;
    }
}

// First-order linear ODE y' = A y, defined only by StateSolve
class LinearODE : public ChIntegrable {
  public:
    LinearODE() : m_y(1.0, -2.0), m_T(0) { m_A << -1, 2, -3, -4; }

    // y = {y0, y1}, dy/dt = {y0', y1'}
    virtual unsigned int GetNumCoordsPosLevel() override { return 1; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 1; }

    virtual void StateGather(ChState& y, double& T) override {
        y(0) = m_y(0);
        y(1) = m_y(1);
        T = m_T;
    }

    virtual void StateScatter(const ChState& y, const double T, UpdateFlags update_flags) override {
        m_y = y;
        m_T = T;
    }

    virtual bool StateSolve(ChStateDelta& Dydt,
                            ChVectorDynamic<>& L,
                            const ChState& y,
                            const double T,
                            const double dt,
                            bool force_state_scatter,
                            UpdateFlags update_flags,
                            ChLumpingParms* lumping = nullptr) override {
        if (force_state_scatter)
            StateScatter(y, T, update_flags);
        Dydt = m_A * y;
        return true;
    }

    ChMatrixNM<double, 2, 2> m_A;
    ChVectorN<double, 2> m_y;
    double m_T;
};

TEST(ChIntegrable, default_newton_correction) {
    LinearODE ode;

    // F = A y at the current state
    ChVectorDynamic<> F(2);
    F.setZero();
    ode.LoadResidual_F(F, 2.0);
    ChVectorN<double, 2> F_ref = 2.0 * ode.m_A * ode.m_y;
    EXPECT_NEAR(F(0), F_ref(0), 1e-12);
    EXPECT_NEAR(F(1), F_ref(1), 1e-12);

    // Newton correction of an implicit Euler step with step size 0.1: (I - 0.1 A) Dy = R
    double a = 1;
    double b = -0.1;
    ChState y(2, &ode);
    double T;
    ode.StateGather(y, T);
    ChVectorDynamic<> R(2);
    R << 1.0, 2.0;
    ChVectorDynamic<> Qc(0);
    ChStateDelta Dy(2, &ode);
    ChVectorDynamic<> DL(0);
    ASSERT_TRUE(ode.StateSolveCorrection(Dy, DL, R, Qc, a, b, y, T, 0.1, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, true, true));

    ChMatrixNM<double, 2, 2> G = a * ChMatrixNM<double, 2, 2>::Identity() + b * ode.m_A;
    ChVectorN<double, 2> Dy_ref = G.inverse() * R;
    EXPECT_NEAR(Dy(0), Dy_ref(0), 1e-6 * Dy_ref.norm());
    EXPECT_NEAR(Dy(1), Dy_ref(1), 1e-6 * Dy_ref.norm());

    // the state is restored after the finite differences
    EXPECT_EQ(ode.m_y(0), 1.0);
    EXPECT_EQ(ode.m_y(1), -2.0);
}

// Integrable that defines neither its accelerations nor its forces
class UndefinedForces : public ChIntegrableIIorder {
  public:
    virtual unsigned int GetNumCoordsPosLevel() override { return 1; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 1; }
};

TEST(ChIntegrableIIorder, undefined_forces) {
    UndefinedForces integrable;
    ChVectorDynamic<> R(1);
    R.setZero();
    EXPECT_THROW(integrable.LoadResidual_F(R, 1.0), std::logic_error);
}
