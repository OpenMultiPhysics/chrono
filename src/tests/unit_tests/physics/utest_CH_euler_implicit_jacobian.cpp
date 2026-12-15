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
// Unit tests for ChTimestepperEulerImplicit:
// - Honoring JacobianUpdate strategies (EVERY_ITERATION, EVERY_STEP, AUTOMATIC, NEVER)
// - WRMS convergence test preventing stalls when floating-point force scale
//   exceeds abstolS
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

class CubicSpringLoad : public ChLoadCustom {
  public:
    CubicSpringLoad(std::shared_ptr<ChBody> body, double k1, double k3) : ChLoadCustom(body), m_k1(k1), m_k3(k3) {}
    virtual CubicSpringLoad* Clone() const override { return new CubicSpringLoad(*this); }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        const double x = state_x ? (*state_x)(0) : std::dynamic_pointer_cast<ChBody>(loadable)->GetPos().x();
        load_Q.setZero();
        load_Q(0) = -m_k1 * x - m_k3 * x * x * x;
    }

    virtual bool IsStiff() override { return true; }

  private:
    double m_k1;
    double m_k3;
};

class RadiationDampingLoad : public ChLoadCustom {
  public:
    RadiationDampingLoad(std::shared_ptr<ChBody> body, double k_rad, double T_env)
        : ChLoadCustom(body), m_k_rad(k_rad), m_T_env4(std::pow(T_env, 4)) {}
    virtual RadiationDampingLoad* Clone() const override { return new RadiationDampingLoad(*this); }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        const double u = state_w ? (*state_w)(0) : std::dynamic_pointer_cast<ChBody>(loadable)->GetPosDt().x();
        load_Q.setZero();
        load_Q(0) = -m_k_rad * (u * u * u * u - m_T_env4);
    }

    virtual bool IsStiff() override { return true; }

  private:
    double m_k_rad;
    double m_T_env4;
};

double SolveBackwardEulerRadiationStep(double u_prev, double h, double k_rad, double T_env) {
    const double te4 = std::pow(T_env, 4);
    double u = u_prev;
    for (int it = 0; it < 100; ++it) {
        const double r = u - u_prev + h * k_rad * (u * u * u * u - te4);
        const double dr = 1.0 + 4.0 * h * k_rad * u * u * u;
        u -= r / dr;
        if (std::abs(r) < 1e-15)
            break;
    }
    return u;
}

double SolveBackwardEulerCubicStep(double x_prev, double v_prev, double h, double m, double k1, double k3) {
    double v = v_prev;
    for (int it = 0; it < 100; ++it) {
        const double x = x_prev + h * v;
        const double f = -k1 * x - k3 * x * x * x;
        const double df_dv = -h * (k1 + 3.0 * k3 * x * x);
        const double r = m * (v - v_prev) - h * f;
        const double dr = m - h * df_dv;
        v -= r / dr;
        if (std::abs(r) < 1e-15 * m * std::max(1.0, std::abs(v)))
            break;
    }
    return v;
}

unsigned int RunRadiation(ChTimestepperImplicit::JacobianUpdate method, double& u_final, double& u_ref) {
    const double k_rad = 1.0;
    const double T_0 = 1.0;
    const double T_env = 0.8;
    const double h = 0.08;
    const int num_steps = 10;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto stepper = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    stepper->SetJacobianUpdateMethod(method);
    stepper->SetMaxIters(10);
    stepper->SetRelTolerance(1e-10);
    stepper->SetAbsTolerances(1e-10);
    sys.SetTimestepper(stepper);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(1.0);
    body->SetPosDt(ChVector3d(T_0, 0, 0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<RadiationDampingLoad>(body, k_rad, T_env));

    u_ref = T_0;
    for (int n = 0; n < num_steps; ++n) {
        sys.DoStepDynamics(h);
        u_ref = SolveBackwardEulerRadiationStep(u_ref, h, k_rad, T_env);
        EXPECT_EQ(stepper->GetNumTerminated(), 0u);
    }
    u_final = body->GetPosDt().x();

    return stepper->GetNumSetupCalls();
}

}  // namespace

TEST(ChTimestepperEulerImplicit, honors_jacobian_update_methods) {
    double u_every_iter = 0.0, u_every_step = 0.0, u_auto = 0.0, u_never = 0.0, u_ref = 0.0;

    const unsigned int setups_every_iter =
        RunRadiation(ChTimestepperImplicit::JacobianUpdate::EVERY_ITERATION, u_every_iter, u_ref);
    const unsigned int setups_every_step =
        RunRadiation(ChTimestepperImplicit::JacobianUpdate::EVERY_STEP, u_every_step, u_ref);
    const unsigned int setups_auto = RunRadiation(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC, u_auto, u_ref);
    const unsigned int setups_never = RunRadiation(ChTimestepperImplicit::JacobianUpdate::NEVER, u_never, u_ref);

    EXPECT_NEAR(u_every_iter, u_ref, 1e-8);
    EXPECT_NEAR(u_every_step, u_ref, 1e-8);
    EXPECT_NEAR(u_auto, u_ref, 1e-8);
    EXPECT_NEAR(u_never, u_ref, 1e-8);

    // EVERY_STEP refreshes once per step (vs once per iteration + prediction in EVERY_ITERATION).
    EXPECT_EQ(setups_every_step, 10u);
    EXPECT_GT(setups_every_iter, setups_every_step);
    // AUTOMATIC reuses the Jacobian across mild nonlinear steps (< 10 setups), NEVER sets up exactly once.
    EXPECT_LT(setups_auto, setups_every_step);
    EXPECT_GE(setups_auto, 1u);
    EXPECT_EQ(setups_never, 1u);
}

TEST(ChTimestepperEulerImplicit, wrms_convergence_large_force_scale) {
    // Impulse scale ~ 3e6 makes floating-point roundoff (~6e-10) exceed tight abstolS = 1e-12;
    // WRMS update convergence must terminate Newton cleanly instead of stalling at max_iters.
    const double m = 1e5;
    const double k1 = 1e11;
    const double k3 = 5e13;
    const double v0 = 100.0;
    const double h = 1e-3;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto stepper = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    stepper->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::EVERY_STEP);
    stepper->SetMaxIters(10);
    stepper->SetRelTolerance(1e-6);
    stepper->SetAbsTolerances(1e-12);
    sys.SetTimestepper(stepper);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetPos(ChVector3d(0.0, 0.0, 0.0));
    body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<CubicSpringLoad>(body, k1, k3));

    double x_ref = 0.0;
    double v_ref = v0;
    for (int step = 0; step < 5; ++step) {
        sys.DoStepDynamics(h);
        v_ref = SolveBackwardEulerCubicStep(x_ref, v_ref, h, m, k1, k3);
        x_ref += h * v_ref;

        EXPECT_EQ(stepper->GetNumTerminated(), 0u) << "step " << step;
        EXPECT_LT(stepper->GetNumStepIterations(), 10u) << "step " << step;
        EXPECT_NEAR(body->GetPosDt().x(), v_ref, 1e-5 * std::max(1.0, std::abs(v_ref))) << "step " << step;
        EXPECT_NEAR(body->GetPos().x(), x_ref, 1e-5 * std::max(1.0, std::abs(x_ref))) << "step " << step;
    }
}

TEST(ChTimestepperEulerImplicit, automatic_recovers_on_stale_prediction_overshoot) {
    // Under JacobianUpdate::AUTOMATIC, stepping from h0 = 1e-4 to h1 = 0.1 leaves PredictVelocity() with a
    // stale Jacobian (~1.0 vs 301) that overshoots Vnew to -100 (R_chk ~ 1e8 >> R_prev ~ 101). EulerImplicit must
    // discard the stale prediction, refresh the Jacobian, and recompute PredictVelocity() from (X, V, T) to
    // converge on the unique backward-Euler root.
    const double m = 1.0;
    const double k1 = 100.0;
    const double k3 = 1.0e6;
    const double v0 = 1.0;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto stepper = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    stepper->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    stepper->SetMaxIters(10);
    stepper->SetRelTolerance(1e-10);
    stepper->SetAbsTolerances(1e-10);
    sys.SetTimestepper(stepper);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetPos(ChVector3d(0.0, 0.0, 0.0));
    body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<CubicSpringLoad>(body, k1, k3));

    const double h0 = 1e-4;
    sys.DoStepDynamics(h0);
    double v_ref = SolveBackwardEulerCubicStep(0.0, v0, h0, m, k1, k3);
    double x_ref = h0 * v_ref;
    EXPECT_EQ(stepper->GetNumTerminated(), 0u);
    EXPECT_NEAR(body->GetPosDt().x(), v_ref, 1e-9);
    EXPECT_NEAR(body->GetPos().x(), x_ref, 1e-11);

    const double h1 = 0.1;
    sys.DoStepDynamics(h1);
    v_ref = SolveBackwardEulerCubicStep(x_ref, v_ref, h1, m, k1, k3);
    x_ref += h1 * v_ref;
    EXPECT_EQ(stepper->GetNumTerminated(), 0u);
    EXPECT_NEAR(body->GetPosDt().x(), v_ref, 1e-8);
    EXPECT_NEAR(body->GetPos().x(), x_ref, 1e-8);
}
