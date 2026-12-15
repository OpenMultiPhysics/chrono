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
// Unit tests for ChTimestepperHHT and ChTimestepperImplicit::OnAdvance():
// - Recovery of JacobianUpdate::AUTOMATIC when a stale cross-step Jacobian
//   causes modified Newton to diverge on a fast-rotating nonlinear system
// - Refresh of stale-Jacobian PredictVelocity() overshoot from step-start state
// - Propagation and recovery of linear solver Setup failures
// - Clean interaction of full-Newton retry with adaptive step-size control
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <tuple>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

// 1D cubic spring along x: F_x = -k1 * x - k3 * x^3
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

// 2D radial nonlinear spring in the XY plane: F = -(k1 * (r - L) + k3 * (r - L)^3) * (r_vec / r)
class RadialNonlinearSpringLoad : public ChLoadCustom {
  public:
    RadialNonlinearSpringLoad(std::shared_ptr<ChBody> body, double rest_len, double k1, double k3) : ChLoadCustom(body), m_rest_len(rest_len), m_k1(k1), m_k3(k3) {}
    virtual RadialNonlinearSpringLoad* Clone() const override { return new RadialNonlinearSpringLoad(*this); }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        double x = 0.0;
        double y = 0.0;
        if (state_x) {
            x = (*state_x)(0);
            y = (*state_x)(1);
        } else {
            const ChVector3d pos = std::dynamic_pointer_cast<ChBody>(loadable)->GetPos();
            x = pos.x();
            y = pos.y();
        }
        load_Q.setZero();
        const double r = std::hypot(x, y);
        if (r > 0.0) {
            const double s = r - m_rest_len;
            const double mag = m_k1 * s + m_k3 * s * s * s;
            load_Q(0) = -mag * (x / r);
            load_Q(1) = -mag * (y / r);
        }
    }

    virtual bool IsStiff() override { return true; }

  private:
    double m_rest_len;
    double m_k1;
    double m_k3;
};

// Direct solver whose Setup() can fail on demand while preserving symbolic analysis tracking.
class FailingThenRecoveringSolver : public ChDirectSolverLS {
  public:
    virtual Type GetType() const override { return Type::CUSTOM; }

    bool fail_setup = false;
    unsigned int num_analyze = 0;

  private:
    virtual bool FactorizeMatrix(bool analyze) override {
        if (fail_setup)
            return false;
        if (analyze) {
            m_engine.analyzePattern(m_mat);
            num_analyze++;
        }
        m_engine.factorize(m_mat);
        return m_engine.info() == Eigen::Success;
    }

    virtual bool SolveSystem() override {
        m_sol = m_engine.solve(m_rhs);
        return m_engine.info() == Eigen::Success;
    }

    virtual void PrintErrorMessage() override {}

    Eigen::SparseLU<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_engine;
};

// Solve one discrete HHT step of the 1D cubic spring:
//   m/(1+alpha)*a_new = f(x_new) - alpha/(1+alpha)*f(x_old)
void SolveHHTCubicStep(double& x, double& v, double& a, double h, double alpha, double m, double k1, double k3) {
    const double gamma = (1.0 - 2.0 * alpha) / 2.0;
    const double beta = std::pow(1.0 - alpha, 2) / 4.0;
    const double f_old = -k1 * x - k3 * x * x * x;
    const double Rold = -(alpha / (1.0 + alpha)) * f_old;

    double a_new = a;
    for (int it = 0; it < 100; ++it) {
        const double x_new = x + v * h + a * (h * h * (0.5 - beta)) + a_new * (h * h * beta);
        const double f_new = -k1 * x_new - k3 * x_new * x_new * x_new;
        const double df_dx = -(k1 + 3.0 * k3 * x_new * x_new);
        const double r = Rold + f_new - (m / (1.0 + alpha)) * a_new;
        const double dr = -(m / (1.0 + alpha)) + h * h * beta * df_dx;
        a_new -= r / dr;
        if (std::abs(r) < 1e-14 * std::max(1.0, std::abs(f_new)))
            break;
    }

    x = x + v * h + a * (h * h * (0.5 - beta)) + a_new * (h * h * beta);
    v = v + a * (h * (1.0 - gamma)) + a_new * (h * gamma);
    a = a_new;
}

struct OrbitResult {
    ChVector3d pos;
    ChVector3d vel;
    double max_energy_gain = 0.0;
    double max_ang_mom_err = 0.0;
    unsigned int terminated = 0;
};

OrbitResult RunRotatingRadialSpring(ChTimestepperImplicit::JacobianUpdate update_method) {
    const double m = 1.0;
    const double L = 1.0;
    const double k1 = 1e4;
    const double k3 = 1e12;
    const double omega = 24.0;
    const double dt = 5e-3;
    const int num_steps = 30;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetJacobianUpdateMethod(update_method);
    hht->SetMaxIters(15);
    hht->SetRelTolerance(1e-4);
    hht->SetAbsTolerances(1e-10);
    hht->SetStepControl(false);
    hht->AcceptTerminatedStep(true);
    sys.SetTimestepper(hht);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
    body->SetPos(ChVector3d(L, 0.0, 0.0));
    body->SetPosDt(ChVector3d(0.0, omega * L, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<RadialNonlinearSpringLoad>(body, L, k1, k3));

    auto total_energy = [&]() {
        const ChVector3d pos = body->GetPos();
        const ChVector3d vel = body->GetPosDt();
        const double r = std::hypot(pos.x(), pos.y());
        const double s = r - L;
        return 0.5 * m * vel.Length2() + 0.5 * k1 * s * s + 0.25 * k3 * s * s * s * s;
    };
    auto angular_momentum_z = [&]() {
        const ChVector3d pos = body->GetPos();
        const ChVector3d vel = body->GetPosDt();
        return m * (pos.x() * vel.y() - pos.y() * vel.x());
    };

    const double E0 = total_energy();
    const double Lz0 = angular_momentum_z();

    OrbitResult res;
    for (int step = 0; step < num_steps; ++step) {
        sys.DoStepDynamics(dt);

        const ChVector3d pos = body->GetPos();
        const ChVector3d vel = body->GetPosDt();
        EXPECT_TRUE(std::isfinite(pos.Length())) << "step " << step;
        EXPECT_TRUE(std::isfinite(vel.Length())) << "step " << step;

        res.max_energy_gain = std::max(res.max_energy_gain, total_energy() - E0);
        res.max_ang_mom_err = std::max(res.max_ang_mom_err, std::abs(angular_momentum_z() - Lz0));
    }

    res.pos = body->GetPos();
    res.vel = body->GetPosDt();
    res.terminated = hht->GetNumTerminated();
    return res;
}

}  // namespace

TEST(ChTimestepperHHT, automatic_recovers_on_rotating_nonlinear_spring) {
    // Rotating stiff radial spring under JacobianUpdate::AUTOMATIC: a stale cross-step Jacobian from an earlier
    // orientation causes modified Newton to overshoot/diverge; HHT must abort rapid divergence, retry cleanly from
    // (X, V, T) with full Newton, and match the EVERY_ITERATION trajectory with zero terminated steps.
    const OrbitResult ref = RunRotatingRadialSpring(ChTimestepperImplicit::JacobianUpdate::EVERY_ITERATION);
    const OrbitResult auto_res = RunRotatingRadialSpring(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);

    EXPECT_EQ(ref.terminated, 0u);
    EXPECT_EQ(auto_res.terminated, 0u);

    // HHT (alpha = -0.2) is dissipative; AUTOMATIC must stay close to the EVERY_ITERATION reference
    EXPECT_LT(auto_res.max_ang_mom_err, ref.max_ang_mom_err + 5e-3);
    EXPECT_LT(auto_res.max_energy_gain, 1e-2);

    const double r_final = std::hypot(auto_res.pos.x(), auto_res.pos.y());
    EXPECT_NEAR(r_final, 1.0, 5e-3);
    EXPECT_NEAR((auto_res.pos - ref.pos).Length(), 0.0, 1e-3);
    EXPECT_NEAR((auto_res.vel - ref.vel).Length(), 0.0, 5e-2);
}

TEST(ChTimestepperHHT, automatic_recovers_on_stale_prediction_overshoot) {
    // Under JacobianUpdate::AUTOMATIC, jumping from h0 = 1e-4 to h1 = 0.1 makes PredictVelocity() use a stale
    // Jacobian that overshoots Vnew and Xnew by several orders of magnitude. HHT must discard the stale prediction,
    // refresh the Jacobian, and recompute PredictVelocity() from (X, V, T) to match the discrete HHT root.
    const double m = 1.0;
    const double k1 = 100.0;
    const double k3 = 1.0e6;
    const double v0 = 1.0;
    const double alpha = -0.2;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(alpha);
    hht->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    hht->SetMaxIters(10);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-10);
    hht->SetStepControl(false);
    sys.SetTimestepper(hht);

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
    double a_ref = 0.0;

    const double h0 = 1e-4;
    sys.DoStepDynamics(h0);
    SolveHHTCubicStep(x_ref, v_ref, a_ref, h0, alpha, m, k1, k3);
    EXPECT_EQ(hht->GetNumTerminated(), 0u);
    EXPECT_NEAR(body->GetPos().x(), x_ref, 1e-11);
    EXPECT_NEAR(body->GetPosDt().x(), v_ref, 1e-9);

    const double h1 = 0.1;
    sys.DoStepDynamics(h1);
    SolveHHTCubicStep(x_ref, v_ref, a_ref, h1, alpha, m, k1, k3);
    EXPECT_EQ(hht->GetNumTerminated(), 0u);
    EXPECT_NEAR(body->GetPos().x(), x_ref, 1e-8);
    EXPECT_NEAR(body->GetPosDt().x(), v_ref, 1e-7);
}

TEST(ChTimestepperHHT, step_control_resets_full_newton_across_substeps) {
    // Verify adaptive step-size control works cleanly alongside full-Newton fallback without infinite loops or
    // stuck retry flags when substeps are required.
    const double m = 1.0;
    const double k1 = 100.0;
    const double k3 = 1.0e6;
    const double v0 = 1.0;
    const double alpha = -0.2;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(alpha);
    hht->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    hht->SetMaxIters(3);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-10);
    hht->SetStepControl(true);
    sys.SetTimestepper(hht);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetPos(ChVector3d(0.0, 0.0, 0.0));
    body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<CubicSpringLoad>(body, k1, k3));

    sys.DoStepDynamics(1e-4);
    sys.DoStepDynamics(0.1);

    EXPECT_EQ(hht->GetNumTerminated(), 0u);
    EXPECT_NEAR(sys.GetChTime(), 0.1001, 1e-12);
    EXPECT_TRUE(std::isfinite(body->GetPos().x()));
    EXPECT_TRUE(std::isfinite(body->GetPosDt().x()));
}

TEST(ChTimestepperHHT, solver_setup_failure_propagation) {
    auto make_system = [](ChTimestepperImplicit::JacobianUpdate method) {
        auto sys = std::make_unique<ChSystemSMC>();
        sys->SetGravitationalAcceleration(ChVector3d(0, -9.81, 0));
        auto solver = chrono_types::make_shared<FailingThenRecoveringSolver>();
        sys->SetSolver(solver);

        auto hht = chrono_types::make_shared<ChTimestepperHHT>(sys.get());
        hht->SetJacobianUpdateMethod(method);
        hht->SetStepControl(false);
        sys->SetTimestepper(hht);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
        sys->AddBody(body);

        return std::make_tuple(std::move(sys), solver, hht, body);
    };

    for (auto method : {ChTimestepperImplicit::JacobianUpdate::EVERY_STEP, ChTimestepperImplicit::JacobianUpdate::AUTOMATIC, ChTimestepperImplicit::JacobianUpdate::NEVER}) {
        {
            auto [sys, solver, hht, body] = make_system(method);

            // With AcceptTerminatedStep(true), failed setup does not count as a solve and preserves analyze for recovery
            solver->fail_setup = true;
            hht->AcceptTerminatedStep(true);
            sys->DoStepDynamics(1e-3);
            EXPECT_EQ(hht->GetNumStepSolveCalls(), 0u);
            EXPECT_EQ(hht->GetNumTerminated(), 1u);
            EXPECT_EQ(solver->num_analyze, 0u);
            EXPECT_TRUE(std::isfinite(body->GetPos().Length()));
            EXPECT_TRUE(std::isfinite(body->GetPosDt().Length()));

            // Next step recovers cleanly with deferred symbolic analysis
            solver->fail_setup = false;
            sys->DoStepDynamics(1e-3);
            EXPECT_EQ(solver->num_analyze, 1u);
            EXPECT_GT(hht->GetNumStepSolveCalls(), 0u);
            EXPECT_EQ(hht->GetNumTerminated(), 1u);
            EXPECT_LT(body->GetPosDt().y(), 0.0);
        }

        // With AcceptTerminatedStep(false) on a fresh system (initial Setup pending), failed setup throws runtime_error
        {
            auto [sys, solver, hht, body] = make_system(method);
            solver->fail_setup = true;
            hht->AcceptTerminatedStep(false);
            EXPECT_THROW(sys->DoStepDynamics(1e-3), std::runtime_error);
        }
    }
}
