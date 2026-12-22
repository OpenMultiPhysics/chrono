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
// Unit tests for ChTimestepperImplicit::OnAdvance adaptive step-size control:
// - clamping substep sizes to tfinal - T without overshooting tfinal or
//   creating tiny remainder slivers;
// - refreshing the cached Jacobian whenever the step size changes (increase,
//   clamp/split, or varying external dt).
//
// =============================================================================

#include <cmath>
#include <memory>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

// Nonlinear cubic spring f = -(k1 * x + k3 * x^3) on body x-translation.
class CubicSpringLoad : public ChLoadCustom {
  public:
    CubicSpringLoad(std::shared_ptr<ChBody> body, double k1, double k3) : ChLoadCustom(body), m_k1(k1), m_k3(k3) {}
    virtual CubicSpringLoad* Clone() const override { return new CubicSpringLoad(*this); }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        double x = state_x ? (*state_x)(0) : std::dynamic_pointer_cast<ChBody>(loadable)->GetPos().x();
        load_Q.setZero();
        load_Q(0) = -(m_k1 * x + m_k3 * x * x * x);
    }

    virtual bool IsStiff() override { return true; }

  private:
    double m_k1;
    double m_k3;
};

// Linear damped spring load f = -k * x - c * v on body x-translation.
class LinearSpringDamperLoad : public ChLoadCustom {
  public:
    LinearSpringDamperLoad(std::shared_ptr<ChBody> body, double k, double c) : ChLoadCustom(body), m_k(k), m_c(c) {}
    virtual LinearSpringDamperLoad* Clone() const override { return new LinearSpringDamperLoad(*this); }

    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        auto b = std::dynamic_pointer_cast<ChBody>(loadable);
        const double x = state_x ? (*state_x)(0) : b->GetPos().x();
        const double v = state_w ? (*state_w)(0) : b->GetPosDt().x();
        load_Q.setZero();
        load_Q(0) = -(m_k * x + m_c * v);
    }

    virtual bool IsStiff() override { return true; }

  private:
    double m_k;
    double m_c;
};

}  // namespace

TEST(ChTimestepperImplicitStepControl, clamps_to_tfinal_without_overshoot_or_slivers) {
    const double m = 1.0;
    const double k1 = 100.0;
    const double k3 = 1.0e6;
    const double v0 = 1.0;
    const double alpha = -0.2;

    // Adaptive run with non-power-of-two decrease factor (0.3) so cut substeps do not evenly divide dt.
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
    hht->SetStepDecreaseFactor(0.3);
    sys.SetTimestepper(hht);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<CubicSpringLoad>(body, k1, k3));

    const double dt = 0.02;
    for (int step = 1; step <= 10; ++step) {
        sys.DoStepDynamics(dt);
        EXPECT_NEAR(sys.GetChTime(), step * dt, 1e-14) << "step=" << step;
        EXPECT_EQ(hht->GetNumTerminated(), 0u);
    }

    // Verify energy remains finite and bounded (HHT numerical damping dissipates energy slightly).
    const double x_end = body->GetPos().x();
    const double v_end = body->GetPosDt().x();
    const double E_0 = 0.5 * m * v0 * v0;
    const double E_end = 0.5 * m * v_end * v_end + 0.5 * k1 * x_end * x_end + 0.25 * k3 * x_end * x_end * x_end * x_end;
    EXPECT_GT(E_end, 0.0);
    EXPECT_LE(E_end, E_0 + 1e-4);

    // Compare adaptive step_control against a fine fixed-step reference on a smaller dt where temporal error is small.
    ChSystemNSC fine_sys;
    fine_sys.SetGravitationalAcceleration(VNULL);
    fine_sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto fine_hht = chrono_types::make_shared<ChTimestepperHHT>(&fine_sys);
    fine_hht->SetAlpha(alpha);
    fine_hht->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    fine_hht->SetMaxIters(3);
    fine_hht->SetRelTolerance(1e-10);
    fine_hht->SetAbsTolerances(1e-10);
    fine_hht->SetStepControl(true);
    fine_hht->SetStepDecreaseFactor(0.3);
    fine_sys.SetTimestepper(fine_hht);

    auto fine_body = chrono_types::make_shared<ChBody>();
    fine_body->SetMass(m);
    fine_body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    fine_sys.AddBody(fine_body);

    auto fine_loads = chrono_types::make_shared<ChLoadContainer>();
    fine_sys.Add(fine_loads);
    fine_loads->Add(chrono_types::make_shared<CubicSpringLoad>(fine_body, k1, k3));

    const double dt_fine = 0.004;
    for (int step = 1; step <= 50; ++step) {
        fine_sys.DoStepDynamics(dt_fine);
        EXPECT_NEAR(fine_sys.GetChTime(), step * dt_fine, 1e-14) << "fine step=" << step;
        EXPECT_EQ(fine_hht->GetNumTerminated(), 0u);
    }

    ChSystemNSC ref_sys;
    ref_sys.SetGravitationalAcceleration(VNULL);
    ref_sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto ref_hht = chrono_types::make_shared<ChTimestepperHHT>(&ref_sys);
    ref_hht->SetAlpha(alpha);
    ref_hht->SetMaxIters(10);
    ref_hht->SetRelTolerance(1e-12);
    ref_hht->SetAbsTolerances(1e-12);
    ref_hht->SetStepControl(false);
    ref_sys.SetTimestepper(ref_hht);

    auto ref_body = chrono_types::make_shared<ChBody>();
    ref_body->SetMass(m);
    ref_body->SetPosDt(ChVector3d(v0, 0.0, 0.0));
    ref_sys.AddBody(ref_body);

    auto ref_loads = chrono_types::make_shared<ChLoadContainer>();
    ref_sys.Add(ref_loads);
    ref_loads->Add(chrono_types::make_shared<CubicSpringLoad>(ref_body, k1, k3));

    const double dt_ref = 1e-4;
    for (int i = 0; i < 2000; ++i)
        ref_sys.DoStepDynamics(dt_ref);

    EXPECT_NEAR(fine_body->GetPos().x(), ref_body->GetPos().x(), 2e-3);
    EXPECT_NEAR(fine_body->GetPosDt().x(), ref_body->GetPosDt().x(), 5e-2);

    // Taking a step slightly larger than the adapted step h (< 1.5*h) must split evenly rather than leave a tiny sliver.
    ChSystemSMC sliver_sys;
    sliver_sys.SetGravitationalAcceleration(VNULL);
    sliver_sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto sliver_hht = chrono_types::make_shared<ChTimestepperHHT>(&sliver_sys);
    sliver_hht->SetAlpha(alpha);
    sliver_hht->SetStepControl(true);
    sliver_hht->SetRelTolerance(1e-10);
    sliver_hht->SetAbsTolerances(1e-12);
    sliver_sys.SetTimestepper(sliver_hht);

    auto sb = chrono_types::make_shared<ChBody>();
    sb->SetMass(1.0);
    sb->SetPos(ChVector3d(0.1, 0.0, 0.0));
    sliver_sys.AddBody(sb);
    auto sloads = chrono_types::make_shared<ChLoadContainer>();
    sliver_sys.Add(sloads);
    sloads->Add(chrono_types::make_shared<LinearSpringDamperLoad>(sb, 1e4, 10.0));
    ASSERT_EQ(sliver_sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    sliver_sys.DoStepDynamics(0.009999);
    sliver_sys.DoStepDynamics(0.01);
    EXPECT_NEAR(sliver_sys.GetChTime(), 0.019999, 1e-15);
    EXPECT_EQ(sliver_hht->GetNumTerminated(), 0u);
    EXPECT_EQ(sliver_hht->GetNumStepIterations(), 4u);
}

TEST(ChTimestepperImplicitStepControl, refreshes_jacobian_when_step_size_changes) {
    const double m = 1.0;
    const double k = 2500.0;
    const double c = 10.0;
    const double x0 = 0.1;

    // Underdamped analytic solution x'' + (c/m)*x' + (k/m)*x = 0 from rest at x0.
    const double zeta = c / (2.0 * std::sqrt(k * m));
    const double wn = std::sqrt(k / m);
    const double wd = wn * std::sqrt(1.0 - zeta * zeta);
    auto exact_x = [&](double t) { return x0 * std::exp(-zeta * wn * t) * (std::cos(wd * t) + (zeta / std::sqrt(1.0 - zeta * zeta)) * std::sin(wd * t)); };

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    hht->SetStepControl(true);
    hht->SetRequiredSuccessfulSteps(5);
    hht->SetStepIncreaseFactor(2.0);
    hht->SetMaxIters(6);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-12);
    sys.SetTimestepper(hht);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetPos(ChVector3d(x0, 0.0, 0.0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<LinearSpringDamperLoad>(body, k, c));
    ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    // Step 1 (h = 1e-3): initial setup, 1 successful step (1 predict + 2 Newton iters because ChLoadCustom uses FD Jacobians).
    sys.DoStepDynamics(1e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(hht->GetNumStepIterations(), 2u);
    EXPECT_EQ(hht->GetNumStepSolveCalls(), 3u);

    // Steps 2 and 3 (dt = 2e-3, h stays 1e-3): 4 substeps at constant h=1e-3 -> no Jacobian setup, 5 total successful steps.
    sys.DoStepDynamics(2e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 0u);
    sys.DoStepDynamics(2e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 0u);

    // Step 4 (dt = 2e-3): streak triggers step increase h: 1e-3 -> 2e-3; Jacobian must refresh before PredictVelocity.
    sys.DoStepDynamics(2e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(hht->GetNumStepIterations(), 1u);
    EXPECT_EQ(hht->GetNumStepSolveCalls(), 2u);

    // Step 5 (dt = 3.2e-3): substep 1 uses h = 2e-3 (0 setups), substep 2 clamps h = 1.2e-3 (1 setup).
    sys.DoStepDynamics(3.2e-3);
    EXPECT_NEAR(sys.GetChTime(), 1.02e-2, 1e-15);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(hht->GetNumStepIterations(), 2u);
    EXPECT_EQ(hht->GetNumStepSolveCalls(), 4u);

    // Step 6 (dt = 2e-3): restored h = 2e-3 differs from clamped 1.2e-3 -> Jacobian refreshes before PredictVelocity.
    sys.DoStepDynamics(2e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(hht->GetNumStepIterations(), 1u);
    EXPECT_EQ(hht->GetNumStepSolveCalls(), 2u);

    // Step 7 (dt = 2e-3): h unchanged -> no setup needed.
    sys.DoStepDynamics(2e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 0u);

    EXPECT_NEAR(body->GetPos().x(), exact_x(sys.GetChTime()), 2e-4);

    // Fixed-step mode: changing external dt under AUTOMATIC refreshes Jacobian, while NEVER preserves single setup.
    hht->SetStepControl(false);
    sys.DoStepDynamics(5e-3);
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(hht->GetNumStepIterations(), 2u);
    EXPECT_EQ(hht->GetNumStepSolveCalls(), 3u);

    hht->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::NEVER);
    sys.DoStepDynamics(5e-3);  // first step after switching to NEVER performs Setup
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 1u);
    sys.DoStepDynamics(2e-3);  // subsequent dt change with NEVER does not re-evaluate Jacobian
    EXPECT_EQ(hht->GetNumStepSetupCalls(), 0u);
}

TEST(ChTimestepperImplicitStepControl, rebuilds_jacobian_when_constraint_count_changes) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0.0, 0.0, -9.81));
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto euler = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    euler->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    euler->SetMaxIters(10);
    euler->SetAbsTolerances(1e-10);
    sys.SetTimestepper(euler);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(1.0);
    body->SetPos(ChVector3d(0.0, 0.0, 0.0));
    sys.AddBody(body);

    // Prismatic guide starts active (5 constraints); lock link starts disabled and activates mid-run (+1 constraint).
    auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
    guide->Initialize(body, ground, ChFrame<>(VNULL, QUNIT));
    sys.AddLink(guide);

    auto lock = chrono_types::make_shared<ChLinkLockLock>();
    lock->Initialize(body, ground, ChFrame<>(VNULL, QUNIT));
    lock->SetDisabled(true);
    sys.AddLink(lock);

    const double dt = 1e-3;
    for (int step = 0; step < 5; ++step) {
        sys.DoStepDynamics(dt);
        EXPECT_EQ(euler->GetNumTerminated(), 0u);
    }
    EXPECT_EQ(euler->GetNumStepSetupCalls(), 0u);

    // Swap links at constant dt so the active constraint count increases from 5 to 6 without StateModified().
    guide->SetDisabled(true);
    lock->SetDisabled(false);

    sys.DoStepDynamics(dt);
    EXPECT_GE(euler->GetNumStepSetupCalls(), 1u);
    EXPECT_EQ(euler->GetNumTerminated(), 0u);
    EXPECT_LE(euler->GetNumStepIterations(), 3u);
    EXPECT_NEAR(body->GetPos().Length(), 0.0, 1e-9);

    // One step later the locked body is at rest at the lock origin with no further Setup required.
    sys.DoStepDynamics(dt);
    EXPECT_EQ(euler->GetNumStepSetupCalls(), 0u);
    EXPECT_EQ(euler->GetNumTerminated(), 0u);
    EXPECT_NEAR(body->GetPosDt().Length(), 0.0, 1e-6);
}
