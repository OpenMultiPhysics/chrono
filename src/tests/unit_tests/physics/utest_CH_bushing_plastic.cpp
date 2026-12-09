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
// Tests for the elastic-perfectly-plastic bushing ChLoadBodyBodyBushingPlastic, with integrators that evaluate the
// force once per step (linearized Euler) and Newton-iterated integrators with a finite-difference Jacobian (Euler
// implicit, HHT). The plastic deformation must be updated only once per accepted step, so that the result does not
// depend on how many times the force is evaluated within a step.
//
// Bushing of stiffness k and yield force Y (yield displacement u_y = Y/k) between a body and the fixed ground.
//
// 1. Cyclic motion u(t) = a*sin(2*pi*t) imposed by a linear motor, a = 3*u_y. The force follows the play operator
//      F = k*(u - p),  with p updated only where |k*(u - p_old)| > Y to  p = u - Y*sign(u - p_old)
//    (closed hysteresis loop with F = +/-Y on the plastic branches). At the peaks the plastic deformation, i.e. the
//    residual offset after unloading to zero force, is p = +/-(a - u_y).
//
// 2. Free body of mass m starting at u = 0 with speed v0 > w*u_y (w = sqrt(k/m)). The bushing yields at u = u_y with
//    speed v1, v1^2 = v0^2 - w^2*u_y^2, then the force is capped at Y until the body stops after a further plastic
//    travel d = m*v1^2/(2*Y). Afterwards the body oscillates elastically about the residual offset p = d with
//    amplitude u_y, so p = m*(v0^2 - w^2*u_y^2)/(2*Y) and the largest displacement is p + u_y.
//    Also with HHT with step-size control and at most two Newton iterations (rejected and repeated steps), and
//    with steps that do not advance the time (the plastic deformation is committed once per step, whatever the time).
//
// 3. Static analysis: the body is connected to the plastic bushing and, through an elastic bushing of stiffness k2,
//    to a driver whose position u_d is changed between nonlinear static analyses (loading, unloading, reversed
//    loading, unloading). Equilibrium k*(u - p) = k2*(u_d - u), elastic while |k*(u - p)| <= Y:
//      u = (k*p + k2*u_d)/(k + k2),   on the plastic branch u = u_d -/+ Y/k2 and p = u -/+ Y/k.
//    With k = k2, Y = k*u_y, u_d = 3.5*u_y: p = 1.5*u_y; back to u_d = 0: u = 0.75*u_y, F = -0.75*Y (elastic
//    unloading with the residual offset); u_d = -3.5*u_y: p = -1.5*u_y; back to u_d = 0: u = -0.75*u_y.
//    The same cycle as successive nonlinear static analyses, and in one incremental static analysis (8 increments).
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <memory>

#include "chrono/functions/ChFunctionSine.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChLoadsBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChStaticAnalysis.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

static void SetIntegrator(ChSystem& sys, ChTimestepper::Type type) {
    switch (type) {
        case ChTimestepper::Type::EULER_IMPLICIT:
            sys.SetTimestepper(chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys));
            break;
        case ChTimestepper::Type::HHT: {
            auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
            hht->SetStepControl(false);
            sys.SetTimestepper(hht);
            break;
        }
        default:
            sys.SetTimestepper(chrono_types::make_shared<ChTimestepperEulerImplicitLinearized>(&sys));
            break;
    }
    if (auto implicit = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
        implicit->SetMaxIters(20);
        implicit->SetAbsTolerances(1e-10);
    }
}

class BushingPlasticTest : public ::testing::TestWithParam<ChTimestepper::Type> {};

// Cyclic imposed motion: hysteresis loop of the elastic-perfectly-plastic bushing
TEST_P(BushingPlasticTest, hysteresis_loop) {
    double k = 1e5;
    double Y = 100;
    double uy = Y / k;
    double a = 3 * uy;
    double h = 1e-3;  // the peaks of u(t) at t = 0.25 + 0.5*n are reached exactly

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    SetIntegrator(sys, GetParam());

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(1);
    sys.AddBody(body);

    // motion along the z axis
    auto motor = chrono_types::make_shared<ChLinkMotorLinearPosition>();
    motor->Initialize(body, ground, ChFrame<>());
    motor->SetMotionFunction(chrono_types::make_shared<ChFunctionSine>(a, 1.0));
    sys.AddLink(motor);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    auto bushing = chrono_types::make_shared<ChLoadBodyBodyBushingPlastic>(body, ground, ChFrame<>(), ChVector3d(k), ChVector3d(0), ChVector3d(Y));
    loads->Add(bushing);

    double p = 0;  // plastic deformation of the play operator
    double max_err = 0;
    double max_force = 0;
    double min_force = 0;
    while (sys.GetChTime() < 2 - h / 2) {
        sys.DoStepDynamics(h);

        // play operator on the displacement of the body (as reached by the integrator)
        double u = body->GetPos().z();
        double F = k * (u - p);
        if (F > Y) {
            F = Y;
            p = u - uy;
        } else if (F < -Y) {
            F = -Y;
            p = u + uy;
        }

        double F_bushing = bushing->GetForce().z();
        max_err = std::max(max_err, std::abs(F_bushing - F));
        max_force = std::max(max_force, F_bushing);
        min_force = std::min(min_force, F_bushing);
        ASSERT_NEAR(bushing->GetPlasticDeformation().z(), p, 1e-12);

        // residual offset at the peaks of the motion (to the accuracy of the imposed motion)
        double t = sys.GetChTime();
        if (std::abs(t - 0.25) < h / 2 || std::abs(t - 1.25) < h / 2)
            ASSERT_NEAR(bushing->GetPlasticDeformation().z(), a - uy, 1e-3 * (a - uy));
        if (std::abs(t - 0.75) < h / 2 || std::abs(t - 1.75) < h / 2)
            ASSERT_NEAR(bushing->GetPlasticDeformation().z(), -(a - uy), 1e-3 * (a - uy));
    }

    EXPECT_LT(max_err, 1e-7 * Y);
    EXPECT_NEAR(max_force, Y, 1e-7 * Y);
    EXPECT_NEAR(min_force, -Y, 1e-7 * Y);
}

// Free body with initial speed: residual plastic offset from the energy balance
static void FreeBodyResidualOffset(ChTimestepper::Type type, bool step_control, bool constant_time) {
    double m = 1;
    double k = 1e4;
    double Y = 100;
    double uy = Y / k;
    double v0 = 2;
    double w = std::sqrt(k / m);
    double h = step_control ? 1e-3 : 2e-5;

    double p_exact = m * (v0 * v0 - w * w * uy * uy) / (2 * Y);  // 0.015
    double umax_exact = p_exact + uy;                            // 0.025

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    SetIntegrator(sys, type);

    // HHT with step-size control, at most two Newton iterations and an absolute tolerance below round-off, so that only
    // the update test can declare convergence: elastic steps converge (the first iteration solves the linear problem,
    // the second update vanishes), the steps across the yield points do not and are repeated with smaller step sizes
    unsigned int num_repeated = 0;
    auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(sys.GetTimestepper());
    if (step_control) {
        hht->SetStepControl(true);
        hht->SetMaxIters(2);
        hht->SetRelTolerance(1e-4);
        hht->SetAbsTolerances(1e-16);
    }

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(m);
    body->SetInertiaXX(ChVector3d(1, 1, 1));
    body->SetPosDt(ChVector3d(v0, 0, 0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    auto bushing = chrono_types::make_shared<ChLoadBodyBodyBushingPlastic>(body, ground, ChFrame<>(), ChVector3d(k), ChVector3d(0), ChVector3d(Y));
    loads->Add(bushing);

    double umax = 0;
    int num_steps = (int)std::lround(0.1 / h);
    for (int n = 0; n < num_steps; n++) {
        if (constant_time)
            sys.SetChTime(0);
        sys.DoStepDynamics(h);
        if (step_control && hht->GetNumStepIterations() > (unsigned)hht->GetMaxIters())
            num_repeated++;
        umax = std::max(umax, body->GetPos().x());
    }
    if (step_control)
        EXPECT_GT(num_repeated, 0u);

    EXPECT_NEAR(bushing->GetPlasticDeformation().x(), p_exact, 0.01 * p_exact);
    EXPECT_NEAR(umax, umax_exact, 0.01 * umax_exact);

    // the remaining motion is an elastic oscillation about the residual offset
    double F = bushing->GetForce().x();
    EXPECT_NEAR(F, k * (body->GetPos().x() - bushing->GetPlasticDeformation().x()), 1e-6 * Y);
    EXPECT_LE(std::abs(F), Y * (1 + 1e-9));
}

TEST_P(BushingPlasticTest, residual_offset) {
    FreeBodyResidualOffset(GetParam(), false, false);
}

TEST_P(BushingPlasticTest, residual_offset_constant_time) {
    FreeBodyResidualOffset(GetParam(), false, true);
}

TEST(ChLoadBodyBodyBushingPlastic, residual_offset_rejected_steps) {
    FreeBodyResidualOffset(ChTimestepper::Type::HHT, true, false);
}

// Series of the plastic bushing (body - ground) and an elastic bushing (body - driver), body sliding along z
struct StaticModel {
    double k = 1e3;
    double k2 = 1e3;
    double Y = 10;
    double uy = Y / k;

    ChSystemNSC sys;
    std::shared_ptr<ChBody> driver;
    std::shared_ptr<ChBody> body;
    std::shared_ptr<ChLoadBodyBodyBushingPlastic> bushing;

    StaticModel() {
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        driver = chrono_types::make_shared<ChBody>();
        driver->SetFixed(true);
        sys.AddBody(driver);

        body = chrono_types::make_shared<ChBody>();
        sys.AddBody(body);
        auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
        guide->Initialize(body, ground, ChFrame<>());
        sys.AddLink(guide);

        auto loads = chrono_types::make_shared<ChLoadContainer>();
        sys.Add(loads);
        bushing = chrono_types::make_shared<ChLoadBodyBodyBushingPlastic>(body, ground, ChFrame<>(), ChVector3d(k), ChVector3d(0), ChVector3d(Y));
        loads->Add(bushing);
        loads->Add(chrono_types::make_shared<ChLoadBodyBodyBushingSpherical>(body, driver, ChFrame<>(), ChVector3d(k2), ChVector3d(0)));
    }
};

// Loading and unloading in successive nonlinear static analyses
TEST(ChLoadBodyBodyBushingPlastic, static_loading_unloading) {
    StaticModel model;
    double uy = model.uy;

    // driver position, expected body position and plastic deformation
    double stages[4][3] = {{3.5 * uy, 2.5 * uy, 1.5 * uy}, {0, 0.75 * uy, 1.5 * uy}, {-3.5 * uy, -2.5 * uy, -1.5 * uy}, {0, -0.75 * uy, -1.5 * uy}};
    for (auto& stage : stages) {
        model.driver->SetPos(ChVector3d(0, 0, stage[0]));
        ChStaticNonLinearAnalysis analysis;
        analysis.SetMaxIterations(50);
        analysis.SetCorrectionTolerance(1e-12, 1e-14);
        model.sys.DoStaticAnalysis(analysis);
        EXPECT_NEAR(model.body->GetPos().z(), stage[1], 1e-10) << "driver at " << stage[0];
        EXPECT_NEAR(model.bushing->GetPlasticDeformation().z(), stage[2], 1e-10) << "driver at " << stage[0];
        EXPECT_NEAR(model.bushing->GetForce().z(), model.k2 * (stage[0] - stage[1]), 1e-6 * model.Y) << "driver at " << stage[0];
    }
}

// The same loading cycle in one incremental static analysis (the plastic deformation is committed after each
// converged load increment)
TEST(ChLoadBodyBodyBushingPlastic, static_incremental_cycle) {
    StaticModel model;
    double uy = model.uy;

    // driver position along the cycle 0 -> 3.5 u_y -> 0 -> -3.5 u_y -> 0, for the load scaling factor c in [0, 1]
    class DriverMotion : public ChStaticNonLinearAnalysisIncremental::LoadIncrementCallback {
      public:
        DriverMotion(std::shared_ptr<ChBody> driver, double amplitude) : m_driver(driver), m_amplitude(amplitude) {}
        virtual void OnLoadScaling(const double c, const int, ChStaticNonLinearAnalysisIncremental*) override {
            double u = c < 0.25 ? 4 * c : (c < 0.75 ? 2 - 4 * c : 4 * c - 4);
            m_driver->SetPos(ChVector3d(0, 0, m_amplitude * u));
        }

      private:
        std::shared_ptr<ChBody> m_driver;
        double m_amplitude;
    };

    ChStaticNonLinearAnalysisIncremental analysis;
    analysis.SetIncrementalSteps(8);
    analysis.SetMaxIterationsNewton(50);
    analysis.SetCorrectionTolerance(1e-12, 1e-14);
    analysis.SetLoadIncrementCallback(chrono_types::make_shared<DriverMotion>(model.driver, 3.5 * uy));
    model.sys.DoStaticAnalysis(analysis);

    EXPECT_NEAR(model.driver->GetPos().z(), 0, 1e-12);
    EXPECT_NEAR(model.body->GetPos().z(), -0.75 * uy, 1e-10);
    EXPECT_NEAR(model.bushing->GetPlasticDeformation().z(), -1.5 * uy, 1e-10);
}

INSTANTIATE_TEST_SUITE_P(ChLoadBodyBodyBushingPlastic,
                         BushingPlasticTest,
                         ::testing::Values(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, ChTimestepper::Type::EULER_IMPLICIT, ChTimestepper::Type::HHT));

// A copy of the plastic bushing is a plastic bushing with the same yield
TEST(ChLoadBodyBodyBushingPlastic, clone) {
    auto bodyA = chrono_types::make_shared<ChBody>();
    auto bodyB = chrono_types::make_shared<ChBody>();
    ChLoadBodyBodyBushingPlastic bushing(bodyA, bodyB, ChFrame<>(), ChVector3d(1), ChVector3d(0), ChVector3d(2, 3, 4));
    std::unique_ptr<ChLoadBase> copy(bushing.Clone());
    auto plastic = dynamic_cast<ChLoadBodyBodyBushingPlastic*>(copy.get());
    ASSERT_NE(plastic, nullptr);
    EXPECT_EQ(plastic->GetYield(), ChVector3d(2, 3, 4));
}
