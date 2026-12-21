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
// Unit tests verifying that ChTimestepperNewmark achieves second-order accuracy
// when starting from consistent initial accelerations A(0) assembled via
// DoAssembly(AssemblyAnalysis::Level::ACCELERATION) and resets acceleration
// history on DOF-count change or external time reset.
//
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/utils/ChConstants.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

void AssertSecondOrder(const char* label, const std::array<double, 3>& err) {
    ASSERT_GT(err[1], 0.0) << label;
    ASSERT_GT(err[2], 0.0) << label;
    const double p0 = std::log2(err[0] / err[1]);
    const double p1 = std::log2(err[1] / err[2]);
    EXPECT_NEAR(p0, 2.0, 0.15) << label << " (e0=" << err[0] << ", e1=" << err[1] << ")";
    EXPECT_NEAR(p1, 2.0, 0.15) << label << " (e1=" << err[1] << ", e2=" << err[2] << ")";
}

double AdvancePendulumRK4(double& th, double& w, double w2, double dt) {
    const int substeps = std::max(1, static_cast<int>(std::ceil(dt / 2e-5)));
    const double h = dt / substeps;
    for (int i = 0; i < substeps; ++i) {
        auto f = [w2](double t_ang) { return -w2 * std::sin(t_ang); };
        const double k1t = w;
        const double k1w = f(th);
        const double k2t = w + 0.5 * h * k1w;
        const double k2w = f(th + 0.5 * h * k1t);
        const double k3t = w + 0.5 * h * k2w;
        const double k3w = f(th + 0.5 * h * k2t);
        const double k4t = w + h * k3w;
        const double k4w = f(th + h * k3t);
        th += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        w += (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
    }
    return th;
}

}  // namespace

TEST(ChTimestepperNewmarkInitialAcceleration, harmonic_oscillator_second_order) {
    const double m = 1.0;
    const double k = 100.0;
    const double omega = std::sqrt(k / m);
    const double l0 = 0.5;
    const double amp = 0.1;
    const double t_end = 1.2;

    auto run_osc = [&](double dt, double& step1_vel_err) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        newmark->SetGammaBeta(0.5, 0.25);
        newmark->SetRelTolerance(1e-10);
        newmark->SetAbsTolerances(1e-12);
        newmark->SetMaxIters(20);
        sys.SetTimestepper(newmark);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto mass = chrono_types::make_shared<ChBody>();
        mass->SetMass(m);
        mass->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
        mass->SetPos(ChVector3d(l0 + amp, 0.0, 0.0));
        sys.AddBody(mass);

        auto spring = chrono_types::make_shared<ChLinkTSDA>();
        spring->Initialize(ground, mass, false, VNULL, ChVector3d(l0 + amp, 0.0, 0.0));
        spring->SetRestLength(l0);
        spring->SetSpringCoefficient(k);
        spring->IsStiff(true);
        sys.AddLink(spring);

        EXPECT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        double max_err = 0.0;
        const int nsteps = static_cast<int>(std::lround(t_end / dt));
        for (int step = 1; step <= nsteps; ++step) {
            sys.DoStepDynamics(dt);
            const double t = step * dt;
            const double x_exact = l0 + amp * std::cos(omega * t);
            max_err = std::max(max_err, std::abs(mass->GetPos().x() - x_exact));
            if (step == 1) {
                const double v_exact = -amp * omega * std::sin(omega * t);
                step1_vel_err = std::abs(mass->GetPosDt().x() - v_exact);
            }
        }
        return max_err;
    };

    const std::array<double, 3> dts = {4e-3, 2e-3, 1e-3};
    std::array<double, 3> errs{};
    std::array<double, 3> step1_vel_errs{};
    for (size_t i = 0; i < dts.size(); ++i)
        errs[i] = run_osc(dts[i], step1_vel_errs[i]);

    AssertSecondOrder("Newmark (0.5, 0.25) harmonic oscillator", errs);
    // Step-1 velocity error is O(h^3) (~5e-6 at dt=4 ms), not O(h) (~2e-2 without A(0)).
    EXPECT_LT(step1_vel_errs[0], 1e-4);
    EXPECT_LT(errs[2], 1e-5);
}

TEST(ChTimestepperNewmarkInitialAcceleration, torque_free_rotor_first_step_and_second_order) {
    const double I1 = 2.0;
    const double I3 = 1.0;
    const double wt = 2.0;
    const double w3 = 10.0;
    const double W = ((I1 - I3) / I1) * w3;
    const double L0_mag = std::hypot(I1 * wt, I3 * w3);

    // Default Newmark (gamma=0.6, beta=0.32): consistent gyroscopic A(0) avoids the O(h) step-1 velocity jump.
    {
        const double dt = 5e-3;
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        newmark->SetRelTolerance(1e-10);
        newmark->SetAbsTolerances(1e-12);
        newmark->SetMaxIters(20);
        sys.SetTimestepper(newmark);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetInertiaXX(ChVector3d(I1, I1, I3));
        body->SetAngVelLocal(ChVector3d(wt, 0.0, w3));
        sys.AddBody(body);

        ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        sys.DoStepDynamics(dt);
        const ChVector3d w = body->GetAngVelLocal();
        const ChVector3d w_exact(wt * std::cos(W * dt), -wt * std::sin(W * dt), w3);
        const double L1_mag = ChVector3d(I1 * w.x(), I1 * w.y(), I3 * w.z()).Length();
        EXPECT_LT((w - w_exact).Length(), 1e-3);
        EXPECT_LT(std::abs(L1_mag - L0_mag), 1e-4);
    }

    // Second-order Newmark (gamma=0.5, beta=0.25): preserves |L| to solver tolerance and achieves O(h^2).
    const double t_end = 1.0;
    auto run_body = [&](double dt, double& max_L_err) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        newmark->SetGammaBeta(0.5, 0.25);
        newmark->SetRelTolerance(1e-10);
        newmark->SetAbsTolerances(1e-12);
        newmark->SetMaxIters(20);
        sys.SetTimestepper(newmark);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetInertiaXX(ChVector3d(I1, I1, I3));
        body->SetAngVelLocal(ChVector3d(wt, 0.0, w3));
        sys.AddBody(body);

        EXPECT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        double max_err = 0.0;
        max_L_err = 0.0;
        const int nsteps = static_cast<int>(std::lround(t_end / dt));
        for (int k = 1; k <= nsteps; ++k) {
            sys.DoStepDynamics(dt);
            const double t = k * dt;
            const ChVector3d w = body->GetAngVelLocal();
            const ChVector3d w_exact(wt * std::cos(W * t), -wt * std::sin(W * t), w3);
            const double L_mag = ChVector3d(I1 * w.x(), I1 * w.y(), I3 * w.z()).Length();
            max_err = std::max(max_err, (w - w_exact).Length());
            max_L_err = std::max(max_L_err, std::abs(L_mag - L0_mag));
        }
        return max_err;
    };

    const std::array<double, 3> dts = {4e-3, 2e-3, 1e-3};
    std::array<double, 3> errs{};
    for (size_t i = 0; i < dts.size(); ++i) {
        double max_L_err = 0.0;
        errs[i] = run_body(dts[i], max_L_err);
        EXPECT_LT(max_L_err, 1e-9) << "dt=" << dts[i];
    }
    AssertSecondOrder("Newmark (0.5, 0.25) torque-free rotor", errs);
}

TEST(ChTimestepperNewmarkInitialAcceleration, pendulum_moving_start_second_order) {
    const double r = 0.05;
    const double rho = 1000.0;
    const double L = 1.0;
    const double g = 9.81;
    const double th0 = 30.0 * CH_DEG_TO_RAD;
    const double w0 = 2.0;
    const double t_end = 3.2;

    const double m = (4.0 / 3.0) * CH_PI * r * r * r * rho;
    const double inertia_sphere = 0.4 * m * r * r;
    const double inertia_pivot = m * L * L + inertia_sphere;
    const double w2 = m * g * L / inertia_pivot;

    auto run_pend = [&](double dt, double& max_viol, double& step1_vel_err) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        newmark->SetGammaBeta(0.5, 0.25);
        newmark->SetRelTolerance(1e-10);
        newmark->SetAbsTolerances(1e-12);
        newmark->SetMaxIters(20);
        sys.SetTimestepper(newmark);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto ball = chrono_types::make_shared<ChBody>();
        ball->SetMass(m);
        ball->SetInertiaXX(ChVector3d(inertia_sphere, inertia_sphere, inertia_sphere));
        ball->SetPos(ChVector3d(L * std::sin(th0), 0.0, -L * std::cos(th0)));
        ball->SetPosDt(ChVector3d(L * w0 * std::cos(th0), 0.0, L * w0 * std::sin(th0)));
        ball->SetAngVelParent(ChVector3d(0.0, -w0, 0.0));
        sys.AddBody(ball);

        auto joint = chrono_types::make_shared<ChLinkLockRevolute>();
        joint->Initialize(ground, ball, ChFrame<>(VNULL, QuatFromAngleX(-CH_PI_2)));
        sys.AddLink(joint);

        EXPECT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        double max_err = 0.0;
        max_viol = 0.0;
        step1_vel_err = 0.0;
        double th_ref = th0;
        double w_ref = w0;
        const int nsteps = static_cast<int>(std::lround(t_end / dt));
        for (int k = 1; k <= nsteps; ++k) {
            sys.DoStepDynamics(dt);
            AdvancePendulumRK4(th_ref, w_ref, w2, dt);
            if (k == 1) {
                const ChVector3d v_exact(L * w_ref * std::cos(th_ref), 0.0, L * w_ref * std::sin(th_ref));
                step1_vel_err = (ball->GetPosDt() - v_exact).Length();
            }
            const ChVector3d pos = ball->GetPos();
            const double th_num = std::atan2(pos.x(), -pos.z());
            max_err = std::max(max_err, std::abs(th_num - th_ref));
            max_viol = std::max(max_viol, joint->GetConstraintViolation().lpNorm<Eigen::Infinity>());
        }
        return max_err;
    };

    const std::array<double, 3> dts = {8e-3, 4e-3, 2e-3};
    std::array<double, 3> errs{};
    double step1_vel_err_coarse = 0.0;
    for (size_t i = 0; i < dts.size(); ++i) {
        double max_viol = 0.0;
        double step1_vel_err = 0.0;
        errs[i] = run_pend(dts[i], max_viol, step1_vel_err);
        if (i == 0)
            step1_vel_err_coarse = step1_vel_err;
        EXPECT_LT(max_viol, 1e-9);
    }
    // Step-1 velocity error must avoid the O(h) jump (~0.025 m/s without A_0 and LoadConstraint_Bias).
    EXPECT_LT(step1_vel_err_coarse, 1e-3);
    // Undamped Newmark (0.5, 0.25) on this DAE converges faster than O(h^2) (~2.9 observed) instead of ~1.0 without A_0.
    const double p0 = std::log2(errs[0] / errs[1]);
    const double p1 = std::log2(errs[1] / errs[2]);
    EXPECT_GE(p0, 1.85) << " (e0=" << errs[0] << ", e1=" << errs[1] << ")";
    EXPECT_GE(p1, 1.85) << " (e1=" << errs[1] << ", e2=" << errs[2] << ")";
    EXPECT_LT(errs[2], 5e-4);
}

TEST(ChTimestepperNewmarkInitialAcceleration, time_reset_and_dof_change_recompute_acceleration) {
    const double m = 1.0;
    const double k = 100.0;
    const double omega = std::sqrt(k / m);
    const double l0 = 0.5;
    const double amp = 0.1;
    const double dt = 2e-3;
    const int nsteps = 50;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
    newmark->SetGammaBeta(0.5, 0.25);
    newmark->SetRelTolerance(1e-10);
    newmark->SetAbsTolerances(1e-12);
    sys.SetTimestepper(newmark);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto mass = chrono_types::make_shared<ChBody>();
    mass->SetMass(m);
    mass->SetPos(ChVector3d(l0 + amp, 0.0, 0.0));
    sys.AddBody(mass);

    auto spring = chrono_types::make_shared<ChLinkTSDA>();
    spring->Initialize(ground, mass, false, VNULL, ChVector3d(l0 + amp, 0.0, 0.0));
    spring->SetRestLength(l0);
    spring->SetSpringCoefficient(k);
    sys.AddLink(spring);

    ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    for (int i = 0; i < nsteps; ++i)
        sys.DoStepDynamics(dt);
    const double x_ref = mass->GetPos().x();
    const double v_ref = mass->GetPosDt().x();

    // Reset state and time on the same system/timestepper; Newmark must clear stale a_vel and match bit-for-bit.
    sys.SetChTime(0.0);
    mass->SetPos(ChVector3d(l0 + amp, 0.0, 0.0));
    mass->SetPosDt(VNULL);
    mass->SetPosDt2(VNULL);
    ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    for (int i = 0; i < nsteps; ++i)
        sys.DoStepDynamics(dt);

    EXPECT_NEAR(mass->GetPos().x(), x_ref, 1e-13);
    EXPECT_NEAR(mass->GetPosDt().x(), v_ref, 1e-12);

    // Add a second stretched mass-spring oscillator mid-run (DOF-count change); Newmark must clear stale a_vel.
    auto mass2 = chrono_types::make_shared<ChBody>();
    mass2->SetMass(m);
    mass2->SetPos(ChVector3d(l0 + amp, 1.0, 0.0));
    sys.AddBody(mass2);

    auto spring2 = chrono_types::make_shared<ChLinkTSDA>();
    spring2->Initialize(ground, mass2, false, ChVector3d(0.0, 1.0, 0.0), ChVector3d(l0 + amp, 1.0, 0.0));
    spring2->SetRestLength(l0);
    spring2->SetSpringCoefficient(k);
    sys.AddLink(spring2);

    ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    sys.DoStepDynamics(dt);
    const double v2_exact = -amp * omega * std::sin(omega * dt);
    EXPECT_LT(std::abs(mass2->GetPosDt().x() - v2_exact), 1e-5);
}
