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
// Unit tests verifying that ChTimestepperHHT achieves second-order accuracy O(h^2)
// when starting from a state with nonzero initial acceleration a(0) != 0 (e.g.,
// released from rest away from equilibrium, nonzero initial gyroscopic torque,
// or nonzero constraint reactions / quadratic-velocity bias) assembled via
// DoAssembly(AssemblyAnalysis::Level::ACCELERATION).
//
// Because HHT uses a_n in the Newmark kinematic formulas and (f_n + Cq'*l_n) in
// the -alpha/(1+alpha) residual term, leaving A_0 = 0 or L_0 = 0 introduces an
// O(h) velocity error on step 1 (degrading global accuracy to ~O(h)) and an O(1)
// transient in the step-1 Lagrange multipliers.
//
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "chrono/input_output/ChCheckpointBlock.h"
#include "chrono/functions/ChFunctionRamp.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkMotorRotationSpeed.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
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

// Integrate theta'' = -w2 * sin(theta) using RK4 with substeps <= 2e-5 s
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

struct PendulumResult {
    double max_theta_err = 0.0;
    double step1_reaction_mag = 0.0;
    double max_joint_viol = 0.0;
};

PendulumResult RunPendulumHHT(double dt, double th0, double w0) {
    const double r = 0.05;
    const double rho = 1000.0;
    const double L = 1.0;
    const double g = 9.81;
    const double t_end = 3.2;

    const double m = (4.0 / 3.0) * CH_PI * r * r * r * rho;
    const double inertia_sphere = 0.4 * m * r * r;
    const double inertia_pivot = m * L * L + inertia_sphere;
    const double w2 = m * g * L / inertia_pivot;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetStepControl(false);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-12);
    hht->SetMaxIters(20);
    sys.SetTimestepper(hht);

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

    PendulumResult res;
    double th_ref = th0;
    double w_ref = w0;
    const int nsteps = static_cast<int>(std::lround(t_end / dt));
    for (int k = 1; k <= nsteps; ++k) {
        sys.DoStepDynamics(dt);
        AdvancePendulumRK4(th_ref, w_ref, w2, dt);

        if (k == 1)
            res.step1_reaction_mag = joint->GetReaction2().force.Length();

        const ChVector3d pos = ball->GetPos();
        const double th_num = std::atan2(pos.x(), -pos.z());
        res.max_theta_err = std::max(res.max_theta_err, std::abs(th_num - th_ref));
        res.max_joint_viol = std::max(res.max_joint_viol, joint->GetConstraintViolation().lpNorm<Eigen::Infinity>());
    }
    return res;
}

}  // namespace

TEST(ChTimestepperHHTInitialAcceleration, harmonic_oscillator_from_rest_second_order) {
    const double m = 1.0;
    const double k = 100.0;
    const double omega = std::sqrt(k / m);
    const double l0 = 0.5;
    const double amp = 0.1;
    const double t_end = 1.2;

    auto run_osc = [&](double dt, bool step_control, double& step1_vel_err) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
        hht->SetAlpha(-0.2);
        hht->SetStepControl(step_control);
        hht->SetRelTolerance(1e-10);
        hht->SetAbsTolerances(1e-12);
        hht->SetMaxIters(20);
        sys.SetTimestepper(hht);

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

    for (bool step_control : {false, true}) {
        std::array<double, 3> errs{};
        std::array<double, 3> step1_vel_errs{};
        const std::array<double, 3> dts = {4e-3, 2e-3, 1e-3};
        for (size_t i = 0; i < dts.size(); ++i)
            errs[i] = run_osc(dts[i], step_control, step1_vel_errs[i]);

        AssertSecondOrder(step_control ? "oscillator (step_control=true)" : "oscillator (step_control=false)", errs);
        // Step-1 velocity error must be O(h^3) (~2e-5 at dt=4 ms), not O(h) (~1.2e-2 without a(0)).
        EXPECT_LT(step1_vel_errs[0], 1e-4);
        EXPECT_LT(errs[2], 2e-5);
    }
}

TEST(ChTimestepperHHTInitialAcceleration, time_reset_recomputes_initial_acceleration) {
    const double m = 1.0;
    const double k = 100.0;
    const double l0 = 0.5;
    const double amp = 0.1;
    const double dt = 2e-3;
    const int nsteps = 100;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetStepControl(false);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-12);
    sys.SetTimestepper(hht);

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

    // Reset state and time on the same system/timestepper; HHT must clear stale a_vel and match bit-for-bit.
    sys.SetChTime(0.0);
    mass->SetPos(ChVector3d(l0 + amp, 0.0, 0.0));
    mass->SetPosDt(VNULL);
    mass->SetPosDt2(VNULL);
    ASSERT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    for (int i = 0; i < nsteps; ++i)
        sys.DoStepDynamics(dt);

    EXPECT_NEAR(mass->GetPos().x(), x_ref, 1e-13);
    EXPECT_NEAR(mass->GetPosDt().x(), v_ref, 1e-12);
}

TEST(ChTimestepperHHTInitialAcceleration, pendulum_from_rest_second_order_and_reactions) {
    const double th0 = 30.0 * CH_DEG_TO_RAD;
    const double r = 0.05;
    const double rho = 1000.0;
    const double L = 1.0;
    const double g = 9.81;
    const double m = (4.0 / 3.0) * CH_PI * r * r * r * rho;
    const double inertia_pivot = m * L * L + 0.4 * m * r * r;
    const double f_radial0 = m * g * std::cos(th0);
    const double f_tangential0 = m * g * std::sin(th0) * (1.0 - m * L * L / inertia_pivot);
    const double exact_react0 = std::hypot(f_radial0, f_tangential0);

    const std::array<double, 3> dts = {8e-3, 4e-3, 2e-3};
    std::array<double, 3> errs{};
    for (size_t i = 0; i < dts.size(); ++i) {
        const PendulumResult res = RunPendulumHHT(dts[i], th0, 0.0);
        errs[i] = res.max_theta_err;
        EXPECT_LT(res.max_joint_viol, 1e-9);
        // Step-1 reaction must match the initial hinge reaction without the O(1) spike from L_0 = 0.
        EXPECT_NEAR(res.step1_reaction_mag, exact_react0, 1e-3 * m * g) << "dt=" << dts[i];
    }
    AssertSecondOrder("pendulum released from rest", errs);
}

TEST(ChTimestepperHHTInitialAcceleration, pendulum_moving_start_includes_bias_and_second_order) {
    const double th0 = 30.0 * CH_DEG_TO_RAD;
    const double w0 = 2.0;
    const double r = 0.05;
    const double rho = 1000.0;
    const double L = 1.0;
    const double g = 9.81;
    const double m = (4.0 / 3.0) * CH_PI * r * r * r * rho;
    const double inertia_pivot = m * L * L + 0.4 * m * r * r;
    const double f_radial0 = m * g * std::cos(th0) + m * L * w0 * w0;
    const double f_tangential0 = m * g * std::sin(th0) * (1.0 - m * L * L / inertia_pivot);
    const double exact_react0 = std::hypot(f_radial0, f_tangential0);

    const std::array<double, 3> dts = {8e-3, 4e-3, 2e-3};
    std::array<double, 3> errs{};
    for (size_t i = 0; i < dts.size(); ++i) {
        const PendulumResult res = RunPendulumHHT(dts[i], th0, w0);
        errs[i] = res.max_theta_err;
        EXPECT_LT(res.max_joint_viol, 1e-9);
        // With moving start, HHT evaluates reactions near t_{1+alpha}, leaving an O(h) shift (~0.02 N at 8 ms) vs O(1) (>1 N) if L_0 = 0.
        EXPECT_NEAR(res.step1_reaction_mag, exact_react0, 0.1 * m * g) << "dt=" << dts[i];
    }
    AssertSecondOrder("pendulum moving start", errs);
}

TEST(ChTimestepperHHTInitialAcceleration, torque_free_symmetric_body_second_order) {
    const double I1 = 2.0;
    const double I3 = 1.0;
    const double wt = 2.0;
    const double w3 = 10.0;
    const double W = ((I1 - I3) / I1) * w3;
    const double t_end = 1.0;

    auto run_body = [&](double dt) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
        hht->SetAlpha(-0.2);
        hht->SetStepControl(false);
        hht->SetRelTolerance(1e-10);
        hht->SetAbsTolerances(1e-12);
        hht->SetMaxIters(20);
        sys.SetTimestepper(hht);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetInertiaXX(ChVector3d(I1, I1, I3));
        body->SetAngVelLocal(ChVector3d(wt, 0.0, w3));
        sys.AddBody(body);

        EXPECT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        double max_err = 0.0;
        const int nsteps = static_cast<int>(std::lround(t_end / dt));
        for (int k = 1; k <= nsteps; ++k) {
            sys.DoStepDynamics(dt);
            const double t = k * dt;
            const ChVector3d w = body->GetAngVelLocal();
            const ChVector3d w_exact(wt * std::cos(W * t), -wt * std::sin(W * t), w3);
            max_err = std::max(max_err, (w - w_exact).Length());
        }
        return max_err;
    };

    const std::array<double, 3> dts = {4e-3, 2e-3, 1e-3};
    std::array<double, 3> errs{};
    for (size_t i = 0; i < dts.size(); ++i)
        errs[i] = run_body(dts[i]);

    AssertSecondOrder("torque-free symmetric body", errs);
}

TEST(ChTimestepperHHTInitialAcceleration, ramp_speed_motor_initial_acceleration_and_torque) {
    // A speed motor with nonzero initial speed has nonzero initial aux_dtdt in IntStateGatherAcceleration;
    // HHT must still solve for the consistent initial rotor acceleration and reaction torque.
    const double alpha = -0.2;
    const double gamma = 0.5 * (1.0 - 2.0 * alpha);
    const double beta = 0.25 * (1.0 - alpha) * (1.0 - alpha);
    const double w0 = 5.0;
    const double k_acc = 4.0;
    const double Izz = 2.0;
    const double t_end = 0.4;

    auto run_motor = [&](double dt, double& step1_acc, double& step1_torque, double& end_acc, double& end_torque) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
        hht->SetAlpha(alpha);
        hht->SetStepControl(false);
        hht->SetRelTolerance(1e-10);
        hht->SetAbsTolerances(1e-12);
        hht->SetMaxIters(20);
        sys.SetTimestepper(hht);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto rotor = chrono_types::make_shared<ChBody>();
        rotor->SetMass(1.0);
        rotor->SetInertiaXX(ChVector3d(0.5, 0.5, Izz));
        rotor->SetAngVelParent(ChVector3d(0.0, 0.0, w0));
        sys.AddBody(rotor);

        auto motor = chrono_types::make_shared<ChLinkMotorRotationSpeed>();
        motor->Initialize(rotor, ground, ChFrame<>(VNULL, QUNIT));
        motor->SetSpeedFunction(chrono_types::make_shared<ChFunctionRamp>(w0, k_acc));
        motor->AvoidAngleDrift(true);
        sys.AddLink(motor);

        EXPECT_EQ(sys.DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

        double max_angle_err = 0.0;
        const int nsteps = static_cast<int>(std::lround(t_end / dt));
        for (int k = 1; k <= nsteps; ++k) {
            sys.DoStepDynamics(dt);
            if (k == 1) {
                step1_acc = rotor->GetAngAccParent().z();
                step1_torque = motor->GetMotorTorque();
            }
            if (k == nsteps) {
                end_acc = rotor->GetAngAccParent().z();
                end_torque = motor->GetMotorTorque();
            }
            const double t = k * dt;
            const double exact_angle = w0 * t + 0.5 * k_acc * t * t;
            max_angle_err = std::max(max_angle_err, std::abs(motor->GetMotorAngle() - exact_angle));
        }
        return max_angle_err;
    };

    // ChLinkMotorRotationSpeed tracks aux_dt via a first-order velocity-level ODE, so HHT's
    // residual evaluation produces aux_dt(h) = w0*h + gamma*(1+alpha)*k_acc*h^2 on step 1.
    // Coupling to the rotor's Newmark kinematics with exact initial state (a0 = k_acc, trq0 = Izz*k_acc)
    // yields a discrete step-1 acceleration ((gamma*(1+alpha) - (0.5 - beta))/beta)*k_acc = (7/6)*k_acc
    // and reaction torque (acc1_expected + alpha*k_acc)/(1+alpha)*Izz = (29/24)*Izz*k_acc, after which
    // the startup transient decays to steady (k_acc, Izz*k_acc).
    const double acc1_expected = ((gamma * (1.0 + alpha) - (0.5 - beta)) / beta) * k_acc;
    const double trq1_expected = ((acc1_expected + alpha * k_acc) / (1.0 + alpha)) * Izz;

    const std::array<double, 3> dts = {8e-3, 4e-3, 2e-3};
    std::array<double, 3> errs{};
    for (size_t i = 0; i < dts.size(); ++i) {
        double acc1 = 0.0;
        double trq1 = 0.0;
        double acc_end = 0.0;
        double trq_end = 0.0;
        errs[i] = run_motor(dts[i], acc1, trq1, acc_end, trq_end);
        EXPECT_NEAR(acc1, acc1_expected, 1e-6);
        EXPECT_NEAR(trq1, trq1_expected, 1e-5);
        EXPECT_NEAR(acc_end, k_acc, 1e-5);
        EXPECT_NEAR(trq_end, Izz * k_acc, 1e-5);
    }
    AssertSecondOrder("ramp speed motor", errs);
}

TEST(ChTimestepperHHTInitialAcceleration, checkpoint_rollback_preserves_time_and_history) {
    const double dt = 5e-3;
    auto build_osc = [](std::shared_ptr<ChBody>& body_out, std::shared_ptr<ChTimestepperHHT>& hht_out) {
        auto sys = chrono_types::make_unique<ChSystemSMC>();
        sys->SetGravitationalAcceleration(VNULL);
        sys->SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

        hht_out = chrono_types::make_shared<ChTimestepperHHT>(sys.get());
        hht_out->SetAlpha(-0.2);
        hht_out->SetStepControl(false);
        hht_out->SetRelTolerance(1e-10);
        hht_out->SetAbsTolerances(1e-12);
        hht_out->SetMaxIters(20);
        sys->SetTimestepper(hht_out);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys->AddBody(ground);

        body_out = chrono_types::make_shared<ChBody>();
        body_out->SetMass(1.0);
        body_out->SetInertiaXX(ChVector3d(1.0, 1.0, 1.0));
        body_out->SetPos(ChVector3d(0.6, 0.0, 0.0));
        body_out->AddAccumulator();
        sys->AddBody(body_out);

        auto spring = chrono_types::make_shared<ChLinkTSDA>();
        spring->Initialize(ground, body_out, false, VNULL, ChVector3d(0.6, 0.0, 0.0));
        spring->SetRestLength(0.5);
        spring->SetSpringCoefficient(100.0);
        sys->AddLink(spring);
        return sys;
    };

    std::shared_ptr<ChBody> b_ref, b_chk;
    std::shared_ptr<ChTimestepperHHT> h_ref, h_chk;
    auto sys_ref = build_osc(b_ref, h_ref);
    auto sys_chk = build_osc(b_chk, h_chk);
    ASSERT_EQ(sys_ref->DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);
    ASSERT_EQ(sys_chk->DoAssembly(AssemblyAnalysis::Level::ACCELERATION), AssemblyAnalysis::ExitFlag::SUCCESS);

    // Advance both systems to t = 2*dt, then apply an external trial load on step 3.
    for (int k = 0; k < 2; ++k) {
        sys_ref->DoStepDynamics(dt);
        sys_chk->DoStepDynamics(dt);
    }

    // Reference system: apply external force F_final = 2.5 N directly for step 3.
    b_ref->EmptyAccumulator(0);
    b_ref->AccumulateForce(0, ChVector3d(2.5, 0.0, 0.0), b_ref->GetPos(), false);
    sys_ref->DoStepDynamics(dt);

    // Rollback system: save state at t = 2*dt, run a trial step with a different load (10 N),
    // restore the checkpoint, apply the final load (2.5 N), and step again.
    ChState x_save;
    ChStateDelta v_save;
    ChStateDelta a_save;
    double t_save = 0.0;
    ChVectorDynamic<> l_save;
    ChCheckpointWriter ts_writer;
    sys_chk->StateSetup(x_save, v_save, a_save);
    sys_chk->StateGather(x_save, v_save, t_save);
    sys_chk->StateGatherAcceleration(a_save);
    sys_chk->StateGatherReactions(l_save);
    h_chk->SaveInternalState(ts_writer);

    b_chk->EmptyAccumulator(0);
    b_chk->AccumulateForce(0, ChVector3d(10.0, 0.0, 0.0), b_chk->GetPos(), false);
    sys_chk->DoStepDynamics(dt);

    // Restore state and timestepper internal state (including T = t_save).
    sys_chk->StateScatter(x_save, v_save, t_save, UpdateFlags::UPDATE_ALL_NO_VISUAL);
    sys_chk->StateScatterAcceleration(a_save);
    sys_chk->StateScatterReactions(l_save);
    ChCheckpointReader ts_reader(ts_writer.GetEntries());
    h_chk->LoadInternalState(ts_reader);
    ts_reader.CheckAtEnd();
    EXPECT_DOUBLE_EQ(h_chk->GetTime(), t_save);

    b_chk->EmptyAccumulator(0);
    b_chk->AccumulateForce(0, ChVector3d(2.5, 0.0, 0.0), b_chk->GetPos(), false);
    sys_chk->DoStepDynamics(dt);

    EXPECT_NEAR(b_chk->GetPos().x(), b_ref->GetPos().x(), 1e-13);
    EXPECT_NEAR(b_chk->GetPosDt().x(), b_ref->GetPosDt().x(), 1e-12);
    EXPECT_NEAR(b_chk->GetPosDt2().x(), b_ref->GetPosDt2().x(), 1e-10);
}
