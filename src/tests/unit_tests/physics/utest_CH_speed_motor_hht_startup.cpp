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
// Tests for smooth startup of speed motors (ChLinkMotorRotationSpeed,
// ChLinkMotorLinearSpeed, ChShaftsMotorSpeed) with drift avoidance enabled
// under HHT and Newmark implicit integrators.
//
// When the driven body or shaft starts at the exact motor setpoint velocity,
// the motor's internal auxiliary acceleration variable must be initialized from
// the speed function at t0 so that the predictor and step update produce zero
// initial acceleration rather than an O(1/dt) constraint impulse on step 1.
//
// =============================================================================

#include <cmath>

#include "chrono/functions/ChFunctionConst.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkMotorLinearSpeed.h"
#include "chrono/physics/ChLinkMotorRotationSpeed.h"
#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsMotorSpeed.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

void ConfigureIntegrator(ChSystemSMC& sys, bool use_hht) {
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    if (use_hht) {
        auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
        hht->SetAlpha(-0.2);
        hht->SetStepControl(false);
        sys.SetTimestepper(hht);
    } else {
        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        sys.SetTimestepper(newmark);
    }
}

void CheckRotationSpeedMotorStartup(double dt, bool use_hht) {
    const double omega = 100.0;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    ConfigureIntegrator(sys, use_hht);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto rotor = chrono_types::make_shared<ChBody>();
    rotor->SetMass(1.0);
    rotor->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
    rotor->SetAngVelParent(ChVector3d(0, 0, omega));
    sys.AddBody(rotor);

    auto motor = chrono_types::make_shared<ChLinkMotorRotationSpeed>();
    motor->Initialize(rotor, ground, ChFrame<>(VNULL, QUNIT));
    motor->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(omega));
    motor->AvoidAngleDrift(true);
    sys.AddLink(motor);

    sys.DoStepDynamics(dt);

    const std::string tag = std::string(use_hht ? "HHT" : "Newmark") + ", dt=" + std::to_string(dt);
    EXPECT_LT(rotor->GetAngAccParent().Length(), 1e-3) << tag;
    EXPECT_NEAR(rotor->GetAngVelParent().z(), omega, 1e-6) << tag;
    EXPECT_LT(std::abs(motor->GetMotorTorque()), 1e-3) << tag;
    EXPECT_LT(motor->GetConstraintViolation().lpNorm<Eigen::Infinity>(), 1e-9) << tag;

    for (int k = 0; k < 10; k++) {
        sys.DoStepDynamics(dt);
        EXPECT_LT(rotor->GetAngAccParent().Length(), 1e-3) << tag << ", step=" << (k + 2);
        EXPECT_NEAR(rotor->GetAngVelParent().z(), omega, 1e-6) << tag << ", step=" << (k + 2);
    }
}

void CheckLinearSpeedMotorStartup(double dt, bool use_hht) {
    const double speed = 5.0;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    ConfigureIntegrator(sys, use_hht);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto slider = chrono_types::make_shared<ChBody>();
    slider->SetMass(1.0);
    slider->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
    slider->SetPosDt(ChVector3d(0, 0, speed));
    sys.AddBody(slider);

    auto motor = chrono_types::make_shared<ChLinkMotorLinearSpeed>();
    motor->Initialize(slider, ground, ChFrame<>(VNULL, QUNIT));
    motor->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(speed));
    motor->SetAvoidPositionDrift(true);
    sys.AddLink(motor);

    sys.DoStepDynamics(dt);

    const std::string tag = std::string(use_hht ? "HHT" : "Newmark") + ", dt=" + std::to_string(dt);
    EXPECT_LT(slider->GetPosDt2().Length(), 1e-3) << tag;
    EXPECT_NEAR(slider->GetPosDt().z(), speed, 1e-6) << tag;
    EXPECT_LT(std::abs(motor->GetMotorForce()), 1e-3) << tag;
    EXPECT_LT(motor->GetConstraintViolation().lpNorm<Eigen::Infinity>(), 1e-9) << tag;

    for (int k = 0; k < 10; k++) {
        sys.DoStepDynamics(dt);
        EXPECT_LT(slider->GetPosDt2().Length(), 1e-3) << tag << ", step=" << (k + 2);
        EXPECT_NEAR(slider->GetPosDt().z(), speed, 1e-6) << tag << ", step=" << (k + 2);
    }
}

void CheckShaftsSpeedMotorStartup(double dt, bool use_hht) {
    const double omega = 100.0;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    ConfigureIntegrator(sys, use_hht);

    auto shaft1 = chrono_types::make_shared<ChShaft>();
    shaft1->SetInertia(0.1);
    shaft1->SetPosDt(omega);
    sys.AddShaft(shaft1);

    auto shaft2 = chrono_types::make_shared<ChShaft>();
    shaft2->SetFixed(true);
    sys.AddShaft(shaft2);

    auto motor = chrono_types::make_shared<ChShaftsMotorSpeed>();
    motor->Initialize(shaft1, shaft2);
    motor->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(omega));
    motor->AvoidDrift(true);
    sys.Add(motor);

    sys.DoStepDynamics(dt);

    const std::string tag = std::string(use_hht ? "HHT" : "Newmark") + ", dt=" + std::to_string(dt);
    EXPECT_LT(std::abs(shaft1->GetPosDt2()), 1e-3) << tag;
    EXPECT_NEAR(shaft1->GetPosDt(), omega, 1e-6) << tag;
    EXPECT_LT(std::abs(motor->GetMotorLoad()), 1e-3) << tag;

    for (int k = 0; k < 10; k++) {
        sys.DoStepDynamics(dt);
        EXPECT_LT(std::abs(shaft1->GetPosDt2()), 1e-3) << tag << ", step=" << (k + 2);
        EXPECT_NEAR(shaft1->GetPosDt(), omega, 1e-6) << tag << ", step=" << (k + 2);
    }
}

}  // namespace

TEST(SpeedMotorStartup, link_rotation_speed) {
    for (double dt : {1e-4, 2e-5}) {
        CheckRotationSpeedMotorStartup(dt, true);
        CheckRotationSpeedMotorStartup(dt, false);
    }
}

TEST(SpeedMotorStartup, link_linear_speed) {
    for (double dt : {1e-4, 2e-5}) {
        CheckLinearSpeedMotorStartup(dt, true);
        CheckLinearSpeedMotorStartup(dt, false);
    }
}

TEST(SpeedMotorStartup, shafts_speed) {
    for (double dt : {1e-4, 2e-5}) {
        CheckShaftsSpeedMotorStartup(dt, true);
        CheckShaftsSpeedMotorStartup(dt, false);
    }
}
