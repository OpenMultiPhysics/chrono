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
// Test for ChLinkLockGear at the first step of a dynamic simulation.
//
// Two spur gears (radii rA, rB, no pressure or helix angle) on parallel axes; gear A is driven at constant angular
// speed wA, gear B is on a revolute joint and starts at rest. The gear markers are placed at the contact point by the
// link update; no explicit update is done before the first step. The gear constraint must act from the first step,
// giving wB = -wA * rA / rB at the end of every step.
//
// =============================================================================

#include "chrono/physics/ChLinkLockGear.h"
#include "chrono/physics/ChLinkMotorRotationSpeed.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChLinkLockGear, first_step) {
    double rA = 4;  // radius of gear A
    double rB = 2;  // radius of gear B
    double wA = 3;  // angular speed of gear A
    double tau = rA / rB;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    auto gearA = chrono_types::make_shared<ChBody>();
    gearA->SetMass(10);
    gearA->SetInertiaXX(ChVector3d(1, 1, 1));
    gearA->SetPos(ChVector3d(0, 0, 0));
    gearA->SetAngVelParent(ChVector3d(0, 0, wA));
    sys.Add(gearA);

    auto gearB = chrono_types::make_shared<ChBody>();
    gearB->SetMass(10);
    gearB->SetInertiaXX(ChVector3d(1, 1, 1));
    gearB->SetPos(ChVector3d(rA + rB, 0, 0));
    sys.Add(gearB);

    auto motor = chrono_types::make_shared<ChLinkMotorRotationSpeed>();
    motor->Initialize(gearA, ground, ChFramed(gearA->GetPos()));
    motor->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(wA));
    sys.AddLink(motor);

    auto revoluteB = chrono_types::make_shared<ChLinkLockRevolute>();
    revoluteB->Initialize(gearB, ground, ChFramed(gearB->GetPos()));
    sys.AddLink(revoluteB);

    auto gear = chrono_types::make_shared<ChLinkLockGear>();
    gear->Initialize(gearA, gearB, ChFramed());
    gear->SetTransmissionRatio(tau);
    gear->SetPressureAngle(0);
    gear->SetPitchAngle(0);
    sys.AddLink(gear);

    double time_step = 1e-3;
    while (sys.GetChTime() < 0.1) {
        sys.DoStepDynamics(time_step);
        ASSERT_NEAR(gearB->GetAngVelParent().z(), -wA * tau, 1e-6 * wA) << "t = " << sys.GetChTime();
    }

    // wheel radii computed from the interaxis and the transmission ratio
    EXPECT_NEAR(gear->GetRadius1(), rA, 1e-9);
    EXPECT_NEAR(gear->GetRadius2(), rB, 1e-9);
}
