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
// Test for the stick-slip behavior of ChLinkLockBrake.
//
// A wheel (moment of inertia J about the axis of a revolute joint to the ground) is braked by a ChLinkLockBrake with
// brake torque Tb and sticking coefficient s, i.e. static torque s*Tb, and loaded by a constant torque Text:
//  - Text < s*Tb, wheel at rest: the brake sticks, the wheel stays at rest and the brake carries Text.
//  - Text > s*Tb, wheel at rest: the brake slips, the wheel accelerates at (Text - Tb) / J.
//  - Text = 0, initial speed w0: the wheel decelerates at Tb / J, stops after the angle J w0^2 / (2 Tb) and then stays
//    at rest (no chattering of the brake torque around zero speed).
// The same checks are made for a slider on a prismatic joint braked by a ChLinkLockBrake in TRANSLATEX mode.
//
// =============================================================================

#include <cmath>
#include <memory>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChLinkLockBrake.h"
#include "chrono/physics/ChSystemNSC.h"

#include "gtest/gtest.h"

using namespace chrono;

const double J = 0.5;      // moment of inertia of the wheel (or mass of the slider)
const double Tb = 10;      // brake torque (or force)
const double s = 1.5;      // sticking coefficient: static torque s * Tb = 15
const double step = 1e-3;  // time step

class BrakeTest : public ::testing::TestWithParam<ChTimestepper::Type> {
  protected:
    // Wheel (rotation about Z) or slider (translation along X), braked relative to the ground
    void Create(bool rotation, double load, double speed0) {
        sys_ptr = std::make_unique<ChSystemNSC>();
        ChSystemNSC& sys = *sys_ptr;
        sys.SetSolverType(ChSolver::Type::SPARSE_QR);
        sys.SetTimestepperType(GetParam());
        sys.SetGravitationalAcceleration(VNULL);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        body = chrono_types::make_shared<ChBody>();
        body->SetMass(J);
        body->SetInertiaXX(ChVector3d(J, J, J));
        sys.AddBody(body);

        unsigned int idx = body->AddAccumulator();
        brake = chrono_types::make_shared<ChLinkLockBrake>();
        if (rotation) {
            auto joint = chrono_types::make_shared<ChLinkLockRevolute>();
            joint->Initialize(body, ground, ChFrame<>());
            sys.AddLink(joint);
            body->SetAngVelParent(ChVector3d(0, 0, speed0));
            body->AccumulateTorque(idx, ChVector3d(0, 0, load), false);
        } else {
            // The prismatic joint slides along its Z axis, the brake along its X axis
            auto joint = chrono_types::make_shared<ChLinkLockPrismatic>();
            joint->Initialize(body, ground, ChFrame<>(VNULL, QuatFromAngleY(CH_PI_2)));
            sys.AddLink(joint);
            body->SetPosDt(ChVector3d(speed0, 0, 0));
            body->AccumulateForce(idx, ChVector3d(load, 0, 0), VNULL, false);
            brake->SetBrakeMode(ChLinkLockBrake::Mode::TRANSLATEX);
        }
        brake->Initialize(body, ground, ChFrame<>());
        brake->SetBrakeTorque(Tb);
        brake->SetStickingCoeff(s);
        sys.AddLink(brake);
    }

    void Run(double t_end) {
        while (sys_ptr->GetChTime() < t_end - step / 2)
            sys_ptr->DoStepDynamics(step);
    }

    double Speed(bool rotation) const { return rotation ? body->GetAngVelParent().z() : body->GetPosDt().x(); }

    // Rotation angle about Z, or position along X
    double Coordinate(bool rotation) const {
        if (!rotation)
            return body->GetPos().x();
        auto q = body->GetRot();
        return 2 * std::atan2(q.e3(), q.e0());
    }

    double Reaction(bool rotation) const {
        auto r = brake->GetReaction2();
        return rotation ? r.torque.z() : r.force.x();
    }

    std::unique_ptr<ChSystemNSC> sys_ptr;
    std::shared_ptr<ChBody> body;
    std::shared_ptr<ChLinkLockBrake> brake;
};

// Load below the static torque: the brake sticks and carries the load
TEST_P(BrakeTest, stick) {
    for (bool rotation : {true, false}) {
        Create(rotation, 12, 0);
        Run(1.0);
        EXPECT_NEAR(Speed(rotation), 0, 1e-9) << (rotation ? "rotation" : "translation");
        EXPECT_NEAR(Coordinate(rotation), 0, 1e-9) << (rotation ? "rotation" : "translation");
        EXPECT_NEAR(std::abs(Reaction(rotation)), 12, 1e-6) << (rotation ? "rotation" : "translation");
    }
}

// Load above the static torque: the brake slips and applies the brake torque against the motion
TEST_P(BrakeTest, slip) {
    for (bool rotation : {true, false}) {
        Create(rotation, 20, 0);
        Run(1.0);
        // (20 - 10) / 0.5 * 1 s, less the steps spent sticking before the release (the excess reaction is confirmed in two steps)
        EXPECT_NEAR(Speed(rotation), 20, 3 * 20 * step) << (rotation ? "rotation" : "translation");
    }
}

// No load: the brake stops the wheel and then holds it, at the angle where it stopped
TEST_P(BrakeTest, stop) {
    const double w0 = 12;
    const double stop = J * w0 * w0 / (2 * Tb);  // 3.6 rad (or m), reached at t = J w0 / Tb = 0.6 s
    for (bool rotation : {true, false}) {
        Create(rotation, 0, w0);
        Run(1.0);
        double c1 = Coordinate(rotation);
        EXPECT_NEAR(Speed(rotation), 0, 1e-9) << (rotation ? "rotation" : "translation");
        if (rotation)
            EXPECT_NEAR(std::remainder(c1 - stop, CH_2PI), 0, 2 * w0 * step);
        else
            EXPECT_NEAR(c1, stop, 2 * w0 * step);
        Run(1.5);
        EXPECT_NEAR(Speed(rotation), 0, 1e-9) << (rotation ? "rotation" : "translation");
        EXPECT_NEAR(Coordinate(rotation), c1, 1e-9) << (rotation ? "rotation" : "translation");
    }
}

INSTANTIATE_TEST_SUITE_P(ChLinkLockBrake,
                         BrakeTest,
                         ::testing::Values(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, ChTimestepper::Type::EULER_IMPLICIT, ChTimestepper::Type::HHT));
