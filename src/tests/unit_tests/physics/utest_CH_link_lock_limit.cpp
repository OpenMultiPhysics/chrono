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
// Test for the reaction torque of the rotational limits of ChLinkLock.
//
// A pendulum (mass m, center of mass at distance d from a revolute joint with a horizontal axis, gravity g) rests on
// the lower or the upper limit of the joint rotation, at the angle a from the horizontal. In static equilibrium the
// limit carries the gravity torque m g d cos(a), so the reaction torque of the joint on the ground (GetReaction2) about
// the joint axis has magnitude m g d cos(a), with opposite signs on the lower and on the upper limit.
//
// The rotational limits constrain a component of the relative rotation quaternion, sin(a/2), so their Jacobian is
// 1/2 cos(a/2) per unit rotation; the reaction torque must include that factor.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChSolverPSOR.h"

#include "gtest/gtest.h"

using namespace chrono;

// Run the pendulum on a limit at angle a (lower limit if 'upper' is false) and return the reaction torque on the ground
static ChVector3d LimitReaction(double a, bool upper) {
    const double m = 2;
    const double d = 0.5;
    const double g = 9.81;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, -g, 0));
    // The limits are unilateral constraints, which require a VI solver. With a zero tolerance, PSOR always runs the
    // given number of sweeps, which converge this small problem to round-off.
    auto solver = chrono_types::make_shared<ChSolverPSOR>();
    solver->SetMaxIterations(1000);
    solver->SetTolerance(0);
    sys.SetSolver(solver);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    // Center of mass on the side where gravity pushes the pendulum against the limit
    double side = upper ? -1 : 1;
    auto pendulum = chrono_types::make_shared<ChBody>();
    pendulum->SetMass(m);
    pendulum->SetInertiaXX(ChVector3d(0.01, 0.01, 0.01));
    pendulum->SetPos(side * d * ChVector3d(1, 0, 0));
    sys.AddBody(pendulum);

    // Joint angle measured from the horizontal configuration, then the pendulum is turned to the limit angle a
    auto joint = chrono_types::make_shared<ChLinkLockRevolute>();
    joint->Initialize(pendulum, ground, ChFrame<>(VNULL, QUNIT));
    pendulum->SetRot(QuatFromAngleZ(a));
    pendulum->SetPos(side * d * ChVector3d(std::cos(a), std::sin(a), 0));
    joint->LimitRz().SetActive(true);
    joint->LimitRz().SetMin(upper ? a - 1 : a);
    joint->LimitRz().SetMax(upper ? a : a + 1);
    sys.AddLink(joint);

    while (sys.GetChTime() < 0.5)
        sys.DoStepDynamics(1e-3);

    return joint->GetReaction2().torque;
}

TEST(ChLinkLockLimit, reaction_torque) {
    const double mgd = 2 * 9.81 * 0.5;

    auto T_lower = LimitReaction(-0.785, false);
    auto T_upper = LimitReaction(1.2, true);
    std::cout << "lower: " << T_lower << "  expected z " << -mgd * std::cos(0.785) << std::endl;
    std::cout << "upper: " << T_upper << "  expected z " << mgd * std::cos(1.2) << std::endl;

    EXPECT_NEAR(std::abs(T_lower.z()), mgd * std::cos(0.785), 1e-3 * mgd);
    EXPECT_NEAR(std::abs(T_upper.z()), mgd * std::cos(1.2), 1e-3 * mgd);
    EXPECT_LT(T_lower.z() * T_upper.z(), 0);  // the gravity torque, hence the reaction, has opposite signs
    EXPECT_NEAR(T_lower.x(), 0, 1e-6 * mgd);
    EXPECT_NEAR(T_lower.y(), 0, 1e-6 * mgd);
    EXPECT_NEAR(T_upper.x(), 0, 1e-6 * mgd);
    EXPECT_NEAR(T_upper.y(), 0, 1e-6 * mgd);
}
