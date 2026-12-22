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
// Test for ChShaftsDriveline8WD::GetSpindleTorque.
//
// Each axle differential is a ChShaftsPlanetary with the differential box as carrier (shaft 1) and the left and right
// axle shafts as shafts 2 and 3, with the Willis ratio t0 = -1, i.e. the constraint 2 w1 - w2 - w3 = 0. With the
// Lagrange multiplier l, the reaction torques are R1 = 2 l, R2 = -l, R3 = -l. The locking clutch acts between the two
// axle shafts. The torque on a spindle is therefore -R2 - C1 (left) and -R3 - C2 (right), with C1, C2 the clutch
// reactions, as in ChShaftsDriveline4WD and ChShaftsDriveline6WD.
//
// Four-axle vehicle with the 8WD shafts driveline (axle conical gear ratio 0.1), chassis fixed, all wheels held by the
// brakes, open differentials. The central differential, the two group differentials and the four axle differentials
// split a driveshaft torque T equally, so that each wheel receives T / 8 / 0.1.
//
// The reactions of this chain of seven differentials are those of a static problem, which an iterative solver resolves
// only partially in a fixed number of iterations (with the vehicle default of 150 iterations and no warm start, each
// wheel reads about 76% of the exact value at every step). The solver is therefore warm started from the previous
// step, so that the reactions converge over the steps of the test.
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/solver/ChIterativeSolver.h"

#include "chrono_models/vehicle/mrole/mrole_VehicleFull.h"

using namespace chrono;
using namespace chrono::vehicle;

TEST(ChShaftsDriveline8WD, SpindleTorqueSplit) {
    const double T = 100;      // driveshaft torque (N m)
    const double ratio = 0.1;  // mrole_Driveline8WD axle conical gear ratio
    const double step = 1e-3;  // step size (s)

    mrole::mrole_VehicleFull vehicle(true, DrivelineTypeWV::AWD8, BrakeType::SHAFTS, SteeringTypeWV::PITMAN_ARM, false, ChContactMethod::NSC, CollisionType::NONE);
    vehicle.Initialize(ChCoordsys<>(ChVector3d(0, 0, 1), QUNIT), 0);
    auto driveline = vehicle.GetDriveline();

    auto solver = vehicle.GetSystem()->GetSolver()->AsIterative();
    ASSERT_TRUE(solver);
    solver->EnableWarmStart(true);
    solver->SetMaxIterations(1000);

    DriverInputs inputs = {0, 0, 1, 0};  // full braking
    double time = 0;
    for (int i = 0; i < 200; i++) {
        vehicle.Synchronize(time, inputs);
        driveline->Synchronize(time, inputs, T);
        vehicle.Advance(step);
        time += step;
    }

    const double expected = T / 8 / ratio;
    for (int axle = 0; axle < 4; axle++) {
        double left = driveline->GetSpindleTorque(axle, LEFT);
        double right = driveline->GetSpindleTorque(axle, RIGHT);
        EXPECT_NEAR(left, expected, 1e-2 * T) << "axle " << axle;
        EXPECT_NEAR(right, expected, 1e-2 * T) << "axle " << axle;
    }
}
