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
// Test for ChSimpleDrivelineXWD::GetSpindleTorque on a vehicle whose driven axles are not the first ones.
//
// The driveline keeps its axle shafts in the order of the driven axles. GetSpindleTorque takes a vehicle axle index,
// so it must map that index to the driven axle and return 0 for an axle that is not driven (as ChSimpleDriveline
// does).
//
// Four-axle vehicle (chassis fixed, all wheels at rest), with a simple XWD driveline connected to the vehicle axles 1
// and 3 only. A driveshaft torque T is applied. Expected:
// - axles 0 and 2 (not driven): zero spindle torque;
// - axles 1 and 3 (driven): the spindle torque is the torque applied to the axle shaft of that wheel (with opposite
//   sign, as the axle shafts spin opposite to the wheels);
// - the torque is split equally between the two driven axles and, as the wheels turn at the same speed (no
//   differential bias), equally between the two wheels of each axle: each driven wheel receives 1/4 of the total.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

#include "chrono_models/vehicle/mrole/mrole_VehicleFull.h"
#include "chrono_models/vehicle/mrole/driveline/mrole_SimpleDrivelineXWD.h"

using namespace chrono;
using namespace chrono::vehicle;

TEST(ChSimpleDrivelineXWD, SpindleTorqueOfPartlyDrivenVehicle) {
    mrole::mrole_VehicleFull vehicle(true, DrivelineTypeWV::SIMPLE_XWD, BrakeType::SHAFTS, SteeringTypeWV::PITMAN_ARM, false, ChContactMethod::NSC, CollisionType::NONE);
    vehicle.Initialize(ChCoordsys<>(ChVector3d(0, 0, 1), QUNIT), 0);
    ASSERT_EQ(vehicle.GetNumberAxles(), 4u);

    // Simple XWD driveline connected to the vehicle axles 1 and 3 only
    auto driveline = chrono_types::make_shared<mrole::mrole_SimpleDrivelineXWD>("Driveline_1_3");
    driveline->Initialize(vehicle.GetChassis(), vehicle.GetAxles(), std::vector<int>{1, 3});
    ASSERT_EQ(driveline->GetNumDrivenAxles(), 2u);

    const double T = 100;
    DriverInputs inputs = {0, 0, 0, 0};
    driveline->Synchronize(0, inputs, T);

    // Axles that are not driven receive no torque
    for (int axle : {0, 2}) {
        for (auto side : {LEFT, RIGHT})
            EXPECT_EQ(driveline->GetSpindleTorque(axle, side), 0.0) << "axle " << axle;
    }

    // Driven axles: the torque applied to the corresponding axle shaft
    double total = 0;
    for (int axle : {1, 3}) {
        for (auto side : {LEFT, RIGHT}) {
            double applied = -vehicle.GetAxle(axle)->m_suspension->GetAxle(side)->GetAppliedLoad();
            EXPECT_EQ(driveline->GetSpindleTorque(axle, side), applied) << "axle " << axle;
            total += applied;
        }
    }

    // Equal split over the driven axles and over the wheels of each axle
    EXPECT_GT(total, 0);
    for (int axle : {1, 3}) {
        for (auto side : {LEFT, RIGHT})
            EXPECT_NEAR(driveline->GetSpindleTorque(axle, side), 0.25 * total, 1e-12 * total) << "axle " << axle;
    }
}
