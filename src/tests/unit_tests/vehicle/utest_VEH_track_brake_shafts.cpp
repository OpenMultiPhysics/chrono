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
// Unit test for ChTrackBrakeShafts brake-shaft orientation relative to the
// chassis body.
//
// ChSprocket couples its axle shaft to the sprocket gear body along (0, -1, 0).
// ChTrackBrakeShafts must couple its reaction shaft to the chassis along the
// same (0, -1, 0) direction so that a locked brake holds zero relative pitch
// angular velocity between the sprocket and the chassis (w_gear_y == w_chassis_y).
// Using (0, +1, 0) instead drives w_gear_y = -w_chassis_y, producing a relative
// angular velocity of -2 * w_chassis_y.
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/solver/ChIterativeSolverVI.h"
#include "chrono_models/vehicle/m113/M113.h"

using namespace chrono;
using namespace chrono::vehicle;

TEST(ChTrackBrakeShafts, LockedBrakeMatchesPitchingChassisSpeed) {
    m113::M113 model;
    model.SetContactMethod(ChContactMethod::NSC);
    model.CreateTrack(false);
    model.SetBrakeType(BrakeType::SHAFTS);
    model.SetDrivelineType(DrivelineTypeTV::SIMPLE);
    model.SetEngineType(EngineModelType::SIMPLE);
    model.SetTransmissionType(TransmissionModelType::AUTOMATIC_SIMPLE_MAP);
    model.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 1.0), QUNIT));
    model.Initialize();

    auto sys = model.GetSystem();
    sys->SetGravitationalAcceleration(VNULL);
    sys->SetSolverType(ChSolver::Type::BARZILAIBORWEIN);
    auto solver = std::static_pointer_cast<ChIterativeSolverVI>(sys->GetSolver());
    solver->SetMaxIterations(200);
    solver->SetTolerance(1e-10);

    auto chassis = model.GetChassisBody();
    auto gear_L = model.GetVehicle().GetTrackAssembly(LEFT)->GetSprocket()->GetGearBody();
    auto gear_R = model.GetVehicle().GetTrackAssembly(RIGHT)->GetSprocket()->GetGearBody();

    DriverInputs inputs;
    inputs.m_steering = 0.0;
    inputs.m_throttle = 0.0;
    inputs.m_braking = 1.0;

    // Apply a pure pitch torque to the chassis while both brakes are fully locked.
    const unsigned int acc_idx = chassis->AddAccumulator();
    chassis->EmptyAccumulator(acc_idx);
    chassis->AccumulateTorque(acc_idx, ChVector3d(0.0, 50000.0, 0.0), true);

    const double dt = 1e-3;
    for (int i = 0; i < 20; ++i) {
        model.Synchronize(sys->GetChTime(), inputs);
        model.Advance(dt);
    }

    const double wy_chassis = chassis->GetAngVelLocal().y();
    ASSERT_GT(std::abs(wy_chassis), 1e-2);
    EXPECT_NEAR(gear_L->GetAngVelLocal().y(), wy_chassis, 1e-6);
    EXPECT_NEAR(gear_R->GetAngVelLocal().y(), wy_chassis, 1e-6);
}
