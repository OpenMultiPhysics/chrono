// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All right reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Test for the differential locking of ChSimpleDriveline.
//
// HMMWV with the simple 4WD driveline (front torque fraction 1/2, conical gear ratio 0.2, axle differential bias
// B = 2), chassis fixed above the ground (no tire forces). The left wheels are locked by their brakes (a wheel with
// traction), the right wheels are free (a lifted wheel or a wheel on ice). A constant driveshaft torque T is applied.
//
// Open differentials: each axle receives T / 2 / 0.2. Once the speed difference exceeds the bias band (0.5 rad/s), the
// slow (held) wheel receives B / (1 + B) and the free wheel 1 / (1 + B) of the axle torque, so that the free wheel
// spins up with the angular acceleration T_free / (I_spindle + I_axle) (angular momentum balance about the spin axis).
//
// Locked differentials (bias 1000): once the speed difference exceeds the bias band, the slow (held) wheel receives
// 1000 / 1001 of the axle torque, and the free wheel spins up 500 times more slowly than with the open differentials
// (bias 2), with the angular acceleration T_free / (I_spindle + I_axle), T_free = T_axle / 1001. Within the band
// [0.25, 0.5] rad/s the bias grows linearly with the speed difference, so the free wheel crosses it in
// I / T_axle * integral of (1 + bias) over the band, about 4 s here; the locked cases run for 10 s and measure the
// acceleration over the second half.
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/solver/ChDirectSolverLS.h"

#include "chrono_models/vehicle/hmmwv/HMMWV.h"

using namespace chrono;
using namespace chrono::vehicle;

static const double T = 100;       // driveshaft torque (N m)
static const double ratio = 0.2;   // HMMWV_SimpleDriveline conical gear ratio
static const double bias = 2;      // HMMWV_SimpleDriveline axle differential max bias
static const double locked = 1e3;  // torque bias ratio of a locked differential in ChSimpleDriveline
static const double step = 1e-3;   // step size (s)

struct WheelData {
    double omega_held[2];      // spin of the held (left) wheels at t_end
    double omega_free[2];      // spin of the free (right) wheels at t_end
    double omega_free_mid[2];  // spin of the free wheels at half time
    double torque_held[2];     // spindle torque on the held wheels at t_end
    double torque_free[2];     // spindle torque on the free wheels at t_end
    double inertia[2];         // spin inertia of the free wheels (spindle with wheel and tire, plus axle shaft)
};

// Run the HMMWV for the time t_end with the given axle to lock (-2: none, -1: both driven axles).
static WheelData RunLockTest(int lock_axle, double t_end) {
    hmmwv::HMMWV_Full hmmwv;
    hmmwv.SetContactMethod(ChContactMethod::NSC);
    hmmwv.SetChassisFixed(true);
    hmmwv.SetDriveType(DrivelineTypeWV::SIMPLE);
    hmmwv.SetBrakeType(BrakeType::SIMPLE);
    hmmwv.SetEngineType(EngineModelType::SIMPLE_MAP);
    hmmwv.SetTransmissionType(TransmissionModelType::AUTOMATIC_SIMPLE_MAP);
    hmmwv.SetTireType(TireModelType::TMEASY);
    hmmwv.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 2), QUNIT));
    hmmwv.Initialize();

    auto& vehicle = hmmwv.GetVehicle();
    auto sys = vehicle.GetSystem();
    // A direct solver resolves the brake locks exactly, independently of the convergence of an iterative solver
    sys->SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto driveline = vehicle.GetDriveline();
    if (lock_axle >= -1)
        vehicle.LockAxleDifferential(lock_axle, true);

    // The held wheels are locked to their uprights by the brakes
    for (int a = 0; a < 2; a++)
        vehicle.GetBrake(a, LEFT)->EnableLocking(true);

    WheelData data;
    for (int a = 0; a < 2; a++) {
        auto spindle = vehicle.GetWheel(a, RIGHT)->GetSpindle();
        data.inertia[a] = spindle->GetInertiaXX().y() + vehicle.GetAxle(a)->m_suspension->GetAxle(RIGHT)->GetInertia();
    }

    // Spin rates of the wheels about their axles (positive for forward rolling)
    auto spin = [&](int a, VehicleSide side) { return vehicle.GetWheel(a, side)->GetSpindle()->GetAngVelLocal().y(); };

    DriverInputs inputs = {0, 0, 0, 0};
    double time = 0;
    int num_steps = (int)std::round(t_end / step);
    for (int i = 0; i < num_steps; i++) {
        driveline->Synchronize(time, inputs, T);
        for (int a = 0; a < 2; a++) {
            vehicle.GetBrake(a, LEFT)->Synchronize(time, 1.0);
            vehicle.GetBrake(a, RIGHT)->Synchronize(time, 0.0);
        }
        sys->DoStepDynamics(step);
        time += step;

        if (i + 1 == num_steps / 2) {
            for (int a = 0; a < 2; a++)
                data.omega_free_mid[a] = spin(a, RIGHT);
        }
    }

    for (int a = 0; a < 2; a++) {
        data.omega_held[a] = spin(a, LEFT);
        data.omega_free[a] = spin(a, RIGHT);
        data.torque_held[a] = driveline->GetSpindleTorque(a, LEFT);
        data.torque_free[a] = driveline->GetSpindleTorque(a, RIGHT);
    }
    return data;
}

TEST(ChSimpleDrivelineLock, OpenDifferential) {
    const double t_end = 1;
    auto data = RunLockTest(-2, t_end);
    const double torque_axle = 0.5 * T / ratio;
    const double torque_free = torque_axle / (1 + bias);
    for (int a = 0; a < 2; a++) {
        // Torque split of the limited-slip differential at its maximum bias
        EXPECT_NEAR(data.torque_held[a], bias * torque_free, 1e-9 * torque_axle);
        EXPECT_NEAR(data.torque_free[a], torque_free, 1e-9 * torque_axle);
        // Held wheel at rest, free wheel spinning up with T_free / I
        EXPECT_NEAR(data.omega_held[a], 0, 1e-3);
        double accel = (data.omega_free[a] - data.omega_free_mid[a]) / (0.5 * t_end);
        EXPECT_NEAR(accel, torque_free / data.inertia[a], 0.01 * torque_free / data.inertia[a]);
        EXPECT_GT(data.omega_free[a], 5.0);
    }
}

// Torque split and spin-up of the free wheel of a locked axle differential
static void CheckLockedAxle(const WheelData& data, int a, double t_end) {
    const double torque_axle = 0.5 * T / ratio;
    const double torque_free = torque_axle / (1 + locked);
    EXPECT_NEAR(data.torque_held[a], locked * torque_free, 1e-9 * torque_axle);
    EXPECT_NEAR(data.torque_free[a], torque_free, 1e-9 * torque_axle);
    EXPECT_NEAR(data.omega_held[a], 0, 1e-3);
    double accel = (data.omega_free[a] - data.omega_free_mid[a]) / (0.5 * t_end);
    EXPECT_NEAR(accel, torque_free / data.inertia[a], 0.01 * torque_free / data.inertia[a]);
}

TEST(ChSimpleDrivelineLock, LockedDifferentials) {
    const double t_end = 10;
    auto data = RunLockTest(-1, t_end);
    for (int a = 0; a < 2; a++)
        CheckLockedAxle(data, a, t_end);
}

TEST(ChSimpleDrivelineLock, LockedFrontDifferential) {
    // Lock only the differential of vehicle axle 0 (front): the rear axle keeps the open split
    const double t_end = 10;
    auto data = RunLockTest(0, t_end);
    const double torque_axle = 0.5 * T / ratio;
    CheckLockedAxle(data, 0, t_end);
    EXPECT_NEAR(data.torque_free[1], torque_axle / (1 + bias), 1e-9 * torque_axle);
    EXPECT_GT(data.omega_free[1], 5.0);
}
