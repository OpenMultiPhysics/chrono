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
// Unit test for the IMU sensors (accelerometer, gyroscope, magnetometer).
// Readings are compared with closed-form values. All IMU quantities must be
// expressed in the sensor frame, i.e. the parent body frame composed with the
// sensor offset pose:
//   accelerometer: f = R^T (a_P - g), with a_P the absolute acceleration of the sensor point
//   gyroscope:     w_s = R_off^T w_body (body angular velocity in body frame)
//   magnetometer:  B_s = R^T B (B fixed in the world frame)
// with R = R_body * R_off.
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChBody.h"

#include "chrono_sensor/ChDynamicsManager.h"
#include "chrono_sensor/sensors/ChIMUSensor.h"
#include "chrono_sensor/filters/ChFilterAccess.h"

using namespace chrono;
using namespace chrono::sensor;

static const double g_acc = 9.81;
static const double tol = 1e-10;

// Take one reading from an accelerometer attached to the given body, at the current body state.
static ChVector3d ReadAccelerometer(std::shared_ptr<ChBody> body, const ChFrame<>& offset) {
    auto sensor = chrono_types::make_shared<ChAccelerometerSensor>(body, 100.0f, offset, nullptr);
    sensor->PushFilter(chrono_types::make_shared<ChFilterAccelAccess>());
    ChDynamicsManager manager(body->GetSystem());
    manager.AssignSensor(sensor);
    manager.UpdateSensors();
    auto buffer = sensor->GetMostRecentBuffer<UserAccelBufferPtr>();
    EXPECT_TRUE(buffer && buffer->Buffer);
    return ChVector3d(buffer->Buffer[0].X, buffer->Buffer[0].Y, buffer->Buffer[0].Z);
}

// Take one reading from a gyroscope attached to the given body, at the current body state.
static ChVector3d ReadGyroscope(std::shared_ptr<ChBody> body, const ChFrame<>& offset) {
    auto sensor = chrono_types::make_shared<ChGyroscopeSensor>(body, 100.0f, offset, nullptr);
    sensor->PushFilter(chrono_types::make_shared<ChFilterGyroAccess>());
    ChDynamicsManager manager(body->GetSystem());
    manager.AssignSensor(sensor);
    manager.UpdateSensors();
    auto buffer = sensor->GetMostRecentBuffer<UserGyroBufferPtr>();
    EXPECT_TRUE(buffer && buffer->Buffer);
    return ChVector3d(buffer->Buffer[0].Roll, buffer->Buffer[0].Pitch, buffer->Buffer[0].Yaw);
}

// Take one reading from a magnetometer attached to the given body, at the current body state.
static ChVector3d ReadMagnetometer(std::shared_ptr<ChBody> body, const ChFrame<>& offset, const ChVector3d& gps_ref) {
    auto sensor = chrono_types::make_shared<ChMagnetometerSensor>(body, 100.0f, offset, nullptr, gps_ref);
    sensor->PushFilter(chrono_types::make_shared<ChFilterMagnetAccess>());
    ChDynamicsManager manager(body->GetSystem());
    manager.AssignSensor(sensor);
    manager.UpdateSensors();
    auto buffer = sensor->GetMostRecentBuffer<UserMagnetBufferPtr>();
    EXPECT_TRUE(buffer && buffer->Buffer);
    return ChVector3d(buffer->Buffer[0].X, buffer->Buffer[0].Y, buffer->Buffer[0].Z);
}

static void ExpectNear(const ChVector3d& actual, const ChVector3d& expected, double tolerance) {
    EXPECT_NEAR(actual.x(), expected.x(), tolerance);
    EXPECT_NEAR(actual.y(), expected.y(), tolerance);
    EXPECT_NEAR(actual.z(), expected.z(), tolerance);
}

// Body at rest: the accelerometer reads the reaction to gravity, R^T (-g).
TEST(ChIMUSensor, accelerometer_at_rest) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g_acc));
    auto body = chrono_types::make_shared<ChBody>();
    sys.AddBody(body);

    // level body: +g along the body up axis
    ExpectNear(ReadAccelerometer(body, ChFrame<>()), ChVector3d(0, 0, g_acc), tol);

    // body rolled by phi about x: R^T (0, 0, g) = (0, g sin(phi), g cos(phi))
    double phi = 0.6;
    body->SetRot(QuatFromAngleX(phi));
    ExpectNear(ReadAccelerometer(body, ChFrame<>()), ChVector3d(0, g_acc * std::sin(phi), g_acc * std::cos(phi)), tol);

    // same reading for a level body with the sensor rolled by phi
    body->SetRot(QUNIT);
    ExpectNear(ReadAccelerometer(body, ChFrame<>(VNULL, QuatFromAngleX(phi))), ChVector3d(0, g_acc * std::sin(phi), g_acc * std::cos(phi)), tol);
}

// Body spinning at constant rate w about the vertical axis, sensor at radius r on the body x axis:
// centripetal acceleration -w^2 r toward the axis plus the gravity reaction, in sensor axes.
TEST(ChIMUSensor, accelerometer_spinning) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g_acc));
    auto body = chrono_types::make_shared<ChBody>();
    sys.AddBody(body);

    double w = 3.0;
    double r = 0.5;
    body->SetRot(QuatFromAngleZ(0.7));  // arbitrary yaw angle
    body->SetAngVelLocal(ChVector3d(0, 0, w));
    body->SetAngAccLocal(VNULL);
    body->SetPosDt2(VNULL);

    // sensor axes aligned with the body: x points away from the axis
    ExpectNear(ReadAccelerometer(body, ChFrame<>(ChVector3d(r, 0, 0), QUNIT)), ChVector3d(-w * w * r, 0, g_acc), tol);

    // sensor rotated by 90 deg about z: the body x axis is the sensor -y axis
    ExpectNear(ReadAccelerometer(body, ChFrame<>(ChVector3d(r, 0, 0), QuatFromAngleZ(CH_PI_2))), ChVector3d(0, w * w * r, g_acc), tol);
}

// A body in free fall reads zero, whatever its orientation.
TEST(ChIMUSensor, accelerometer_free_fall) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g_acc));
    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(2.0);
    body->SetRot(QuatFromAngleAxis(0.8, ChVector3d(1, 2, 3).GetNormalized()));
    sys.AddBody(body);

    sys.DoStepDynamics(1e-3);

    ExpectNear(ReadAccelerometer(body, ChFrame<>()), VNULL, 1e-8);
    ExpectNear(ReadAccelerometer(body, ChFrame<>(VNULL, QuatFromAngleY(0.4))), VNULL, 1e-8);
}

// The gyroscope reads the body angular velocity in the sensor axes.
TEST(ChIMUSensor, gyroscope_offset_rotation) {
    ChSystemNSC sys;
    auto body = chrono_types::make_shared<ChBody>();
    sys.AddBody(body);

    double w = 2.5;
    body->SetRot(QuatFromAngleY(0.4));  // arbitrary orientation
    body->SetAngVelLocal(ChVector3d(0, 0, w));

    ExpectNear(ReadGyroscope(body, ChFrame<>()), ChVector3d(0, 0, w), tol);

    // sensor rotated by 90 deg about x: the body z axis is the sensor y axis
    ExpectNear(ReadGyroscope(body, ChFrame<>(VNULL, QuatFromAngleX(CH_PI_2))), ChVector3d(0, w, 0), tol);
}

// The magnetometer reads the (world-fixed) magnetic field in the sensor axes: rotating the body or the sensor
// by an angle psi about the vertical rotates the reading by -psi.
TEST(ChIMUSensor, magnetometer_rotation) {
    ChSystemNSC sys;
    auto body = chrono_types::make_shared<ChBody>();
    sys.AddBody(body);

    const ChVector3d gps_ref(-89.400, 43.073, 260.0);  // longitude, latitude, altitude
    ChVector3d m0 = ReadMagnetometer(body, ChFrame<>(), gps_ref);
    ASSERT_GT(std::hypot(m0.x(), m0.y()), 1e-3);  // horizontal component needed for a meaningful check

    double psi = 0.7;
    double c = std::cos(psi);
    double s = std::sin(psi);
    ChVector3d expected(c * m0.x() + s * m0.y(), -s * m0.x() + c * m0.y(), m0.z());

    ExpectNear(ReadMagnetometer(body, ChFrame<>(VNULL, QuatFromAngleZ(psi)), gps_ref), expected, 1e-12);

    body->SetRot(QuatFromAngleZ(psi));
    ExpectNear(ReadMagnetometer(body, ChFrame<>(), gps_ref), expected, 1e-12);
}
