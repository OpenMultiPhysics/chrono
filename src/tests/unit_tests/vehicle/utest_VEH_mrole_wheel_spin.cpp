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
// Test for the initial wheel angular velocities of the 4-axle mrole vehicle.
//
// mrole::SetInitWheelAngVel accepts one value per wheel (left and right of each axle, front to back), or 4 values
// (front-left, front-right, rear-left, rear-right) applied to both front and both rear axles. After initialization,
// each spindle must spin with its value (about the spindle y axis) and each axle shaft with the opposite value.
//
// =============================================================================

#include <vector>

#include "gtest/gtest.h"

#include "chrono_models/vehicle/mrole/mrole.h"

using namespace chrono;
using namespace chrono::vehicle;

static const double v0 = 10.0;  // initial forward speed (m/s)

// Initialize an mrole vehicle with the given wheel angular velocities and check the spin of all 8 wheels against the
// expected values (left and right of each axle, front to back).
static void CheckWheelSpin(const std::vector<double>& omega, const std::vector<double>& expected) {
    mrole::mrole_Full mrole;
    mrole.SetContactMethod(ChContactMethod::NSC);
    mrole.SetTireType(TireModelType::TMEASY);
    mrole.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.8), QUNIT));
    mrole.SetInitFwdVel(v0);
    mrole.SetInitWheelAngVel(omega);
    mrole.Initialize();

    auto& vehicle = mrole.GetVehicle();
    ASSERT_EQ(vehicle.GetAxles().size(), 4u);
    for (size_t a = 0; a < vehicle.GetAxles().size(); a++) {
        auto axle = vehicle.GetAxle((int)a);
        for (auto& wheel : axle->GetWheels()) {
            double w = expected[2 * a + (wheel->GetSide() == LEFT ? 0 : 1)];
            EXPECT_NEAR(wheel->GetSpindle()->GetAngVelLocal().y(), w, 1e-12 * w) << "axle " << a;
            EXPECT_NEAR(axle->m_suspension->GetAxleSpeed(wheel->GetSide()), -w, 1e-12 * w) << "axle " << a;
        }
    }
}

TEST(ChVehicleMrole, wheel_spin_per_axle) {
    // One value per wheel: each axle has its own spin (before, only the first 4 values were used)
    std::vector<double> omega = {17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5};
    CheckWheelSpin(omega, omega);
}

TEST(ChVehicleMrole, wheel_spin_front_rear) {
    // 4 values: front pair for axles 0 and 1, rear pair for axles 2 and 3
    std::vector<double> omega = {17.0, 17.5, 18.0, 18.5};
    CheckWheelSpin(omega, {17.0, 17.5, 17.0, 17.5, 18.0, 18.5, 18.0, 18.5});
}
