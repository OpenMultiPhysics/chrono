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
// Test for the JSON reader of the SolidAxle suspension.
//
// The ChSolidAxle template requires a trackbar (Panhard rod). A specification without the "Trackbar" object must be
// rejected with an exception in all build types, instead of being read through a missing member (undefined behavior
// when assertions are disabled). A complete specification is read as given.
//
// =============================================================================

#include <stdexcept>

#include "gtest/gtest.h"

#include "chrono/input_output/ChUtilsJSON.h"

#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/wheeled_vehicle/suspension/SolidAxle.h"

using namespace chrono;
using namespace chrono::vehicle;

TEST(SolidAxle, TrackbarRequired) {
    rapidjson::Document d;
    ReadFileJSON(GetVehicleDataFile("generic/suspension/SolidAxle.json"), d);
    ASSERT_TRUE(d.IsObject());

    // Complete specification: trackbar data as in the file
    {
        SolidAxle axle(d);
        EXPECT_DOUBLE_EQ(axle.getTrackbarMass(), 5.0);
        EXPECT_DOUBLE_EQ(axle.getTrackbarRadius(), 0.006);
    }

    // Specification without trackbar
    d.RemoveMember("Trackbar");
    EXPECT_THROW(SolidAxle axle(d), std::runtime_error);
}
