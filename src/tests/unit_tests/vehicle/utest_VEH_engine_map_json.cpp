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
// Test that the M113 simple-map engine specification files can be read.
//
// The M113 and M113_RS data sets use the same engine: maximum speed 3500 rpm and a full-throttle torque of 610 N m at
// 1000 rpm. The engine maps are given in rpm and converted to rad/s when the engine is created.
//
// =============================================================================

#include <string>

#include "gtest/gtest.h"

#include "chrono/utils/ChConstants.h"

#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/powertrain/EngineSimpleMap.h"

using namespace chrono;
using namespace chrono::vehicle;

TEST(EngineSimpleMap, M113DataFiles) {
    for (const std::string file : {"M113/powertrain/M113_EngineSimpleMap.json", "M113_RS/powertrain/M113_EngineSimpleMap.json"}) {
        std::shared_ptr<EngineSimpleMap> engine;
        ASSERT_NO_THROW(engine = chrono_types::make_shared<EngineSimpleMap>(GetVehicleDataFile(file))) << file;

        EXPECT_NEAR(engine->GetMaxEngineSpeed(), 3500 * CH_RPM_TO_RAD_S, 1e-9) << file;

        ChFunctionInterp map0;
        ChFunctionInterp mapF;
        engine->SetEngineTorqueMaps(map0, mapF);
        EXPECT_NEAR(mapF.GetVal(1000 * CH_RPM_TO_RAD_S), 610.0, 1e-9) << file;
    }
}
