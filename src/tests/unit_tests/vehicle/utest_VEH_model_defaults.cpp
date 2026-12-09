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
// Tests for the engine, transmission and tire selection of the vehicle models in chrono_models:
// - with their default settings, all models initialize with an engine, a transmission and (wheeled vehicles) a tire
//   on every wheel
// - a requested engine or transmission type that a model does not provide is replaced by the model's default
//   template (simple-map engine and automatic simple-map transmission, or the shafts templates for models that only
//   provide those), instead of leaving the vehicle without a powertrain
// - a requested tire type that a model does not provide is replaced by its TMeasy tire, instead of leaving the wheels
//   without tires
//
// =============================================================================

#include <string>

#include "gtest/gtest.h"

#include "chrono_models/vehicle/duro/Duro.h"
#include "chrono_models/vehicle/feda/FEDA.h"
#include "chrono_models/vehicle/gator/Gator.h"
#include "chrono_models/vehicle/gclass/G500.h"
#include "chrono_models/vehicle/hmmwv/HMMWV.h"
#include "chrono_models/vehicle/kraz/Kraz.h"
#include "chrono_models/vehicle/m113/M113.h"
#include "chrono_models/vehicle/man/MAN_10t.h"
#include "chrono_models/vehicle/man/MAN_5t.h"
#include "chrono_models/vehicle/man/MAN_7t.h"
#include "chrono_models/vehicle/marder/Marder.h"
#include "chrono_models/vehicle/mrole/mrole.h"
#include "chrono_models/vehicle/mtv/LMTV.h"
#include "chrono_models/vehicle/mtv/MTV.h"
#include "chrono_models/vehicle/uaz/UAZBUS.h"
#include "chrono_models/vehicle/uaz/UAZBUS_SAE.h"
#include "chrono_models/vehicle/unimog/U401.h"

using namespace chrono;
using namespace chrono::vehicle;

// Check that the vehicle has a powertrain with an engine and a transmission of the given templates (if not empty).
static void CheckPowertrain(ChVehicle& vehicle, const std::string& engine = "", const std::string& transmission = "") {
    auto powertrain = vehicle.GetPowertrainAssembly();
    ASSERT_TRUE(powertrain) << vehicle.GetName();
    ASSERT_TRUE(powertrain->GetEngine()) << vehicle.GetName();
    ASSERT_TRUE(powertrain->GetTransmission()) << vehicle.GetName();
    if (!engine.empty())
        EXPECT_EQ(powertrain->GetEngine()->GetTemplateName(), engine) << vehicle.GetName();
    if (!transmission.empty())
        EXPECT_EQ(powertrain->GetTransmission()->GetTemplateName(), transmission) << vehicle.GetName();
}

// Check that every wheel of the vehicle has a tire of the given template (if not empty).
static void CheckTires(ChWheeledVehicle& vehicle, const std::string& tire = "") {
    int num_wheels = 0;
    for (auto& axle : vehicle.GetAxles()) {
        for (auto& wheel : axle->GetWheels()) {
            num_wheels++;
            ASSERT_TRUE(wheel->GetTire()) << vehicle.GetName();
            if (!tire.empty())
                EXPECT_EQ(wheel->GetTire()->GetTemplateName(), tire) << vehicle.GetName();
        }
    }
    EXPECT_GT(num_wheels, 0) << vehicle.GetName();
}

// Common settings for all models.
template <typename M>
static void SetCommonOptions(M& model, double height = 1.0) {
    model.SetContactMethod(ChContactMethod::NSC);
    model.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, height), QUNIT));
}

// -----------------------------------------------------------------------------
// Default settings
// -----------------------------------------------------------------------------

// Wheeled vehicle models with default engine, transmission and tire types.
template <typename M>
static void TestDefaults() {
    M model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetVehicle());
    CheckTires(model.GetVehicle());
}

TEST(ChVehicleModelDefaults, Duro) {
    // Default engine and transmission types (simple-map) are not provided: the shafts templates are used
    duro::Duro model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetVehicle(), "EngineShafts", "AutomaticTransmissionShafts");
    CheckTires(model.GetVehicle());
}

TEST(ChVehicleModelDefaults, FEDA) {
    TestDefaults<feda::FEDA>();
}
TEST(ChVehicleModelDefaults, G500) {
    TestDefaults<gclass::G500>();
}
TEST(ChVehicleModelDefaults, HMMWV) {
    TestDefaults<hmmwv::HMMWV_Full>();
}
TEST(ChVehicleModelDefaults, MAN_5t) {
    TestDefaults<man::MAN_5t>();
}
TEST(ChVehicleModelDefaults, MAN_7t) {
    TestDefaults<man::MAN_7t>();
}
TEST(ChVehicleModelDefaults, MAN_10t) {
    TestDefaults<man::MAN_10t>();
}
TEST(ChVehicleModelDefaults, mrole) {
    TestDefaults<mrole::mrole_Full>();
}
TEST(ChVehicleModelDefaults, LMTV) {
    TestDefaults<fmtv::LMTV>();
}
TEST(ChVehicleModelDefaults, MTV) {
    TestDefaults<fmtv::MTV>();
}
TEST(ChVehicleModelDefaults, UAZBUS) {
    TestDefaults<uaz::UAZBUS>();
}
TEST(ChVehicleModelDefaults, UAZBUS_SAE) {
    TestDefaults<uaz::UAZBUS_SAE>();
}
TEST(ChVehicleModelDefaults, U401) {
    TestDefaults<unimog::U401>();
}

TEST(ChVehicleModelDefaults, Gator) {
    gator::Gator model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetVehicle());
    CheckTires(model.GetVehicle());
}

TEST(ChVehicleModelDefaults, Kraz) {
    kraz::Kraz model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetTractor());
    CheckTires(model.GetTractor());
}

TEST(ChVehicleModelDefaults, M113) {
    m113::M113 model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetVehicle());
}

TEST(ChVehicleModelDefaults, Marder) {
    marder::Marder model;
    SetCommonOptions(model);
    model.Initialize();
    CheckPowertrain(model.GetVehicle());
}

// -----------------------------------------------------------------------------
// Engine and transmission types not provided by a model
// -----------------------------------------------------------------------------

// The model provides neither the shafts engine nor the requested transmission: simple-map templates are used.
template <typename M>
static void TestPowertrainFallback(TransmissionModelType transmission) {
    M model;
    SetCommonOptions(model);
    model.SetEngineType(EngineModelType::SHAFTS);
    model.SetTransmissionType(transmission);
    model.Initialize();
    CheckPowertrain(model.GetVehicle(), "EngineSimpleMap", "AutomaticTransmissionSimpleMap");
}

TEST(ChVehicleModelFallback, FEDA) {
    TestPowertrainFallback<feda::FEDA>(TransmissionModelType::MANUAL_SHAFTS);
}
TEST(ChVehicleModelFallback, G500) {
    TestPowertrainFallback<gclass::G500>(TransmissionModelType::AUTOMATIC_SHAFTS);
}
TEST(ChVehicleModelFallback, MAN_5t) {
    TestPowertrainFallback<man::MAN_5t>(TransmissionModelType::AUTOMATIC_SHAFTS);
}
TEST(ChVehicleModelFallback, MAN_7t) {
    TestPowertrainFallback<man::MAN_7t>(TransmissionModelType::AUTOMATIC_SHAFTS);
}
TEST(ChVehicleModelFallback, MAN_10t) {
    TestPowertrainFallback<man::MAN_10t>(TransmissionModelType::AUTOMATIC_SHAFTS);
}
TEST(ChVehicleModelFallback, UAZBUS) {
    TestPowertrainFallback<uaz::UAZBUS>(TransmissionModelType::AUTOMATIC_SHAFTS);
}
TEST(ChVehicleModelFallback, U401) {
    TestPowertrainFallback<unimog::U401>(TransmissionModelType::AUTOMATIC_SHAFTS);
}

TEST(ChVehicleModelFallback, HMMWV_transmission) {
    // The HMMWV provides the shafts engine but no manual transmission
    hmmwv::HMMWV_Full model;
    SetCommonOptions(model);
    model.SetEngineType(EngineModelType::SHAFTS);
    model.SetTransmissionType(TransmissionModelType::MANUAL_SHAFTS);
    model.Initialize();
    CheckPowertrain(model.GetVehicle(), "EngineShafts", "AutomaticTransmissionSimpleMap");
}

TEST(ChVehicleModelFallback, MTV_transmission) {
    fmtv::MTV model;
    SetCommonOptions(model);
    model.SetTransmissionType(TransmissionModelType::AUTOMATIC_SIMPLE_CVT);
    model.Initialize();
    CheckPowertrain(model.GetVehicle(), "", "AutomaticTransmissionSimpleMap");
}

TEST(ChVehicleModelFallback, M113_transmission) {
    m113::M113 model;
    SetCommonOptions(model);
    model.SetTransmissionType(TransmissionModelType::MANUAL_SHAFTS);
    model.Initialize();
    CheckPowertrain(model.GetVehicle(), "", "AutomaticTransmissionSimpleMap");
}

// -----------------------------------------------------------------------------
// Tire types not provided by a model
// -----------------------------------------------------------------------------

template <typename M>
static void TestTireFallback(TireModelType tire) {
    M model;
    SetCommonOptions(model);
    model.SetTireType(tire);
    model.Initialize();
    CheckTires(model.GetVehicle(), "TMeasyTire");
}

TEST(ChVehicleModelFallback, MAN_5t_tire) {
    TestTireFallback<man::MAN_5t>(TireModelType::FIALA);
}
TEST(ChVehicleModelFallback, MAN_10t_tire) {
    TestTireFallback<man::MAN_10t>(TireModelType::FIALA);
}
TEST(ChVehicleModelFallback, mrole_tire) {
    TestTireFallback<mrole::mrole_Full>(TireModelType::TMSIMPLE);
}
TEST(ChVehicleModelFallback, LMTV_tire) {
    TestTireFallback<fmtv::LMTV>(TireModelType::PAC02);
}
TEST(ChVehicleModelFallback, MTV_tire) {
    TestTireFallback<fmtv::MTV>(TireModelType::PAC02);
}
TEST(ChVehicleModelFallback, Gator_tire) {
    TestTireFallback<gator::Gator>(TireModelType::PAC02);
}
