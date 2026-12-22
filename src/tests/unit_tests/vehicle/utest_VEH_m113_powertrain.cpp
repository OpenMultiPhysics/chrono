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
// Unit tests for M113 powertrain selection with EngineModelType::SIMPLE.
//
// When EngineModelType::SIMPLE is paired explicitly with
// TransmissionModelType::AUTOMATIC_SIMPLE_MAP, the M113 model must instantiate
// M113_AutomaticTransmissionSimpleMap (4 forward gears, upshift at 1500 rpm,
// downshift at 750 rpm) rather than forcing the single-gear
// M113_AutomaticTransmissionSimple. Keeping the default transmission type with
// EngineModelType::SIMPLE preserves the legacy single-gear pairing.
//
// =============================================================================

#include "gtest/gtest.h"

#include "chrono_models/vehicle/m113/M113.h"

using namespace chrono;
using namespace chrono::vehicle;

namespace {

constexpr double kRpmToRadS = CH_PI / 30.0;
constexpr double kGear1Ratio = 0.240;
constexpr double kGear2Ratio = 0.427;
constexpr double kUpshiftRadS = 1500.0 * kRpmToRadS;
constexpr double kDownshiftRadS = 750.0 * kRpmToRadS;
constexpr double kMaxTorque = 445.0;
constexpr double kMaxPower = 156000.0;

std::unique_ptr<m113::M113> MakeM113(EngineModelType engine_type, TransmissionModelType trans_type, bool set_trans) {
    auto model = std::make_unique<m113::M113>();
    model->SetContactMethod(ChContactMethod::NSC);
    model->SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 1.0), QUNIT));
    model->SetEngineType(engine_type);
    if (set_trans) {
        model->SetTransmissionType(trans_type);
    }
    model->Initialize();
    return model;
}

}  // namespace

TEST(M113Powertrain, SimpleEngineWithAutomaticSimpleMapShiftsAt1500Rpm) {
    auto model = MakeM113(EngineModelType::SIMPLE, TransmissionModelType::AUTOMATIC_SIMPLE_MAP, true);
    auto powertrain = model->GetVehicle().GetPowertrainAssembly();
    ASSERT_TRUE(powertrain);
    auto engine = powertrain->GetEngine();
    auto trans = powertrain->GetTransmission();
    ASSERT_TRUE(engine);
    ASSERT_TRUE(trans);

    EXPECT_EQ(engine->GetTemplateName(), "EngineSimple");
    EXPECT_EQ(trans->GetTemplateName(), "AutomaticTransmissionSimpleMap");
    ASSERT_EQ(trans->GetMaxGear(), 4);

    DriverInputs inputs;
    inputs.m_throttle = 1.0;

    // Below upshift speed in 1st gear: stays in gear 1.
    const double w_ds_low = kGear1Ratio * (1400.0 * kRpmToRadS);
    powertrain->Synchronize(0.0, inputs, w_ds_low);
    powertrain->Synchronize(0.001, inputs, w_ds_low);
    EXPECT_EQ(trans->GetCurrentGear(), 1);
    EXPECT_NEAR(engine->GetMotorSpeed(), w_ds_low / kGear1Ratio, 1e-12);
    EXPECT_NEAR(engine->GetOutputMotorshaftTorque(), kMaxTorque, 1e-12);
    EXPECT_NEAR(trans->GetOutputDriveshaftTorque(), kMaxTorque / kGear1Ratio, 1e-9);

    // Above 1500 rpm in 1st gear: upshifts to gear 2 on the next synchronization step.
    // ChPowertrainAssembly::Synchronize feeds the previous step's transmission output speed to the engine,
    // so the engine observes the post-shift motorshaft speed on the following synchronization step.
    const double w_ds_up = kGear1Ratio * (1.05 * kUpshiftRadS);
    powertrain->Synchronize(0.002, inputs, w_ds_up);
    EXPECT_EQ(trans->GetCurrentGear(), 1);
    powertrain->Synchronize(0.003, inputs, w_ds_up);
    EXPECT_EQ(trans->GetCurrentGear(), 2);
    EXPECT_NEAR(trans->GetOutputMotorshaftSpeed(), w_ds_up / kGear2Ratio, 1e-12);
    EXPECT_NEAR(trans->GetOutputDriveshaftTorque(), kMaxTorque / kGear2Ratio, 1e-9);
    powertrain->Synchronize(0.004, inputs, w_ds_up);
    EXPECT_EQ(trans->GetCurrentGear(), 2);
    EXPECT_NEAR(engine->GetMotorSpeed(), w_ds_up / kGear2Ratio, 1e-12);

    // Below 750 rpm in 2nd gear (starting from the in-band speed of ~885 rpm): downshifts back to gear 1.
    const double w_ds_down = kGear2Ratio * (0.95 * kDownshiftRadS);
    powertrain->Synchronize(0.005, inputs, w_ds_down);
    EXPECT_EQ(trans->GetCurrentGear(), 2);
    powertrain->Synchronize(0.006, inputs, w_ds_down);
    EXPECT_EQ(trans->GetCurrentGear(), 1);
    EXPECT_NEAR(trans->GetOutputMotorshaftSpeed(), w_ds_down / kGear1Ratio, 1e-12);
    powertrain->Synchronize(0.007, inputs, w_ds_down);
    EXPECT_EQ(trans->GetCurrentGear(), 1);
    EXPECT_NEAR(engine->GetMotorSpeed(), w_ds_down / kGear1Ratio, 1e-12);

    // High driveshaft speed that puts engine above critical speed (P_max / T_max): hyperbolic branch.
    // Two synchronizations propagate the new driveshaft speed from the transmission to the engine.
    const double w_eng_high = 400.0;
    trans->SetGear(4);
    const double w_ds_high = 0.962 * w_eng_high;
    powertrain->Synchronize(0.008, inputs, w_ds_high);
    powertrain->Synchronize(0.009, inputs, w_ds_high);
    EXPECT_EQ(trans->GetCurrentGear(), 4);
    EXPECT_NEAR(engine->GetMotorSpeed(), w_eng_high, 1e-12);
    EXPECT_NEAR(engine->GetOutputMotorshaftTorque(), kMaxPower / w_eng_high, 1e-9);
}

TEST(M113Powertrain, SimpleEngineWithDefaultTransmissionStaysSingleGear) {
    auto model = MakeM113(EngineModelType::SIMPLE, TransmissionModelType::AUTOMATIC_SHAFTS, false);
    auto powertrain = model->GetVehicle().GetPowertrainAssembly();
    ASSERT_TRUE(powertrain);
    auto engine = powertrain->GetEngine();
    auto trans = powertrain->GetTransmission();
    ASSERT_TRUE(engine);
    ASSERT_TRUE(trans);

    EXPECT_EQ(engine->GetTemplateName(), "EngineSimple");
    EXPECT_EQ(trans->GetTemplateName(), "AutomaticTransmissionSimpleMap");
    EXPECT_EQ(trans->GetMaxGear(), 1);
}
