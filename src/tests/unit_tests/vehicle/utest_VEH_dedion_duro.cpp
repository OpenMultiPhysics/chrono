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
// Unit test for ChDeDionAxle Watt linkage center pivot, mass, and inertia
// properties, and Duro_Vehicle 4WD driven axle indexing.
//
// =============================================================================

#include "gtest/gtest.h"

#include "chrono_vehicle/wheeled_vehicle/suspension/ChDeDionAxle.h"
#include "chrono_models/vehicle/duro/Duro.h"

using namespace chrono;
using namespace chrono::vehicle;

namespace {

class ZeroForce : public ChLinkTSDA::ForceFunctor {
  public:
    virtual double evaluate(double time, double rest_length, double length, double vel, const ChLinkTSDA& link) override { return 0.0; }
};

class TestDeDionAxle : public ChDeDionAxle {
  public:
    TestDeDionAxle()
        : ChDeDionAxle("test_dedion"),
          m_force(chrono_types::make_shared<ZeroForce>()),
          m_tube_inertia(1.2, 7.5, 9.8),
          m_spindle_inertia(0.1, 0.2, 0.1),
          m_watt_center_inertia(0.05, 0.06, 0.07),
          m_watt_side_inertia(0.02, 0.03, 0.04) {}

    std::shared_ptr<ChBody> GetWattCenterBody() const { return m_wattCenterLinkBody; }
    void InitInertia() {
        InitializeInertiaProperties();
        UpdateInertiaProperties();
    }

    static constexpr double kTubeMass = 80.0;
    static constexpr double kSpindleMass = 12.0;
    static constexpr double kWattCenterMass = 5.0;
    static constexpr double kWattSideMass = 3.0;
    static constexpr double kShaftInertiaScalar = 999.0;  // intentionally distinct from m_tube_inertia

    static ChVector3d WattCntLeft() { return ChVector3d(0.4, -0.2, 0.6); }
    static ChVector3d WattCntRight() { return ChVector3d(-0.2, 0.4, 0.2); }

  protected:
    virtual const ChVector3d getLocation(PointId which) override {
        switch (which) {
            case SHOCK_A:
                return ChVector3d(0.0, 0.6, 0.0);
            case SHOCK_C:
                return ChVector3d(0.0, 0.6, 0.5);
            case SPRING_A:
                return ChVector3d(0.0, 0.5, 0.0);
            case SPRING_C:
                return ChVector3d(0.0, 0.5, 0.5);
            case SPINDLE:
                return ChVector3d(0.0, 0.9, 0.0);
            case AXLE_C:
                return ChVector3d(0.6, 0.0, 0.0);
            case STABI_CON:
                return ChVector3d(0.0, 0.4, 0.0);
            case WATT_CNT_LE:
                return WattCntLeft();
            case WATT_CNT_RI:
                return WattCntRight();
            case WATT_LE_CH:
                return ChVector3d(0.1, 0.7, 0.6);
            case WATT_RI_CH:
                return ChVector3d(0.1, -0.7, 0.2);
            default:
                return ChVector3d(0, 0, 0);
        }
    }

    virtual const ChVector3d getAxleTubeCOM() const override { return ChVector3d(0, 0, 0); }
    virtual double getAxleTubeMass() const override { return kTubeMass; }
    virtual double getSpindleMass() const override { return kSpindleMass; }
    virtual double getWattCenterMass() const override { return kWattCenterMass; }
    virtual double getWattSideMass() const override { return kWattSideMass; }
    virtual double getAxleTubeRadius() const override { return 0.05; }
    virtual double getSpindleRadius() const override { return 0.1; }
    virtual double getSpindleWidth() const override { return 0.05; }
    virtual double getWattLinkRadius() const override { return 0.02; }
    virtual const ChVector3d& getAxleTubeInertia() const override { return m_tube_inertia; }
    virtual const ChVector3d& getSpindleInertia() const override { return m_spindle_inertia; }
    virtual const ChVector3d& getWattCenterInertia() const override { return m_watt_center_inertia; }
    virtual const ChVector3d& getWattSideInertia() const override { return m_watt_side_inertia; }
    virtual double getAxleInertia() const override { return kShaftInertiaScalar; }
    virtual double getSpringRestLength() const override { return 0.5; }
    virtual std::shared_ptr<ChLinkTSDA::ForceFunctor> getSpringForceFunctor() const override { return m_force; }
    virtual std::shared_ptr<ChLinkTSDA::ForceFunctor> getShockForceFunctor() const override { return m_force; }

  private:
    std::shared_ptr<ZeroForce> m_force;
    ChVector3d m_tube_inertia;
    ChVector3d m_spindle_inertia;
    ChVector3d m_watt_center_inertia;
    ChVector3d m_watt_side_inertia;
};

}  // namespace

TEST(DuroVehicleAndDeDionAxle, WattPivotMassInertiaAndFourWheelDrive) {
    duro::Duro duro;
    duro.SetContactMethod(ChContactMethod::NSC);
    duro.SetChassisFixed(true);
    duro.SetTireType(TireModelType::TMEASY);
    duro.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 1.0), QUNIT));
    duro.Initialize();

    // Verify 4WD driveline attaches to front (0) and rear (1) axles.
    auto driveline = duro.GetVehicle().GetDriveline();
    ASSERT_NE(driveline, nullptr);
    const auto& driven = driveline->GetDrivenAxleIndexes();
    ASSERT_EQ(driven.size(), 2u);
    EXPECT_EQ(driven[0], 0);
    EXPECT_EQ(driven[1], 1);

    // Construct a ChDeDionAxle with asymmetric Watt hardpoints and distinct tube/shaft inertias.
    auto susp = chrono_types::make_shared<TestDeDionAxle>();
    susp->Initialize(duro.GetVehicle().GetChassis(), nullptr, nullptr, ChVector3d(0, 0, 0), 0.0, 0.0);
    susp->InitInertia();

    // Watt center link must sit at the midpoint (WATT_CNT_LE + WATT_CNT_RI) / 2 in chassis frame.
    const ChVector3d expected_local = (TestDeDionAxle::WattCntLeft() + TestDeDionAxle::WattCntRight()) / 2.0;
    const ChVector3d expected_abs = duro.GetVehicle().GetChassis()->GetBody()->GetFrameRefToAbs().TransformPointLocalToParent(expected_local);
    const ChVector3d actual_center = susp->GetWattCenterBody()->GetPos();
    EXPECT_NEAR(actual_center.x(), expected_abs.x(), 1e-12);
    EXPECT_NEAR(actual_center.y(), expected_abs.y(), 1e-12);
    EXPECT_NEAR(actual_center.z(), expected_abs.z(), 1e-12);

    // Total suspension mass must count Watt center link once and each side link once.
    const double expected_mass = TestDeDionAxle::kTubeMass + TestDeDionAxle::kWattCenterMass + 2.0 * (TestDeDionAxle::kSpindleMass + TestDeDionAxle::kWattSideMass);
    EXPECT_NEAR(susp->GetMass(), expected_mass, 1e-12);

    // Composite inertia must use getAxleTubeInertia() vector rather than scalar getAxleInertia().
    const ChMatrix33<> inertia = susp->GetInertia();
    EXPECT_GT(inertia(0, 0), 0.0);
    EXPECT_GT(inertia(1, 1), 0.0);
    EXPECT_GT(inertia(2, 2), 0.0);
    EXPECT_LT(inertia(0, 0), TestDeDionAxle::kShaftInertiaScalar * 0.5);
    EXPECT_LT(inertia(1, 1), TestDeDionAxle::kShaftInertiaScalar * 0.5);
    EXPECT_LT(inertia(2, 2), TestDeDionAxle::kShaftInertiaScalar * 0.5);
}
