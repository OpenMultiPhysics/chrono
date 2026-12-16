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
// Test that handling tire models using the low-speed Dahl friction model
// (ChTMeasyTire, ChTMsimpleTire, ChPac02Tire, ChPac89Tire) integrate their
// bristle states over the step passed to Advance(step) rather than ignoring it
// in favor of m_stepsize.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/physics/ChSystemNSC.h"
#include "chrono_vehicle/terrain/FlatTerrain.h"
#include "chrono_vehicle/wheeled_vehicle/ChSpindle.h"
#include "chrono_vehicle/wheeled_vehicle/ChWheel.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChPac02Tire.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChPac89Tire.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChTMeasyTire.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChTMsimpleTire.h"

using namespace chrono;
using namespace chrono::vehicle;

namespace {

class TestWheel : public ChWheel {
  public:
    TestWheel() : ChWheel("test_wheel"), m_inertia(1.0, 2.0, 1.0) {}
    virtual double GetWheelMass() const override { return 10.0; }
    virtual const ChVector3d& GetWheelInertia() const override { return m_inertia; }

  private:
    ChVector3d m_inertia;
};

class TestTMeasyTire : public ChTMeasyTire {
  public:
    TestTMeasyTire() : ChTMeasyTire("test_tmeasy") {}
    virtual double GetTireMass() const override { return 20.0; }
    virtual ChVector3d GetTireInertia() const override { return ChVector3d(1.0, 2.0, 1.0); }
    virtual void SetTMeasyParams() override {
        GuessPassCar70Par(5000.0, 0.215, 0.70, 0.40);
        SetFrictionCoefficient(0.5);
    }
    ChVector2d GetBristleStates() const {
        ChVector2d states;
        GetInternalStates(states);
        return states;
    }
    double GetSigma0() const { return m_par.sigma0; }
    double GetSigma1() const { return m_par.sigma1; }
    double GetUnloadedRadius() const { return m_unloaded_radius; }
};

class TestTMsimpleTire : public ChTMsimpleTire {
  public:
    TestTMsimpleTire() : ChTMsimpleTire("test_tmsimple") {}
    virtual double GetTireMass() const override { return 20.0; }
    virtual ChVector3d GetTireInertia() const override { return ChVector3d(1.0, 2.0, 1.0); }
    virtual void SetTMsimpleParams() override {
        GuessPassCar70Par(5000.0, 0.215, 0.70, 0.40);
        SetFrictionCoefficient(0.5);
    }
    ChVector2d GetBristleStates() const {
        ChVector2d states;
        GetInternalStates(states);
        return states;
    }
    double GetSigma0() const { return m_par.sigma0; }
    double GetSigma1() const { return m_par.sigma1; }
    double GetUnloadedRadius() const { return m_unloaded_radius; }
};

class TestPac02Tire : public ChPac02Tire {
  public:
    TestPac02Tire() : ChPac02Tire("test_pac02") {}
    virtual double GetTireMass() const override { return 20.0; }
    virtual ChVector3d GetTireInertia() const override { return ChVector3d(1.0, 2.0, 1.0); }
    virtual void SetMFParams() override {
        m_mu0 = 0.5;
        m_use_mode = 3;
        m_measured_side = LEFT;
        m_par.UNLOADED_RADIUS = 0.35;
        m_par.WIDTH = 0.215;
        m_par.FNOMIN = 4000.0;
        m_par.QFZ1 = 30.0;
        m_par.VERTICAL_DAMPING = 100.0;
        m_par.PCX1 = 1.6;
        m_par.PDX1 = 1.0;
        m_par.PKX1 = 20.0;
        m_par.PCY1 = 1.3;
        m_par.PDY1 = 1.0;
        m_par.PKY1 = 15.0;
        m_par.PKY2 = 1.5;
        m_par.QCZ1 = 1.1;
        m_par.QBZ1 = 5.0;
        m_par.QDZ1 = 0.1;
    }
    ChVector2d GetBristleStates() const {
        ChVector2d states;
        GetInternalStates(states);
        return states;
    }
    double GetSigma0() const { return m_par.sigma0; }
    double GetSigma1() const { return m_par.sigma1; }
    double GetUnloadedRadius() const { return m_par.UNLOADED_RADIUS; }
};

class TestPac89Tire : public ChPac89Tire {
  public:
    TestPac89Tire() : ChPac89Tire("test_pac89") {}
    virtual double GetTireMass() const override { return 20.0; }
    virtual ChVector3d GetTireInertia() const override { return ChVector3d(1.0, 2.0, 1.0); }
    virtual double GetNormalStiffnessForce(double depth) const override { return 300000.0 * depth; }
    virtual double GetNormalDampingForce(double depth, double velocity) const override { return 100.0 * velocity; }
    virtual void SetPac89Params() override {
        m_mu0 = 0.5;
        m_unloaded_radius = 0.35;
        m_width = 0.215;
        m_rolling_resistance = 0.01;
        m_lateral_stiffness = 200000.0;
        m_measured_side = LEFT;

        m_PacCoeff.A0 = 1.5;
        m_PacCoeff.A2 = 800.0;
        m_PacCoeff.A3 = 2000.0;
        m_PacCoeff.A4 = 50.0;
        m_PacCoeff.B0 = 1.5;
        m_PacCoeff.B2 = 1000.0;
        m_PacCoeff.B4 = 200.0;
        m_PacCoeff.C0 = 2.3;
        m_PacCoeff.C2 = 3.0;
        m_PacCoeff.C4 = -1.0;
    }
    ChVector2d GetBristleStates() const {
        ChVector2d states;
        GetInternalStates(states);
        return states;
    }
    double GetSigma0() const { return m_PacCoeff.sigma0; }
    double GetSigma1() const { return m_PacCoeff.sigma1; }
    double GetUnloadedRadius() const { return m_unloaded_radius; }
};

// Analytic Dahl bristle state z(T) and force F(T) for constant slip velocity v and friction limit fc, starting from z(0) = 0.
void AnalyticDahl(double v, double fc, double sigma0, double sigma1, double T, double& z_exact, double& F_exact) {
    if (v == 0.0 || fc <= 0.0) {
        z_exact = 0.0;
        F_exact = 0.0;
        return;
    }
    double alpha = sigma0 * std::abs(v) / fc;
    double sgn = (v > 0.0) ? 1.0 : -1.0;
    z_exact = (fc / sigma0) * sgn * (1.0 - std::exp(-alpha * T));
    double z_dot = v - alpha * z_exact;
    F_exact = -(sigma0 * z_exact + sigma1 * z_dot);
}

template <typename TireT>
void RunStepsizeConvergenceTest(bool sae_lateral_sign, double rel_tol) {
    const double T = 0.02;
    const double vx = 0.02;
    const double vy = 0.01;
    const double depth = 0.015;
    const std::vector<double> steps = {1e-4, 5e-4, 1e-3, 2e-3, 2.5e-3};

    double brx_1ms = 0.0;
    double fx_1ms = 0.0;

    for (double step : steps) {
        ChSystemNSC sys;
        auto spindle = chrono_types::make_shared<ChSpindle>();
        spindle->SetMass(10.0);
        spindle->SetInertiaXX(ChVector3d(1.0, 1.0, 1.0));
        sys.AddBody(spindle);

        auto tire = chrono_types::make_shared<TireT>();
        auto wheel = chrono_types::make_shared<TestWheel>();
        wheel->Initialize(nullptr, spindle, LEFT);
        wheel->SetTire(tire);
        std::static_pointer_cast<ChTire>(tire)->Initialize(wheel);

        // Leave tire->GetStepsize() at its default (1 ms) so larger steps exercise sub-stepping.
        ASSERT_DOUBLE_EQ(tire->GetStepsize(), 1e-3);

        spindle->SetPos(ChVector3d(0.0, 0.0, tire->GetUnloadedRadius() - depth));
        spindle->SetPosDt(ChVector3d(vx, vy, 0.0));
        spindle->SetAngVelLocal(ChVector3d(0.0, 0.0, 0.0));

        FlatTerrain terrain(0.0, 0.5f);
        auto base_tire = std::static_pointer_cast<ChTire>(tire);

        const int num_steps = static_cast<int>(std::llround(T / step));
        ASSERT_NEAR(num_steps * step, T, 1e-12);

        for (int i = 0; i < num_steps; ++i) {
            base_tire->Synchronize(i * step, terrain);
            base_tire->Advance(step);
        }

        const double fz = tire->ReportTireContactData().normal_force;
        ASSERT_GT(fz, 1000.0);

        double brx_exact = 0.0, bry_exact = 0.0, fx_exact = 0.0, fy_exact = 0.0;
        AnalyticDahl(vx, fz, tire->GetSigma0(), tire->GetSigma1(), T, brx_exact, fx_exact);
        AnalyticDahl(vy, fz, tire->GetSigma0(), tire->GetSigma1(), T, bry_exact, fy_exact);
        const double expected_bry = sae_lateral_sign ? -bry_exact : bry_exact;

        const ChVector2d states = tire->GetBristleStates();
        ChCoordsys<> frame;
        const TerrainForce local = tire->ReportTireForceLocal(&terrain, frame);

        EXPECT_NEAR(states[0], brx_exact, rel_tol * std::abs(brx_exact)) << "step = " << step;
        EXPECT_NEAR(states[1], expected_bry, rel_tol * std::abs(expected_bry)) << "step = " << step;
        EXPECT_NEAR(local.force.x(), fx_exact, rel_tol * std::abs(fx_exact)) << "step = " << step;
        EXPECT_NEAR(local.force.y(), fy_exact, rel_tol * std::abs(fy_exact)) << "step = " << step;

        if (std::abs(step - 1e-3) < 1e-12) {
            brx_1ms = states[0];
            fx_1ms = local.force.x();
        } else if (std::abs(step - 2e-3) < 1e-12) {
            // Two 1 ms sub-steps in a 2 ms step must reproduce two 1 ms steps.
            EXPECT_NEAR(states[0], brx_1ms, 1e-13);
            EXPECT_NEAR(local.force.x(), fx_1ms, 1e-13);
        }
    }
}

}  // namespace

TEST(TireDahlStepsize, TMeasyConvergence) {
    RunStepsizeConvergenceTest<TestTMeasyTire>(false, 1e-5);
}

TEST(TireDahlStepsize, TMsimpleConvergence) {
    RunStepsizeConvergenceTest<TestTMsimpleTire>(false, 1e-5);
}

TEST(TireDahlStepsize, Pac02Convergence) {
    RunStepsizeConvergenceTest<TestPac02Tire>(true, 1e-5);
}

TEST(TireDahlStepsize, Pac89Convergence) {
    RunStepsizeConvergenceTest<TestPac89Tire>(true, 1e-3);
}

TEST(TireDahlStepsize, ZeroAndNegativeStep) {
    ChSystemNSC sys;
    auto spindle = chrono_types::make_shared<ChSpindle>();
    spindle->SetMass(10.0);
    spindle->SetInertiaXX(ChVector3d(1.0, 1.0, 1.0));
    sys.AddBody(spindle);

    auto tire = chrono_types::make_shared<TestTMeasyTire>();
    auto wheel = chrono_types::make_shared<TestWheel>();
    wheel->Initialize(nullptr, spindle, LEFT);
    wheel->SetTire(tire);
    auto base_tire = std::static_pointer_cast<ChTire>(tire);
    base_tire->Initialize(wheel);

    spindle->SetPos(ChVector3d(0.0, 0.0, tire->GetUnloadedRadius() - 0.015));
    spindle->SetPosDt(ChVector3d(0.02, 0.0, 0.0));
    FlatTerrain terrain(0.0, 0.5f);

    base_tire->Synchronize(0.0, terrain);
    base_tire->Advance(1e-3);
    const ChVector2d states_before = tire->GetBristleStates();
    ChCoordsys<> frame;
    const TerrainForce force_before = tire->ReportTireForceLocal(&terrain, frame);

    base_tire->Advance(0.0);
    EXPECT_DOUBLE_EQ(tire->GetBristleStates()[0], states_before[0]);
    EXPECT_DOUBLE_EQ(tire->GetBristleStates()[1], states_before[1]);
    EXPECT_DOUBLE_EQ(tire->ReportTireForceLocal(&terrain, frame).force.x(), force_before.force.x());

    base_tire->Advance(-1e-3);
    EXPECT_DOUBLE_EQ(tire->GetBristleStates()[0], states_before[0]);
    EXPECT_DOUBLE_EQ(tire->GetBristleStates()[1], states_before[1]);
    EXPECT_DOUBLE_EQ(tire->ReportTireForceLocal(&terrain, frame).force.x(), force_before.force.x());
}
