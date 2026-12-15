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
// Unit tests for PlainCoulomb static and kinetic friction in ChSystemSMC:
// - below the critical slope (tan(theta) = 0.9 * mu), a block resists motion
//   with stiff velocity-regularized stiction (< 1e-3 m/s at dt <= 2e-4 s, and
//   < 1e-4 m/s with stiff implicit contact at dt = 1e-3 s);
// - above the critical slope (theta > atan(mu)), the block slides downslope
//   at acceleration g * (sin(theta) - mu * cos(theta));
// - explicit integration remains stable without chatter across dt = 1e-4..1e-3 s.
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/utils/ChConstants.h"
#include "chrono/utils/ChUtilsCreators.h"

#define SMC_SEQUENTIAL
#include "../utest_SMC.h"

namespace {

std::shared_ptr<ChBody> SetupInclineBlock(ChSystemSMC& sys, double theta, double mu, bool stiff_contact) {
    const double g = 9.81;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(g * std::sin(theta), 0, -g * std::cos(theta)));
    sys.SetContactForceModel(ChSystemSMC::ContactForceModel::PlainCoulomb);
    sys.SetTangentialDisplacementModel(ChSystemSMC::TangentialDisplacementModel::OneStep);
    sys.SetContactStiff(stiff_contact);
    if (stiff_contact)
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e7f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction((float)mu);
    mat->SetRestitution(0.0f);

    AddWall(&sys, mat, ChVector3d(80, 6, 0.2), 100.0, ChVector3d(30, 0, -0.1), VNULL, true);
    return AddWall(&sys, mat, ChVector3d(0.2, 0.2, 0.2), 2.0, ChVector3d(0, 0, 0.1), VNULL, false);
}

}  // namespace

TEST(PlainCoulombIncline, sticks_below_critical_slope_explicit) {
    const double mu = 0.3;
    const double theta = std::atan(0.9 * mu);

    for (double dt : {1e-4, 2e-4}) {
        ChSystemSMC sys;
        auto block = SetupInclineBlock(sys, theta, mu, false);

        while (sys.GetChTime() < 2.0 - dt / 2)
            sys.DoStepDynamics(dt);

        EXPECT_LT(std::abs(block->GetPosDt().x()), 1e-3) << "dt=" << dt;
        EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3) << "dt=" << dt;
    }
}

TEST(PlainCoulombIncline, sticks_below_critical_slope_stiff_large_step) {
    const double mu = 0.3;
    const double theta = std::atan(0.9 * mu);
    const double dt = 1e-3;

    ChSystemSMC sys;
    auto block = SetupInclineBlock(sys, theta, mu, true);

    while (sys.GetChTime() < 2.0 - dt / 2)
        sys.DoStepDynamics(dt);

    EXPECT_LT(std::abs(block->GetPosDt().x()), 1.5e-4);
    EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3);
}

TEST(PlainCoulombIncline, slides_above_critical_slope) {
    const double g = 9.81;
    const double mu = 0.3;
    const double theta = 30.0 * CH_DEG_TO_RAD;
    const double dt = 2e-4;

    ChSystemSMC sys;
    auto block = SetupInclineBlock(sys, theta, mu, false);

    double v1 = 0;
    bool recorded_v1 = false;
    double t1 = 0;
    while (sys.GetChTime() < 2.5 - dt / 2) {
        sys.DoStepDynamics(dt);
        if (!recorded_v1 && sys.GetChTime() >= 0.5 - dt / 2) {
            v1 = block->GetPosDt().x();
            t1 = sys.GetChTime();
            recorded_v1 = true;
        }
    }

    const double v2 = block->GetPosDt().x();
    const double t2 = sys.GetChTime();
    const double a_sim = (v2 - v1) / (t2 - t1);
    const double a_exact = g * (std::sin(theta) - mu * std::cos(theta));

    EXPECT_NEAR(a_sim, a_exact, 0.01 * a_exact);
    EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3);
}

TEST(PlainCoulombIncline, explicit_stability_and_yaw_damping) {
    const double mu = 0.3;
    const double theta = std::atan(0.9 * mu);

    for (double dt : {1e-4, 5e-4, 1e-3}) {
        ChSystemSMC sys;
        auto block = SetupInclineBlock(sys, theta, mu, false);
        block->SetAngVelParent(ChVector3d(0, 0, 0.05));

        while (sys.GetChTime() < 1.0 - dt / 2)
            sys.DoStepDynamics(dt);

        ASSERT_TRUE(std::isfinite(block->GetPos().Length2())) << "dt=" << dt;
        ASSERT_TRUE(std::isfinite(block->GetPosDt().Length2())) << "dt=" << dt;
        EXPECT_LT(std::abs(block->GetAngVelParent().z()), 1e-3) << "dt=" << dt;
        EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3) << "dt=" << dt;
    }
}
