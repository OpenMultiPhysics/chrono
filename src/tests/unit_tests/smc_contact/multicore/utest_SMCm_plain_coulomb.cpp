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
// Multicore unit tests for PlainCoulomb static and kinetic friction on an
// incline:
// - below the critical slope (tan(theta) = 0.9 * mu), both OneStep and
//   MultiStep tangential displacement modes hold speed < 1e-3 m/s at dt = 2e-4 s;
// - above the critical slope (theta > atan(mu)), the block accelerates at
//   g * (sin(theta) - mu * cos(theta)).
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/utils/ChConstants.h"

#define SMC_MULTICORE
#include "../utest_SMC.h"

namespace {

std::shared_ptr<ChBody> SetupMulticoreIncline(ChSystemMulticoreSMC& sys, double theta, double mu, ChSystemSMC::TangentialDisplacementModel tmodel) {
    const double g = 9.81;
    SetSimParameters(&sys, ChVector3d(g * std::sin(theta), 0, -g * std::cos(theta)), ChSystemSMC::ContactForceModel::PlainCoulomb, tmodel);
    sys.SetNumThreads(2);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e7f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction((float)mu);
    mat->SetRestitution(0.0f);

    AddWall(&sys, mat, ChVector3d(80, 6, 0.2), 100.0, ChVector3d(30, 0, -0.1), VNULL, true);
    return AddWall(&sys, mat, ChVector3d(0.2, 0.2, 0.2), 2.0, ChVector3d(0, 0, 0.1), VNULL, false);
}

}  // namespace

TEST(MulticorePlainCoulombIncline, sticks_below_critical_slope_onestep) {
    const double mu = 0.3;
    const double theta = std::atan(0.9 * mu);
    const double dt = 2e-4;

    ChSystemMulticoreSMC sys;
    auto block = SetupMulticoreIncline(sys, theta, mu, ChSystemSMC::TangentialDisplacementModel::OneStep);

    while (sys.GetChTime() < 2.0 - dt / 2)
        sys.DoStepDynamics(dt);

    EXPECT_LT(std::abs(block->GetPosDt().x()), 1e-3);
    EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3);
}

TEST(MulticorePlainCoulombIncline, sticks_below_critical_slope_multistep) {
    const double mu = 0.3;
    const double theta = std::atan(0.9 * mu);
    const double dt = 2e-4;

    ChSystemMulticoreSMC sys;
    auto block = SetupMulticoreIncline(sys, theta, mu, ChSystemSMC::TangentialDisplacementModel::MultiStep);

    while (sys.GetChTime() < 2.0 - dt / 2)
        sys.DoStepDynamics(dt);

    EXPECT_LT(std::abs(block->GetPosDt().x()), 1e-3);
    EXPECT_NEAR(block->GetPos().z(), 0.1, 2e-3);
}

TEST(MulticorePlainCoulombIncline, slides_above_critical_slope) {
    const double g = 9.81;
    const double mu = 0.3;
    const double theta = 30.0 * CH_DEG_TO_RAD;
    const double dt = 2e-4;

    ChSystemMulticoreSMC sys;
    auto block = SetupMulticoreIncline(sys, theta, mu, ChSystemSMC::TangentialDisplacementModel::OneStep);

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
