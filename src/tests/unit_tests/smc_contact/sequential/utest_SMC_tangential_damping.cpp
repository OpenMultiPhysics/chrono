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
// Stability of the explicit tangential contact force of the default SMC force model at a large time step.
//
// With the one-step tangential displacement delta_t = v_t * dT, the tangential force kt * delta_t + gt * v_t is a viscous
// force with coefficient c_t = kt * dT + gt, evaluated at the start of the step. For a contact point with effective mass
// m_c, the explicit update multiplies v_t by (1 - c_t * dT / m_c) in each step, which diverges for c_t * dT / m_c > 2:
// the tangential velocity then oscillates in a limit cycle bounded by the Coulomb force and a rolling sphere never stops.
//
// A stiff sphere (E = 1e8 Pa, R = 0.5 m, m = 1 kg; m_c = 2/7 m for rolling) rolls on a plate with rolling friction
// mu_r = 0.05 m at dT = 1 ms (c_t * dT / m_c is about 5 for the Hertz and Hooke models). It must decelerate at
// a = 5/7 g mu_r / R, stop after the distance v0^2 / (2 a) = 0.7136 m and stay at rest.
//
// =============================================================================

#include "gtest/gtest.h"

#define SMC_SEQUENTIAL
#include "../utest_SMC.h"

static const double g = 9.81;
static const double radius = 0.5;
static const double mass = 1.0;
static const double time_step = 1e-3;

class TangentialDampingTest : public ::testing::TestWithParam<ChSystemSMC::ContactForceModel> {};

TEST_P(TangentialDampingTest, rolling_stops) {
    double mu_roll = 0.05;

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(1e8f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.3f);
    mat->SetRollingFriction((float)mu_roll);
    mat->SetRestitution(0.0f);

    ChSystemSMC sys;
    SetSimParameters(&sys, ChVector3d(0, -g, 0), GetParam());
    AddWall(&sys, mat, ChVector3d(8, 1, 8), 10.0, ChVector3d(0, -0.5, 0), ChVector3d(0, 0, 0), true);
    auto body = AddSphere(&sys, mat, radius, mass, ChVector3d(0, radius, 0), ChVector3d(0, 0, 0));

    auto advance = [&](double duration) {
        double t_end = sys.GetChTime() + duration;
        while (sys.GetChTime() < t_end - time_step / 2)
            sys.DoStepDynamics(time_step);
    };

    // Let the sphere settle on the plate, then start rolling without slipping along +X
    advance(0.5);
    double v0 = 1.0;
    double x0 = body->GetPos().x();
    body->SetPosDt(ChVector3d(v0, 0, 0));
    body->SetAngVelParent(ChVector3d(0, 0, -v0 / radius));

    double a = 5.0 / 7.0 * g * mu_roll / radius;  // deceleration
    double s = v0 * v0 / (2 * a);                 // stopping distance (0.7136 m, reached after 1.43 s)

    // The sphere stops after the distance s and stays at rest
    advance(2.0);
    double dist = body->GetPos().x() - x0;
    double x1 = body->GetPos().x();
    advance(0.5);
    double drift = (body->GetPos().x() - x1) / 0.5;

    std::cout << ForceModel_name(GetParam()) << "  stopping distance: " << dist << "  (" << s << ")  mean speed after the stop: " << drift
              << "  speed: " << body->GetPosDt().Length() << std::endl;

    ASSERT_NEAR(dist, s, 0.02 * s);
    ASSERT_LT(std::abs(drift), 5e-4);
    ASSERT_LT(body->GetPosDt().Length(), 2e-3);
}

INSTANTIATE_TEST_SUITE_P(ChronoSequential,
                         TangentialDampingTest,
                         ::testing::Values(ChSystemSMC::ContactForceModel::Hooke, ChSystemSMC::ContactForceModel::Hertz, ChSystemSMC::ContactForceModel::Flores));
