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
// Rolling and spinning spheres with stiff SMC contact (contact force Jacobians in the implicit integration).
// - A sphere (radius R, mass m, I = 2/5 m R^2) rolling without slipping on a plate under a constant torque T opposing
//   its rotation decelerates at a = T R / (I + m R^2). The speed after 1 s must match with explicit and stiff contact.
// - Two free spheres pressed together without gravity and without sliding friction, spinning relative to each other
//   about the contact normal and rolling on each other, must stay in contact on the line of their centers, and their
//   relative spin must slow down at mu_s * Fn * (1 / I1 + 1 / I2) (spinning friction coefficient mu_s, a length).
//
// =============================================================================

#include "gtest/gtest.h"

#include "chrono/solver/ChDirectSolverLS.h"

#define SMC_SEQUENTIAL
#include "../utest_SMC.h"

// Explicit contact with the linearized implicit Euler integrator; stiff contact with a direct solver and the implicit
// Euler integrator, whose Newton iteration evaluates the contact forces at each iterate.
static void SetStiff(ChSystemSMC& sys, bool stiff) {
    sys.SetContactStiff(stiff);
    if (stiff) {
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
        sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
    } else {
        sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    }
}

class StiffRollingTest : public ::testing::TestWithParam<bool> {};

TEST_P(StiffRollingTest, rolling_under_torque) {
    bool stiff = GetParam();
    double g = 9.81;
    double R = 0.5;
    double m = 1;
    double h = 1e-3;

    ChSystemSMC sys;
    SetSimParameters(&sys, ChVector3d(0, -g, 0), ChSystemSMC::ContactForceModel::Hertz);
    SetStiff(sys, stiff);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e5f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.3f);
    mat->SetRestitution(0.0f);

    AddWall(&sys, mat, ChVector3d(8, 1, 8), 10.0, ChVector3d(0, -0.5, 0), ChVector3d(0, 0, 0), true);
    auto body = AddSphere(&sys, mat, R, m, ChVector3d(0, R, 0), ChVector3d(0, 0, 0));
    while (sys.GetChTime() < 0.5)
        sys.DoStepDynamics(h);

    // Roll along +X at 1 m/s, with a constant torque opposing the rotation
    double v0 = 1;
    double T = 0.49;
    body->SetPosDt(ChVector3d(v0, 0, 0));
    body->SetAngVelParent(ChVector3d(0, 0, -v0 / R));
    body->AccumulateTorque(body->AddAccumulator(), ChVector3d(0, 0, T), false);

    double a = T * R / (0.4 * m * R * R + m * R * R);
    double t_end = sys.GetChTime() + 1;
    while (sys.GetChTime() < t_end - h / 2)
        sys.DoStepDynamics(h);

    double v = body->GetPosDt().x();
    std::cout << (stiff ? "stiff" : "explicit") << " contact: speed after 1 s " << v << "  (" << v0 - a << ")\n";
    // With stiff contact, the force is evaluated at contact points fixed to the objects, which turn with the rolling
    // sphere during the step; this weakens the braking by a few percent.
    double tol = stiff ? 0.05 : 0.01;
    ASSERT_NEAR(v, v0 - a, tol * (v0 - a));
    ASSERT_NEAR(-body->GetAngVelParent().z() * R, v0 - a, 2 * tol * (v0 - a));
}

TEST_P(StiffRollingTest, spinning_pair) {
    bool stiff = GetParam();
    double h = stiff ? 1e-3 : 1e-4;
    double mu_spin = 0.03;
    double F = 5;

    ChSystemSMC sys;
    SetSimParameters(&sys, ChVector3d(0, 0, 0), ChSystemSMC::ContactForceModel::Hertz);
    SetStiff(sys, stiff);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e5f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.0f);
    mat->SetRollingFriction(0.02f);
    mat->SetSpinningFriction((float)mu_spin);
    mat->SetRestitution(0.2f);

    double r1 = 0.5, m1 = 1.0, I1 = 0.4 * m1 * r1 * r1;
    double r2 = 0.3, m2 = 0.5, I2 = 0.4 * m2 * r2 * r2;
    auto s1 = AddSphere(&sys, mat, r1, m1, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0));
    auto s2 = AddSphere(&sys, mat, r2, m2, ChVector3d(r1 + r2 - 1e-3, 0, 0), ChVector3d(0, 0, 0));
    s1->AccumulateForce(s1->AddAccumulator(), ChVector3d(F, 0, 0), s1->GetPos(), false);
    s2->AccumulateForce(s2->AddAccumulator(), ChVector3d(-F, 0, 0), s2->GetPos(), false);

    double w0 = 4;
    s1->SetAngVelParent(ChVector3d(0, 0, -2));
    s2->SetAngVelParent(ChVector3d(w0, 3, 0));

    // Relative spin at t = 0.2 s (the spin stops after 0.41 s)
    double alpha = mu_spin * F * (1 / I1 + 1 / I2);
    while (sys.GetChTime() < 0.2 - h / 2)
        sys.DoStepDynamics(h);
    double ws = s2->GetAngVelParent().x() - s1->GetAngVelParent().x();
    std::cout << (stiff ? "stiff" : "explicit") << " contact: relative spin at 0.2 s " << ws << "  (" << w0 - alpha * 0.2 << ")\n";
    ASSERT_NEAR(ws, w0 - alpha * 0.2, 0.02 * w0);

    while (sys.GetChTime() < 1.0 - h / 2)
        sys.DoStepDynamics(h);

    // Still in contact, centers on the X axis, relative rotation stopped
    ASSERT_EQ(sys.GetNumContacts(), 1u);
    for (auto& s : {s1, s2}) {
        ASSERT_LT(std::abs(s->GetPos().y()), 1e-6);
        ASSERT_LT(std::abs(s->GetPos().z()), 1e-6);
    }
    ASSERT_LT((s2->GetAngVelParent() - s1->GetAngVelParent()).Length(), 2e-2);
}

INSTANTIATE_TEST_SUITE_P(ChronoSequential, StiffRollingTest, ::testing::Values(false, true));
