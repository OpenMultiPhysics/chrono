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
// Rolling and spinning resistance in the default SMC contact force model.
// The rolling and spinning friction coefficients are lengths: the resistance torques have magnitude mu_r * Fn and
// mu_s * Fn. Checks against the analytic solutions:
// - a sphere (radius R, I = 2/5 m R^2) rolling without slipping on a plane decelerates at a = 5/7 g mu_r / R and stops
//   after the distance v0^2 / (2 a);
// - a sphere spinning about the plane normal slows down at alpha = 5/2 g mu_s / R^2;
// - two free spheres pressed together receive opposite torques (the total angular momentum is conserved) and their
//   relative spin slows down at mu_s * Fn * (1 / I1 + 1 / I2);
// - zero coefficients give no resistance torque.
//
// =============================================================================

#include "gtest/gtest.h"

#define SMC_SEQUENTIAL
#include "../utest_SMC.h"

static const double g = 9.81;
static const double radius = 0.5;
static const double mass = 1.0;
static const double time_step = 1e-4;

static std::shared_ptr<ChContactMaterialSMC> CreateMaterial(float mu_roll, float mu_spin) {
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e5f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.3f);
    mat->SetRollingFriction(mu_roll);
    mat->SetSpinningFriction(mu_spin);
    mat->SetRestitution(0.0f);
    return mat;
}

// Sphere resting on a fixed plate (normal along +Y), parameterized by the SMC contact force model
class RollingResistanceTest : public ::testing::TestWithParam<ChSystemSMC::ContactForceModel> {
  protected:
    void Create(float mu_roll, float mu_spin) {
        auto mat = CreateMaterial(mu_roll, mu_spin);
        SetSimParameters(&sys, ChVector3d(0, -g, 0), GetParam());
        AddWall(&sys, mat, ChVector3d(8, 1, 8), 10.0, ChVector3d(0, -0.5, 0), ChVector3d(0, 0, 0), true);
        body = AddSphere(&sys, mat, radius, mass, ChVector3d(0, radius, 0), ChVector3d(0, 0, 0));

        // Let the sphere settle on the plate
        while (sys.GetChTime() < 0.5)
            sys.DoStepDynamics(time_step);
    }

    void Advance(double duration) {
        double t_end = sys.GetChTime() + duration;
        while (sys.GetChTime() < t_end - time_step / 2)
            sys.DoStepDynamics(time_step);
    }

    ChSystemSMC sys;
    std::shared_ptr<ChBody> body;
};

TEST_P(RollingResistanceTest, rolling) {
    double mu_roll = 0.05;
    Create((float)mu_roll, 0.0f);

    // Start rolling without slipping along +X
    double v0 = 1.0;
    double x0 = body->GetPos().x();
    body->SetPosDt(ChVector3d(v0, 0, 0));
    body->SetAngVelParent(ChVector3d(0, 0, -v0 / radius));

    double a = 5.0 / 7.0 * g * mu_roll / radius;  // deceleration
    double s = v0 * v0 / (2 * a);                 // stopping distance (0.7136 m, reached after 1.43 s)

    // Deceleration over the rolling phase
    Advance(0.2);
    double v1 = body->GetPosDt().x();
    double w1 = body->GetAngVelParent().z();
    Advance(0.8);
    double v2 = body->GetPosDt().x();
    double w2 = body->GetAngVelParent().z();
    std::cout << ForceModel_name(GetParam()) << "  deceleration: " << (v1 - v2) / 0.8 << "  (" << a << ")\n";
    ASSERT_NEAR((v1 - v2) / 0.8, a, 0.01 * a);
    ASSERT_NEAR((w2 - w1) * radius / 0.8, a, 0.01 * a);

    // The sphere stops after the distance v0^2 / (2 a). With PlainCoulomb, the tangential force requires a slip
    // velocity of about 0.05 m/s (tanh regularization), which delays the deceleration at start.
    Advance(1.5);
    double dist = body->GetPos().x() - x0;
    std::cout << ForceModel_name(GetParam()) << "  stopping distance: " << dist << "  (" << s << ")\n";
    ASSERT_LT(body->GetPosDt().Length(), 1e-3);
    ASSERT_LT(body->GetAngVelParent().Length(), 2e-3);
    double tol = (GetParam() == ChSystemSMC::ContactForceModel::PlainCoulomb) ? 0.05 : 0.01;
    ASSERT_NEAR(dist, s, tol * s);
}

TEST_P(RollingResistanceTest, spinning) {
    double mu_spin = 0.05;
    Create(0.0f, (float)mu_spin);

    // Spin about the plate normal
    double w0 = 10.0;
    body->SetAngVelParent(ChVector3d(0, w0, 0));

    double alpha = 2.5 * g * mu_spin / (radius * radius);  // spin-down rate (the sphere stops after 2.04 s)

    Advance(0.4);
    double w1 = body->GetAngVelParent().y();
    Advance(1.2);
    double w2 = body->GetAngVelParent().y();
    std::cout << ForceModel_name(GetParam()) << "  spin-down rate: " << (w1 - w2) / 1.2 << "  (" << alpha << ")\n";
    ASSERT_NEAR((w1 - w2) / 1.2, alpha, 0.01 * alpha);

    Advance(1.0);
    ASSERT_LT(body->GetAngVelParent().Length(), 2e-3);
    ASSERT_LT(body->GetPosDt().Length(), 1e-6);
}

TEST_P(RollingResistanceTest, zero_coefficients) {
    Create(0.0f, 0.0f);

    // Without rolling and spinning resistance, the sphere keeps rolling and spinning at constant speed
    double v0 = 1.0;
    double w0_spin = 3.0;
    body->SetPosDt(ChVector3d(v0, 0, 0));
    body->SetAngVelParent(ChVector3d(0, w0_spin, -v0 / radius));
    Advance(1.0);
    ASSERT_NEAR(body->GetPosDt().x(), v0, 1e-6);
    ASSERT_NEAR(body->GetAngVelParent().y(), w0_spin, 1e-6);
}

INSTANTIATE_TEST_SUITE_P(ChronoSequential,
                         RollingResistanceTest,
                         ::testing::Values(ChSystemSMC::ContactForceModel::Hooke,
                                           ChSystemSMC::ContactForceModel::Hertz,
                                           ChSystemSMC::ContactForceModel::PlainCoulomb,
                                           ChSystemSMC::ContactForceModel::Flores));

// Two free spheres pressed together in the absence of gravity, spinning relative to each other about the contact normal
// and rolling on each other. Without sliding friction, the contact torques are the only moments acting on the spheres.
TEST(RollingResistancePair, opposite_torques) {
    double mu_roll = 0.02;
    double mu_spin = 0.03;
    double F = 5;

    ChSystemSMC sys;
    SetSimParameters(&sys, ChVector3d(0, 0, 0), ChSystemSMC::ContactForceModel::Hertz);
    auto mat = CreateMaterial((float)mu_roll, (float)mu_spin);
    mat->SetFriction(0.0f);
    mat->SetRestitution(0.2f);

    double r1 = 0.5, m1 = 1.0, I1 = 0.4 * m1 * r1 * r1;
    double r2 = 0.3, m2 = 0.5, I2 = 0.4 * m2 * r2 * r2;
    auto s1 = AddSphere(&sys, mat, r1, m1, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0));
    auto s2 = AddSphere(&sys, mat, r2, m2, ChVector3d(r1 + r2 - 1e-3, 0, 0), ChVector3d(0, 0, 0));
    s1->AccumulateForce(s1->AddAccumulator(), ChVector3d(F, 0, 0), s1->GetPos(), false);
    s2->AccumulateForce(s2->AddAccumulator(), ChVector3d(-F, 0, 0), s2->GetPos(), false);

    // Relative spin about the contact normal (X) and relative rolling about Y and Z
    double w0 = 4;
    s1->SetAngVelParent(ChVector3d(0, 0, -2));
    s2->SetAngVelParent(ChVector3d(w0, 3, 0));

    auto ang_momentum = [&]() {
        ChVector3d L(0);
        for (auto& b : {s1, s2})
            L += b->GetInertiaXX() * b->GetAngVelParent() + b->GetMass() * b->GetPos().Cross(b->GetPosDt());
        return L;
    };
    ChVector3d L0 = ang_momentum();

    // Relative spin-down rate mu_s * Fn * (1 / I1 + 1 / I2), with Fn = F at equilibrium (stop after 0.41 s)
    double alpha = mu_spin * F * (1 / I1 + 1 / I2);
    double t1 = 0.05;
    double t2 = 0.30;
    double ws1 = 0, ws2 = 0;
    while (sys.GetChTime() < 1.0) {
        sys.DoStepDynamics(time_step);
        double t = sys.GetChTime();
        double ws = s2->GetAngVelParent().x() - s1->GetAngVelParent().x();
        if (ws1 == 0 && t >= t1)
            ws1 = ws;
        if (ws2 == 0 && t >= t2)
            ws2 = ws;
    }
    std::cout << "relative spin-down rate: " << (ws1 - ws2) / (t2 - t1) << "  (" << alpha << ")\n";
    ASSERT_NEAR((ws1 - ws2) / (t2 - t1), alpha, 0.02 * alpha);

    // Relative rotation stopped, angular momentum conserved
    ChVector3d w_rel = s2->GetAngVelParent() - s1->GetAngVelParent();
    ChVector3d L = ang_momentum();
    std::cout << "relative angular velocity: " << w_rel << "   angular momentum change: " << (L - L0).Length() << "\n";
    ASSERT_LT(w_rel.Length(), 1e-2);
    ASSERT_LT((L - L0).Length(), 1e-6 * L0.Length());
}
