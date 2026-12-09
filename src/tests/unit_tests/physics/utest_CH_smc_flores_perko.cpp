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
// Tests for the Flores contact force model and the Perko adhesion model of the default SMC force algorithm.
//
// Flores model (P. Flores, M. Machado, M.T. Silva, J.M. Martins, "On the continuous contact force models for soft
// materials in multibody dynamics", Multibody System Dynamics 25:357-375, 2011):
//     Fn = K * delta^(3/2) * (1 + chi * d(delta)/dt),   chi = 8 * (1 - e) / (5 * e * v0),
// with e the requested coefficient of restitution and v0 the impact velocity (here, the characteristic impact velocity
// of the system). This is a Hunt-Crossley type force, m * v * dv/d(delta) = -K * delta^(3/2) * (1 + chi * v), which
// separates: integrating v / (1 + chi * v) over a closed loop of delta (impact, maximum compression, separation) gives
// the exact relation between the impact speed v_in and the rebound speed v_out,
//     chi * (v_in + v_out) = ln((1 + chi * v_in) / (1 - chi * v_out)),
// independent of K and of the mass. The force stays compressive (chi * v_out < 1), so it is not clamped. The model is
// built so that v_out / v_in is close to e (within about 0.1 * (1 - e)); the test checks the rebound of a sphere hitting
// a fixed box against the exact value and against e.
//
// Perko adhesion (S. Perko, J. Nelson, W. Sadeh, "Surface cleanliness effect on lunar soil shear strength", Journal of
// Geotechnical and Geoenvironmental Engineering 127(4):371-383, 2001): the normal force is reduced by the constant
// adhesion force A * R, with A the adhesion coefficient and R the effective radius of curvature. A sphere pulled away
// from a fixed box (no gravity) by a force F stays attached for F < A * R, at the penetration where the elastic Hertz
// force equals A * R - F, and separates for F > A * R.
//
// The sphere radius is the default effective radius of curvature, so that the effective radius of the sphere-box
// contact is R whether or not the collision system computes it from the shapes.
//
// =============================================================================

#include <cmath>

#include "chrono/collision/ChCollisionInfo.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemSMC.h"

#include "gtest/gtest.h"

using namespace chrono;

static const double radius = 0.1;
static const double E = 2e7;
static const double nu = 0.3;

// Rebound speed of a Hunt-Crossley contact with damping factor chi, for the impact speed v (bisection)
static double HuntCrossleyRebound(double chi, double v) {
    auto f = [&](double r) { return chi * (v + r) - std::log((1 + chi * v) / (1 - chi * r)); };
    double lo = 1e-12 * v;
    double hi = std::min(v, 1 / chi) * (1 - 1e-12);
    for (int i = 0; i < 200; i++) {
        double mid = 0.5 * (lo + hi);
        if (f(lo) * f(mid) <= 0)
            hi = mid;
        else
            lo = mid;
    }
    return 0.5 * (lo + hi);
}

static std::shared_ptr<ChContactMaterialSMC> CreateMaterial(double e) {
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus((float)E);
    mat->SetPoissonRatio((float)nu);
    mat->SetFriction(0.5f);
    mat->SetRestitution((float)e);
    return mat;
}

static std::shared_ptr<ChBody> AddGround(ChSystemSMC& sys, std::shared_ptr<ChContactMaterialSMC> mat) {
    auto ground = chrono_types::make_shared<ChBodyEasyBox>(1, 1, 0.2, 1000, false, true, mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);
    return ground;
}

// Ratio of rebound to impact speed for a sphere hitting a fixed box with the Flores model
static double FloresRebound(double e, double v) {
    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));
    sys.SetContactForceModel(ChSystemSMC::Flores);
    sys.SetCharacteristicImpactVelocity(v);

    auto mat = CreateMaterial(e);
    AddGround(sys, mat);

    auto ball = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, true, mat);
    ball->SetPos(ChVector3d(0, 0, radius + 1e-6));
    ball->SetPosDt(ChVector3d(0, 0, -v));
    sys.Add(ball);

    // Hertzian contact duration and step size
    double m = ball->GetMass();
    double E_eff = E / (2 * (1 - nu * nu));
    double tc = 2.87 * std::pow(m * m / (radius * E_eff * E_eff * v), 0.2);
    double step = tc / 1000;

    bool touched = false;
    while (sys.GetChTime() < 20 * tc) {
        sys.DoStepDynamics(step);
        if (sys.GetNumContacts() > 0)
            touched = true;
        else if (touched)
            break;
    }
    EXPECT_TRUE(touched);

    return ball->GetPosDt().z() / v;
}

TEST(SMCFlores, restitution) {
    ASSERT_DOUBLE_EQ(ChCollisionInfo::GetDefaultEffectiveCurvatureRadius(), radius);

    for (double e : {0.5, 0.7, 0.9}) {
        double chi = 8 * (1 - e) / (5 * e);  // damping factor times the impact speed
        double ref = HuntCrossleyRebound(chi, 1.0);
        for (double v : {0.5, 2.0}) {
            double cr = FloresRebound(e, v);
            std::cout << "e = " << e << "  v = " << v << "  rebound/impact = " << cr << "  (exact " << ref << ")" << std::endl;
            EXPECT_NEAR(cr, ref, 5e-3 * ref);
            EXPECT_NEAR(cr, e, 0.1 * (1 - e));
        }
    }
}

// Sphere in contact with a fixed box (initial penetration delta0), pulled away from it by the force F (no gravity).
// Returns the final height of the sphere center and the number of contacts.
static double PulledSphere(double adhesion, double F, double delta0, int& num_contacts) {
    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetAdhesionForceModel(ChSystemSMC::AdhesionForceModel::Perko);

    auto mat = CreateMaterial(0.5);
    mat->SetAdhesionSPerko((float)adhesion);
    AddGround(sys, mat);

    auto ball = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, true, mat);
    ball->SetPos(ChVector3d(0, 0, radius - delta0));
    ball->AccumulateForce(ball->AddAccumulator(), ChVector3d(0, 0, F), ball->GetPos(), false);
    sys.Add(ball);

    double step = 1e-4;
    while (sys.GetChTime() < 1.0)
        sys.DoStepDynamics(step);

    num_contacts = (int)sys.GetNumContacts();
    return ball->GetPos().z();
}

TEST(SMCPerko, pull_off_force) {
    ASSERT_DOUBLE_EQ(ChCollisionInfo::GetDefaultEffectiveCurvatureRadius(), radius);

    double adhesion = 100;              // adhesion coefficient A (N/m)
    double F_pull = adhesion * radius;  // pull-off force A * R (10 N)
    double E_eff = E / (2 * (1 - nu * nu));

    // Static penetration for the pulling force F: (4/3) * E_eff * sqrt(R) * delta^(3/2) = A * R - F
    auto penetration = [&](double F) { return std::pow((F_pull - F) / (4.0 / 3 * E_eff * std::sqrt(radius)), 2.0 / 3); };

    // Start at half the static penetration of the attached case, so that the sphere settles without losing contact
    double delta0 = 0.5 * penetration(0.9 * F_pull);

    // Below the pull-off force, the sphere stays attached at the penetration of the Hertz force A * R - F
    {
        double F = 0.9 * F_pull;
        int num_contacts = 0;
        double z = PulledSphere(adhesion, F, delta0, num_contacts);
        double delta = penetration(F);
        std::cout << "F = " << F << "  penetration = " << radius - z << "  (" << delta << ")" << std::endl;
        EXPECT_EQ(num_contacts, 1);
        EXPECT_NEAR(radius - z, delta, 0.02 * delta);
    }

    // Above the pull-off force, the sphere separates
    {
        double F = 1.2 * F_pull;
        int num_contacts = 0;
        double z = PulledSphere(adhesion, F, delta0, num_contacts);
        std::cout << "F = " << F << "  height = " << z << std::endl;
        EXPECT_EQ(num_contacts, 0);
        EXPECT_GT(z, radius + 0.1);
    }
}
