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
// Test for SMC contacts (without stiff contact Jacobians) with integrators that iterate within a step.
//
// A box (0.2 m cube, 8 kg) rests on a fixed box with stiff Hertz contacts (E = 2e9 Pa, restitution 0.9). The
// contact frequency is about 1100 rad/s, so h * omega is about 1.1 at h = 1 ms: the contact is resolved by the step
// (h * omega < 2), and its explicit force is stable with the linearized Euler integrator. With HHT, the contact force
// must be evaluated at each Newton iterate: a force frozen at the beginning of the step makes the HHT scheme unstable
// for any step size, and the box starts to bounce. Euler implicit (Newton) without stiff contact must keep the force of
// the beginning of the step (symplectic Euler, stable for h * omega < 2): evaluated at the iterates without its
// Jacobian, the force would make the Newton iteration a fixed-point iteration that diverges for h * omega > 1, as at
// h = 1.5 ms. In all cases the box must stay at rest within the static penetration (about 1.2e-5 m).
//
// A sphere (R = 0.5 m) rolls without slipping on a fixed box at 10 m/s (20 rad/s) with a linear contact (static
// penetration 1 mm) and a step of 5 ms. Within a step the sphere turns by 0.1 rad, so that the material point at the
// contact rises by R * (1 - cos(0.1)) = 2.5 mm, more than the penetration. The penetration of the force evaluated at the
// iterates of HHT must therefore be updated with the displacement of the contact points to first order only, and the
// force applied at the point that translates with the sphere: then the normal force is the weight, the contact force
// has no moment about the center, and the sphere rolls at constant speed at the height R - m * g / kn. The same holds
// for a body with an auxiliary reference frame away from (and rotated with respect to) its center of mass.
//
// =============================================================================

#include <cmath>

#include "chrono/collision/ChCollisionShapeSphere.h"
#include "chrono/physics/ChBodyAuxRef.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;

static double MaxDeviation(ChTimestepper::Type type, double h) {
    const double g = 9.81;
    const double a = 0.2;  // box size

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    sys.SetTimestepperType(type);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e9f);
    mat->SetPoissonRatio(0.3f);
    mat->SetRestitution(0.9f);
    mat->SetFriction(0.5f);

    auto ground = chrono_types::make_shared<ChBodyEasyBox>(2, 2, 0.2, 1000, false, true, mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    // Box touching the ground, at rest
    auto box = chrono_types::make_shared<ChBodyEasyBox>(a, a, a, 1000, false, true, mat);
    box->SetPos(ChVector3d(0, 0, a / 2));
    sys.Add(box);

    double z0 = box->GetPos().z();
    double max_dev = 0;
    while (sys.GetChTime() < 1.0) {
        sys.DoStepDynamics(h);
        max_dev = std::max(max_dev, std::abs(box->GetPos().z() - z0));
    }
    return max_dev;
}

TEST(SMCIteratingIntegrator, resting_box) {
    struct Case {
        const char* name;
        ChTimestepper::Type type;
        double h;
    };
    // Euler implicit (Newton) applies the contact force of the beginning of the step (symplectic Euler, stable for
    // h * omega < 2): at h * omega = 1.65, the force at the iterate without its Jacobian would not converge.
    Case cases[] = {{"HHT", ChTimestepper::Type::HHT, 1e-3},
                    {"Euler implicit linearized", ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, 1e-3},
                    {"Euler implicit", ChTimestepper::Type::EULER_IMPLICIT, 1.5e-3}};
    for (const auto& c : cases) {
        double max_dev = MaxDeviation(c.type, c.h);
        std::cout << c.name << ", h = " << c.h << ": max deviation from rest " << max_dev << std::endl;
        EXPECT_LT(max_dev, 1e-4);
    }
}

// Sphere rolling on a fixed box. Returns the largest deviations of the height of its center from R - m * g / kn and of
// its speed and angular velocity from their initial values (relative).
struct RollingDeviation {
    double z;
    double v;
    double w;
};

static RollingDeviation RollingSphere(ChTimestepper::Type type, bool stiff, bool aux_ref) {
    const double g = 9.81;
    const double R = 0.5;
    const double rho = 1000;
    const double h = 5e-3;
    const double v0 = 10;
    const double w0 = v0 / R;

    const double m = rho * (4.0 / 3) * CH_PI * R * R * R;
    const double kn = m * g / 1e-3;  // static penetration of 1 mm

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.UseMaterialProperties(false);
    sys.SetContactForceModel(ChSystemSMC::Hooke);
    sys.SetContactStiff(stiff);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    sys.SetTimestepperType(type);

    // Linear contact, damping ratio 0.5 (damping coefficient per unit mass)
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetFriction(0.5f);
    mat->SetKn((float)kn);
    mat->SetGn((float)(2 * 0.5 * std::sqrt(kn / m)));
    mat->SetKt((float)kn);
    mat->SetGt(0);

    auto ground = chrono_types::make_shared<ChBodyEasyBox>(40, 4, 0.2, 1000, false, true, mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    // Sphere at its static height, rolling in the x direction
    ChVector3d center(-10, 0, R - m * g / kn);
    std::shared_ptr<ChBody> ball;
    if (aux_ref) {
        // Reference frame 0.3 m away from the center of mass and rotated, collision shape given in this frame
        ChFramed com_to_ref(ChVector3d(-0.2, 0.1, -0.2), QuatFromAngleAxis(0.7, ChVector3d(1, 2, 3).GetNormalized()));
        auto body = chrono_types::make_shared<ChBodyAuxRef>();
        body->SetMass(m);
        body->SetInertiaXX(ChVector3d(0.4 * m * R * R));
        body->SetFrameCOMToRef(com_to_ref);
        body->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(mat, R), com_to_ref);
        body->EnableCollision(true);
        body->SetFrameRefToAbs(ChFramed(center) * com_to_ref.GetInverse());
        ball = body;
    } else {
        ball = chrono_types::make_shared<ChBodyEasySphere>(R, rho, false, true, mat);
        ball->SetPos(center);
    }
    ball->SetPosDt(ChVector3d(v0, 0, 0));
    ball->SetAngVelParent(ChVector3d(0, w0, 0));
    sys.Add(ball);

    RollingDeviation dev = {0, 0, 0};
    while (sys.GetChTime() < 0.5) {
        sys.DoStepDynamics(h);
        dev.z = std::max(dev.z, std::abs(ball->GetPos().z() - center.z()));
        dev.v = std::max(dev.v, (ball->GetPosDt() - ChVector3d(v0, 0, 0)).Length() / v0);
        dev.w = std::max(dev.w, (ball->GetAngVelParent() - ChVector3d(0, w0, 0)).Length() / w0);
    }
    return dev;
}

TEST(SMCIteratingIntegrator, rolling_sphere) {
    struct Case {
        const char* name;
        ChTimestepper::Type type;
        bool stiff;
        bool aux_ref;
    };
    Case cases[] = {{"HHT", ChTimestepper::Type::HHT, false, false},
                    {"HHT, stiff contact", ChTimestepper::Type::HHT, true, false},
                    {"HHT, auxiliary reference frame", ChTimestepper::Type::HHT, false, true},
                    {"HHT, stiff contact, auxiliary reference frame", ChTimestepper::Type::HHT, true, true},
                    {"Euler implicit linearized", ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, false, false}};
    for (const auto& c : cases) {
        auto dev = RollingSphere(c.type, c.stiff, c.aux_ref);
        std::cout << c.name << ": max deviation of height " << dev.z << ", speed " << dev.v << ", angular velocity " << dev.w << std::endl;
        EXPECT_LT(dev.z, 2e-4);  // 20% of the static penetration
        EXPECT_LT(dev.v, 5e-3);
        EXPECT_LT(dev.w, 5e-3);
    }
}
