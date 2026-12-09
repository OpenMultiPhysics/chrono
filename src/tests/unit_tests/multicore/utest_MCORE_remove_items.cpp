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
// Tests for removing items from a Chrono::Multicore system during a simulation, and for the ray-hit test of the
// multicore collision system restricted to one collision model.
//
// - bodies: three spheres rest on a fixed box (SMC contact). The middle sphere is removed, and later a new sphere is
//   added at its place. The other spheres must stay at rest, every sphere must have one contact carrying its weight
//   m g, and the body counts must follow. A ray through the centers of the spheres, tested against the collision model
//   of the last sphere only, must hit that sphere where the ray enters it, x = x_c - R; tested against the model of the
//   removed sphere, it must not hit.
// - shafts: two free shafts accelerate under constant torques T_i (inertias J_i). After one of them is removed, the
//   other must keep accelerating at T / J, with angular velocity T / J * t.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "chrono/physics/ChBodyEasy.h"
#include "chrono_multicore/physics/ChSystemMulticore.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChSystemMulticore, remove_bodies) {
    const double g = 9.81;
    const double R = 0.1;
    const double rho = 1000;
    const double step = 1e-4;

    ChSystemMulticoreSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetNumThreads(1);
    sys.GetSettings()->solver.contact_force_model = ChSystemSMC::ContactForceModel::Hertz;
    sys.GetSettings()->solver.tangential_displ_mode = ChSystemSMC::TangentialDisplacementModel::MultiStep;

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(1e7f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.5f);
    mat->SetRestitution(0.1f);

    auto ground = chrono_types::make_shared<ChBodyEasyBox>(4, 2, 0.2, 1000, false, true, mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto add_sphere = [&](double x) {
        auto sphere = chrono_types::make_shared<ChBodyEasySphere>(R, rho, false, true, mat);
        sphere->SetPos(ChVector3d(x, 0, R));
        sys.AddBody(sphere);
        return sphere;
    };
    auto sA = add_sphere(-1);
    auto sB = add_sphere(0);
    auto sC = add_sphere(1);
    double weight = sA->GetMass() * g;

    auto advance = [&](double duration) {
        double t_end = sys.GetChTime() + duration;
        while (sys.GetChTime() < t_end - step / 2)
            sys.DoStepDynamics(step);
    };

    // Each sphere rests on the box with one contact carrying its weight
    auto check_at_rest = [&](const std::vector<std::shared_ptr<ChBody>>& spheres) {
        ASSERT_EQ(sys.GetNumContacts(), spheres.size());
        for (const auto& s : spheres) {
            real3 force = sys.GetBodyContactForce(s);
            EXPECT_NEAR(force.z, weight, 1e-3 * weight);
            EXPECT_LT(s->GetPosDt().Length(), 1e-4);
            EXPECT_NEAR(s->GetPos().x(), std::round(s->GetPos().x()), 1e-6);
        }
    };

    advance(0.5);
    ASSERT_EQ(sys.GetNumBodies(), 4u);
    check_at_rest({sA, sB, sC});
    ChVector3d posA = sA->GetPos();
    ChVector3d posC = sC->GetPos();

    // Remove the middle sphere
    sys.RemoveBody(sB);
    ASSERT_EQ(sys.GetNumBodies(), 3u);
    ASSERT_EQ(sys.GetBodies().size(), 3u);
    advance(0.2);
    check_at_rest({sA, sC});
    EXPECT_LT((sA->GetPos() - posA).Length(), 1e-6);
    EXPECT_LT((sC->GetPos() - posC).Length(), 1e-6);

    // Ray along x through the sphere centers, tested against the model of the last sphere only
    ChVector3d from(-3, posC.y(), posC.z());
    ChVector3d to(3, posC.y(), posC.z());
    ChCollisionSystem::ChRayhitResult result;
    bool hit = sys.GetCollisionSystem()->RayHit(from, to, sC->GetCollisionModel().get(), result);
    ASSERT_TRUE(hit);
    EXPECT_NEAR(result.abs_hitPoint.x(), posC.x() - R, 1e-6);
    EXPECT_NEAR(result.dist_factor, (posC.x() - R - from.x()) / (to.x() - from.x()), 1e-6);
    EXPECT_NEAR(result.abs_hitNormal.x(), -1, 1e-6);
    EXPECT_EQ(result.hitModel, sC->GetCollisionModel().get());

    // The removed sphere is no longer in the collision system
    EXPECT_FALSE(sys.GetCollisionSystem()->RayHit(from, to, sB->GetCollisionModel().get(), result));

    // Add a new sphere at the place of the removed one, released 1 cm above the box. The collision system is already
    // initialized, so the collision model of a body added during the simulation must be bound explicitly.
    auto sD = add_sphere(0);
    sD->SetPos(ChVector3d(0, 0, R + 0.01));
    sys.GetCollisionSystem()->BindItem(sD);
    ASSERT_EQ(sys.GetNumBodies(), 4u);
    advance(0.5);
    check_at_rest({sA, sC, sD});
    EXPECT_LT((sA->GetPos() - posA).Length(), 1e-6);
    EXPECT_LT((sC->GetPos() - posC).Length(), 1e-6);
}

TEST(ChSystemMulticore, remove_shafts) {
    ChSystemMulticoreNSC sys;
    sys.SetNumThreads(1);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto shaftA = chrono_types::make_shared<ChShaft>();
    shaftA->SetInertia(1.0);
    shaftA->SetAppliedLoad(1.0);
    sys.AddShaft(shaftA);

    auto shaftB = chrono_types::make_shared<ChShaft>();
    shaftB->SetInertia(2.0);
    shaftB->SetAppliedLoad(4.0);
    sys.AddShaft(shaftB);

    double step = 1e-3;
    while (sys.GetChTime() < 0.5 - step / 2)
        sys.DoStepDynamics(step);
    ASSERT_EQ(sys.GetNumShafts(), 2u);
    EXPECT_NEAR(shaftA->GetPosDt(), 1.0 / 1.0 * 0.5, 1e-6);
    EXPECT_NEAR(shaftB->GetPosDt(), 4.0 / 2.0 * 0.5, 1e-6);

    sys.RemoveShaft(shaftA);
    ASSERT_EQ(sys.GetNumShafts(), 1u);
    ASSERT_EQ(sys.GetShafts().size(), 1u);

    while (sys.GetChTime() < 1.0 - step / 2)
        sys.DoStepDynamics(step);
    EXPECT_NEAR(shaftB->GetPosDt(), 4.0 / 2.0 * 1.0, 1e-6);
}
