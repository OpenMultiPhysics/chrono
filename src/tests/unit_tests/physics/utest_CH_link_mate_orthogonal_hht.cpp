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
// Tests for ChLinkMateOrthogonal stability under HHT and default Newmark
// implicit integrators.
//
// A rigid body is connected to the ground by a spherical mate at the origin
// and an orthogonal mate keeping the body's local Y axis perpendicular to the
// global Z axis (a Hooke / universal-joint kinematic pair). Driven by gravity
// and a 3D side torque for 1.0 s at dt = 1e-3 s, both HHT and default
// Newmark (gamma = 0.6, beta = 0.32) — with or without tangent stiffness Kc
// enabled on the mates — must remain finite with bounded angular velocity and
// constraint violations below 1e-6.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <string>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChForce.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

bool IsFinite(const ChVector3d& v) {
    return std::isfinite(v.x()) && std::isfinite(v.y()) && std::isfinite(v.z());
}

void RunOrthogonalMateSimulation(bool use_hht, bool use_tangent_stiffness) {
    const double dt = 1e-3;
    const int num_steps = 1000;
    const double arm = 0.5;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    if (use_hht) {
        auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
        hht->SetAlpha(-0.2);
        hht->SetStepControl(false);
        sys.SetTimestepper(hht);
    } else {
        auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
        sys.SetTimestepper(newmark);
    }

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(1.0);
    body->SetInertiaXX(ChVector3d(0.05, 0.05, 0.05));
    body->SetPos(ChVector3d(arm, 0, 0));
    sys.AddBody(body);

    auto spherical = chrono_types::make_shared<ChLinkMateSpherical>();
    spherical->Initialize(body, ground, false, VNULL, VNULL);
    spherical->SetUseTangentStiffness(use_tangent_stiffness);
    sys.AddLink(spherical);

    auto ortho = chrono_types::make_shared<ChLinkMateOrthogonal>();
    ortho->Initialize(body, ground, false, VNULL, VNULL, VECT_Y, VECT_Z);
    ortho->SetUseTangentStiffness(use_tangent_stiffness);
    sys.AddLink(ortho);

    auto torque = chrono_types::make_shared<ChForce>();
    body->AddForce(torque);
    torque->SetMode(ChForce::ForceType::TORQUE);
    torque->SetFrame(ChForce::ReferenceFrame::WORLD);
    torque->SetAlignment(ChForce::AlignmentFrame::WORLD_DIR);
    torque->SetDirAbs(ChVector3d(0.1, 0.2, 0.3).GetNormalized());
    torque->SetForceMagnitude(0.35);

    const std::string tag = std::string(use_hht ? "HHT" : "Newmark") + (use_tangent_stiffness ? " + Kc" : " + no_Kc");

    double max_ang_vel = 0.0;
    double max_sph_viol = 0.0;
    double max_ortho_viol = 0.0;

    for (int k = 0; k < num_steps; k++) {
        sys.DoStepDynamics(dt);

        const ChVector3d pos = body->GetPos();
        const ChVector3d vel = body->GetPosDt();
        const ChVector3d ang_vel = body->GetAngVelParent();

        ASSERT_TRUE(IsFinite(pos)) << tag << ", step " << k;
        ASSERT_TRUE(IsFinite(vel)) << tag << ", step " << k;
        ASSERT_TRUE(IsFinite(ang_vel)) << tag << ", step " << k;

        max_ang_vel = std::max(max_ang_vel, ang_vel.Length());
        max_sph_viol = std::max(max_sph_viol, spherical->GetConstraintViolation().lpNorm<Eigen::Infinity>());
        max_ortho_viol = std::max(max_ortho_viol, ortho->GetConstraintViolation().lpNorm<Eigen::Infinity>());
    }

    EXPECT_GT(max_ang_vel, 0.5) << tag;
    EXPECT_LT(max_ang_vel, 50.0) << tag;
    EXPECT_LT(max_sph_viol, 1e-6) << tag;
    EXPECT_LT(max_ortho_viol, 1e-6) << tag;

    const ChVector3d pivot_abs = body->TransformPointLocalToParent(ChVector3d(-arm, 0, 0));
    const ChVector3d dir1_abs = body->TransformDirectionLocalToParent(VECT_Y);
    EXPECT_LT(pivot_abs.Length(), 1e-6) << tag;
    EXPECT_LT(std::abs(dir1_abs.Dot(VECT_Z)), 1e-6) << tag;
}

}  // namespace

TEST(ChLinkMateOrthogonal, hht_and_newmark_stability) {
    for (bool use_hht : {true, false}) {
        for (bool use_kc : {false, true}) {
            RunOrthogonalMateSimulation(use_hht, use_kc);
        }
    }
}
