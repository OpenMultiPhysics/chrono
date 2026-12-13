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
// Unit tests for ChLinkNodeFrameGeneric::GetConstraintViolation().
//
// - Uninitialized and inactive (disabled or broken) links return an empty violation vector.
// - For any active subset of (c_x, c_y, c_z) and arbitrary body/link frame orientations, GetConstraintViolation()
//   returns only the active constrained components of Arw^T * (x_node - x_attach) in (x, y, z) order, matching
//   GetNumConstraintsBilateral().
// - Under a partial roller/guide boundary condition in linear statics, unconstrained tangential motion does not
//   pollute GetConstraintViolation().
//
// =============================================================================

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/fea/ChElementBar.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"

using namespace chrono;
using namespace chrono::fea;

TEST(FEA_link_node_frame_generic, uninitialized_and_inactive) {
    auto link = chrono_types::make_shared<ChLinkNodeFrameGeneric>(true, false, true);
    EXPECT_EQ(link->GetConstraintViolation().size(), 0);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetFixed(true);
    auto node = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(1.0, 2.0, 3.0));
    link->Initialize(node, body);

    node->SetPos(ChVector3d(1.1, 2.2, 3.3));
    EXPECT_EQ(link->GetConstraintViolation().size(), 2);

    link->SetDisabled(true);
    EXPECT_EQ(link->GetConstraintViolation().size(), 0);

    link->SetDisabled(false);
    EXPECT_EQ(link->GetConstraintViolation().size(), 2);

    link->SetBroken(true);
    EXPECT_EQ(link->GetConstraintViolation().size(), 0);
}

TEST(FEA_link_node_frame_generic, component_masks_and_rotated_frame) {
    auto body = chrono_types::make_shared<ChBody>();
    body->SetPos(ChVector3d(0.4, -0.7, 1.2));
    body->SetRot(QuatFromAngleAxis(0.8, ChVector3d(1.0, -2.0, 0.5).GetNormalized()));
    body->SetFixed(true);

    const ChVector3d attach_pos(1.5, 0.25, -0.6);
    const ChQuaterniond attach_rot = QuatFromAngleAxis(1.1, ChVector3d(-1.0, 0.5, 2.0).GetNormalized());
    const ChMatrix33<> Arw(attach_rot);

    auto node = chrono_types::make_shared<ChNodeFEAxyz>(attach_pos);

    auto link = chrono_types::make_shared<ChLinkNodeFrameGeneric>(true, true, true);
    link->Initialize(node, body, ChCoordsys<>(attach_pos, attach_rot));

    // Displace the node by a known vector expressed in the constraint frame
    const ChVector3d delta_local(0.012, -0.034, 0.056);
    node->SetPos(attach_pos + Arw * delta_local);

    for (bool cx : {false, true}) {
        for (bool cy : {false, true}) {
            for (bool cz : {false, true}) {
                link->SetConstrainedCoords(cx, cy, cz);

                std::vector<double> expected;
                if (cx)
                    expected.push_back(delta_local.x());
                if (cy)
                    expected.push_back(delta_local.y());
                if (cz)
                    expected.push_back(delta_local.z());

                ChVectorDynamic<> C = link->GetConstraintViolation();
                ASSERT_EQ((unsigned int)C.size(), link->GetNumConstraintsBilateral());
                ASSERT_EQ((size_t)C.size(), expected.size());
                for (size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_NEAR(C((int)i), expected[i], 1e-14);
                }
            }
        }
    }
}

TEST(FEA_link_node_frame_generic, static_partial_constraint_violation) {
    // Node at the origin supported by three orthogonal unit bars along X, Y, Z:
    // at zero initial strain, the linearized stiffness on the node is isotropic K = k * I_3.
    const double L = 1.0;
    const double A = 1e-4;
    const double E = 1e8;
    const double k = E * A / L;  // 1e4 N/m
    const ChVector3d F(15.0, 25.0, -30.0);

    auto build_and_solve = [&](bool cx, bool cy, bool cz, const ChQuaterniond& frame_rot, ChVector3d& disp_out) {
        ChSystemNSC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetPos(ChVector3d(-0.3, 0.8, 0.4));
        ground->SetRot(QuatFromAngleAxis(0.5, ChVector3d(1.0, 1.0, 0.0).GetNormalized()));
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto mesh = chrono_types::make_shared<ChMesh>();
        mesh->SetAutomaticGravity(false);
        sys.Add(mesh);

        auto node = chrono_types::make_shared<ChNodeFEAxyz>(VNULL);
        node->SetForce(F);
        mesh->AddNode(node);

        for (const auto& anchor_pos : {ChVector3d(-L, 0, 0), ChVector3d(0, -L, 0), ChVector3d(0, 0, -L)}) {
            auto anchor = chrono_types::make_shared<ChNodeFEAxyz>(anchor_pos);
            anchor->SetFixed(true);
            mesh->AddNode(anchor);

            auto bar = chrono_types::make_shared<ChElementBar>();
            bar->SetNodes(anchor, node);
            bar->SetArea(A);
            bar->SetYoungModulus(E);
            bar->SetDensity(0.0);
            mesh->AddElement(bar);
        }

        auto link = chrono_types::make_shared<ChLinkNodeFrameGeneric>(cx, cy, cz);
        link->Initialize(node, ground, ChCoordsys<>(VNULL, frame_rot));
        sys.Add(link);

        EXPECT_TRUE(sys.DoStaticLinear());
        disp_out = node->GetPos();
        return link;
    };

    const ChQuaterniond frame_rot = QuatFromAngleAxis(0.7, ChVector3d(0.0, 1.0, 2.0).GetNormalized());
    const ChMatrix33<> Arw(frame_rot);
    const ChVector3d ex = Arw.GetAxisX();
    const ChVector3d ey = Arw.GetAxisY();

    // 1. Planar roller boundary condition (only local X constrained, Y and Z free)
    {
        ChVector3d u;
        auto link = build_and_solve(true, false, false, frame_rot, u);

        const ChVector3d u_expected = (F - Vdot(F, ex) * ex) / k;
        EXPECT_GT(u_expected.Length(), 1e-3);
        EXPECT_NEAR((u - u_expected).Length(), 0.0, 1e-12);

        ChVectorDynamic<> C = link->GetConstraintViolation();
        ASSERT_EQ(C.size(), 1);
        EXPECT_EQ(link->GetNumConstraintsBilateral(), 1u);
        EXPECT_NEAR(C(0), 0.0, 1e-12);
        EXPECT_NEAR(C.norm(), 0.0, 1e-12);
    }

    // 2. Line guide boundary condition (local X and Z constrained, Y free)
    {
        ChVector3d u;
        auto link = build_and_solve(true, false, true, frame_rot, u);

        const ChVector3d u_expected = (Vdot(F, ey) / k) * ey;
        EXPECT_GT(u_expected.Length(), 5e-4);
        EXPECT_NEAR((u - u_expected).Length(), 0.0, 1e-12);

        ChVectorDynamic<> C = link->GetConstraintViolation();
        ASSERT_EQ(C.size(), 2);
        EXPECT_EQ(link->GetNumConstraintsBilateral(), 2u);
        EXPECT_NEAR(C(0), 0.0, 1e-12);
        EXPECT_NEAR(C(1), 0.0, 1e-12);
        EXPECT_NEAR(C.norm(), 0.0, 1e-12);
    }

    // 3. Unconstrained boundary condition (no axes constrained, full free displacement)
    {
        ChVector3d u;
        auto link = build_and_solve(false, false, false, frame_rot, u);

        const ChVector3d u_expected = F / k;
        EXPECT_GT(u_expected.Length(), 1e-3);
        EXPECT_NEAR((u - u_expected).Length(), 0.0, 1e-12);

        ChVectorDynamic<> C = link->GetConstraintViolation();
        EXPECT_EQ(C.size(), 0);
        EXPECT_EQ(link->GetNumConstraintsBilateral(), 0u);
    }
}
