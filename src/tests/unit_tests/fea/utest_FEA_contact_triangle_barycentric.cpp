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
// Test that barycentric weights on ChContactTriangleXYZ, ChContactTriangleXYZRot,
// and ChContactTriangleFieldXYZ are clamped to [0, 1] with s1 + s2 + s3 = 1 even
// for contact points outside the triangle and for degenerate triangles.
//
// =============================================================================

#include <vector>

#include "chrono/fea/ChContactSurfaceMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

void CheckTriangleWeightsInSimplex(ChContactable* tri,
                                   int ndof_x,
                                   int ndof_w,
                                   int stride_w,
                                   const ChVector3d& P,
                                   const ChVector3d& A1,
                                   const ChVector3d& A2,
                                   const ChVector3d& A3) {
    ChState x(ndof_x, nullptr);
    tri->ContactableGetStateBlockPosLevel(x);

    ChVectorDynamic<> Q(ndof_w);
    Q.setZero();
    const ChVector3d F(0.0, 0.0, 1.0);
    tri->ContactComputeQ(F, VNULL, P, x, Q, 0);

    double s1 = Q(2);
    double s2 = Q(stride_w + 2);
    double s3 = Q(2 * stride_w + 2);
    EXPECT_GE(s1, -1e-12);
    EXPECT_LE(s1, 1.0 + 1e-12);
    EXPECT_GE(s2, -1e-12);
    EXPECT_LE(s2, 1.0 + 1e-12);
    EXPECT_GE(s3, -1e-12);
    EXPECT_LE(s3, 1.0 + 1e-12);
    EXPECT_NEAR(s1 + s2 + s3, 1.0, 1e-12);

    ChVector3d p_cp = tri->GetContactPoint(P, x);
    EXPECT_NEAR((p_cp - (s1 * A1 + s2 * A2 + s3 * A3)).Length(), 0.0, 1e-12);
}

}  // namespace

TEST(FEAContactTriangle, ClampedTriangleBarycentricWeights) {
    const ChVector3d A1(0, 0, 0), A2(1, 0, 0), A3(0, 1, 0);
    const std::vector<ChVector3d> test_points = {
        ChVector3d(-0.5, -0.5, 0.2),  // outside vertex A1
        ChVector3d(1.5, -0.3, -0.1),  // outside vertex A2
        ChVector3d(-0.3, 1.5, 0.4),   // outside vertex A3
        ChVector3d(0.4, -0.5, 0.1),   // outside edge A1-A2
        ChVector3d(-0.5, 0.4, -0.2),  // outside edge A1-A3
        ChVector3d(1.0, 1.0, 0.3),    // outside edge A2-A3
        ChVector3d(0.25, 0.25, 0.0),  // interior
    };

    // ChContactTriangleXYZ
    {
        auto n0 = chrono_types::make_shared<ChNodeFEAxyz>(A1);
        auto n1 = chrono_types::make_shared<ChNodeFEAxyz>(A2);
        auto n2 = chrono_types::make_shared<ChNodeFEAxyz>(A3);
        ChContactTriangleXYZ tri(n0, n1, n2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A3);

        // Degenerate triangle (A2 == A3)
        n2->SetPos(A2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A2);
    }

    // ChContactTriangleXYZRot
    {
        auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A1));
        auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A2));
        auto n2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A3));
        ChContactTriangleXYZRot tri(n0, n1, n2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 21, 18, 6, P, A1, A2, A3);
    }

    // ChContactTriangleFieldXYZ
    {
        auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
        auto n0 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A1);
        auto n1 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A2);
        auto n2 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A3);
        field->AddNode(n0);
        field->AddNode(n1);
        field->AddNode(n2);
        field->Setup();
        ChContactTriangleFieldXYZ tri(n0, n1, n2, field);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A3);
    }
}
