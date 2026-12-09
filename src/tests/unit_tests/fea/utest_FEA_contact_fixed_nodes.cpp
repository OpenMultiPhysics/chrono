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
// Contact forces on FEA contact triangles, segments and nodes with fixed nodes. A fixed node has no coordinates in
// the system state: its offset is that of the next free coordinate of the mesh (the offset of another node, or the
// end of the mesh coordinates). ContactForceLoadResidual_F must therefore write nothing for a fixed node, and apply
// only the share of the force (and torque) of the free nodes, at their offsets.
//
// The nodes are ordered fixed, free, fixed, so that the first fixed node shares the offset of the free node and the
// last one points past the coordinates of the mesh. The residual vector is padded with zeros to detect writes past
// the end. A force F (and torque T) at the centroid of the triangle or at the midpoint of the segment must give
// F/3 (T/3) or F/2 (T/2) on the free node, and nothing elsewhere. A contact node passes F to its node if free.
//
// Also checked: the variables of a ChContactSegmentXYZRot built from an array of nodes, and the state block of a
// ChContactNodeXYZRot (position and quaternion, velocity and local angular velocity).
//
// =============================================================================

#include <limits>
#include <memory>

#include "chrono/fea/ChContactSurfaceMesh.h"
#include "chrono/fea/ChContactSurfaceNodeCloud.h"
#include "chrono/fea/ChContactSurfaceSegmentSet.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/physics/ChSystemSMC.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static const int padding = 12;
static const ChVector3d F(1, 2, 3);
static const ChVector3d T(-4, 5, -6);

// Residual vector of the system coordinates, followed by zero padding
static ChVectorDynamic<> PaddedResidual(ChSystem& sys, unsigned int& n) {
    sys.Setup();
    sys.Update();
    n = sys.GetNumCoordsVelLevel();
    ChVectorDynamic<> R(n + padding);
    R.setZero();
    return R;
}

// Check that R holds 'value' in the rows [off, off + 3) and zero in all other rows
static void CheckResidual(const ChVectorDynamic<>& R, unsigned int off, const ChVector3d& value) {
    for (int i = 0; i < R.size(); i++) {
        double expected = (i >= (int)off && i < (int)off + 3) ? value[i - off] : 0.0;
        EXPECT_NEAR(R(i), expected, 1e-12) << "row " << i;
    }
}

TEST(FEA_contact_fixed_nodes, triangle_xyz) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, 0));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(1, 0, 0));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 1, 0));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 3);

    ChContactTriangleXYZ triangle(n0, n1, n2);
    triangle.ContactForceLoadResidual_F(F, VNULL, ChVector3d(1.0 / 3, 1.0 / 3, 0), R);
    CheckResidual(R, n1->NodeGetOffsetVelLevel(), F / 3);
}

TEST(FEA_contact_fixed_nodes, triangle_xyzrot) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 0, 0)));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 0, 0)));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 1, 0)));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 6);

    ChContactTriangleXYZRot triangle(n0, n1, n2);
    triangle.ContactForceLoadResidual_F(F, T, ChVector3d(1.0 / 3, 1.0 / 3, 0), R);

    // Force rows, then torque rows (node frame aligned with the absolute frame)
    unsigned int off = n1->NodeGetOffsetVelLevel();
    ChVectorDynamic<> R_torque = R;
    R.segment(off + 3, 3).setZero();
    R_torque.segment(off, 3).setZero();
    CheckResidual(R, off, F / 3);
    CheckResidual(R_torque, off + 3, T / 3);
}

TEST(FEA_contact_fixed_nodes, segment_xyz) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, 0));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(1, 0, 0));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(2, 0, 0));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 3);

    // Fixed node first: shares the offset of the free node
    ChContactSegmentXYZ segment_a(n0, n1);
    segment_a.ContactForceLoadResidual_F(F, VNULL, ChVector3d(0.5, 0, 0), R);
    CheckResidual(R, n1->NodeGetOffsetVelLevel(), F / 2);

    // Fixed node last: points past the mesh coordinates
    R.setZero();
    ChContactSegmentXYZ segment_b(n1, n2);
    segment_b.ContactForceLoadResidual_F(F, VNULL, ChVector3d(1.5, 0, 0), R);
    CheckResidual(R, n1->NodeGetOffsetVelLevel(), F / 2);
}

TEST(FEA_contact_fixed_nodes, segment_xyzrot) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 0, 0)));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 0, 0)));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(2, 0, 0)));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 6);
    unsigned int off = n1->NodeGetOffsetVelLevel();

    for (auto nodes : {std::array<std::shared_ptr<ChNodeFEAxyzrot>, 2>{n0, n1}, std::array<std::shared_ptr<ChNodeFEAxyzrot>, 2>{n1, n2}}) {
        R.setZero();
        ChContactSegmentXYZRot segment(nodes);
        ChVector3d midpoint = 0.5 * (nodes[0]->GetPos() + nodes[1]->GetPos());
        segment.ContactForceLoadResidual_F(F, T, midpoint, R);

        ChVectorDynamic<> R_torque = R;
        R.segment(off + 3, 3).setZero();
        R_torque.segment(off, 3).setZero();
        CheckResidual(R, off, F / 2);
        CheckResidual(R_torque, off + 3, T / 2);
    }
}

TEST(FEA_contact_fixed_nodes, segment_xyzrot_variables) {
    // Expose the contactable variables, which the contact Jacobians (KRM blocks) are assembled with
    class TestSegment : public ChContactSegmentXYZRot {
      public:
        using ChContactSegmentXYZRot::ChContactSegmentXYZRot;
        const std::vector<ChVariables*>& Vars() const { return m_contactable_variables; }
    };

    auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 0, 0)));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 0, 0)));

    TestSegment segment_a(n0, n1);
    TestSegment segment_b(std::array<std::shared_ptr<ChNodeFEAxyzrot>, 2>{n0, n1});
    for (const auto* segment : {&segment_a, &segment_b}) {
        ASSERT_EQ(segment->Vars().size(), 2);
        EXPECT_EQ(segment->Vars()[0], &n0->Variables());
        EXPECT_EQ(segment->Vars()[1], &n1->Variables());
    }
}

TEST(FEA_contact_fixed_nodes, node_xyz) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, 0));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(1, 0, 0));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(2, 0, 0));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 3);

    for (auto node : {n0, n1, n2}) {
        ChContactNodeXYZ contact_node(node.get());
        contact_node.ContactForceLoadResidual_F(F, VNULL, node->GetPos(), R);
    }
    CheckResidual(R, n1->NodeGetOffsetVelLevel(), F);
}

TEST(FEA_contact_fixed_nodes, node_xyzrot) {
    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 0, 0)));
    auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 0, 0)));
    auto n2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(2, 0, 0)));
    n0->SetFixed(true);
    n2->SetFixed(true);
    mesh->AddNode(n0);
    mesh->AddNode(n1);
    mesh->AddNode(n2);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 6);

    for (auto node : {n0, n1, n2}) {
        ChContactNodeXYZRot contact_node(node.get());
        contact_node.ContactForceLoadResidual_F(F, T, node->GetPos(), R);
    }
    CheckResidual(R, n1->NodeGetOffsetVelLevel(), F);
}

TEST(FEA_contact_fixed_nodes, node_xyzrot_state) {
    const ChQuaterniond q = QuatFromAngleZ(0.3);
    const ChVector3d w_loc(0.1, -0.2, 0.3);
    auto node = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 2, 3), q));
    node->SetPosDt(ChVector3d(4, 5, 6));
    node->SetAngVelLocal(w_loc);

    ChContactNodeXYZRot contact_node(node.get());
    ASSERT_EQ(contact_node.GetContactableNumCoordsPosLevel(), 7);
    ASSERT_EQ(contact_node.GetContactableNumCoordsVelLevel(), 6);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    ChState x(7, nullptr);
    ChStateDelta w(6, nullptr);
    x.setConstant(nan);
    w.setConstant(nan);
    contact_node.ContactableGetStateBlockPosLevel(x);
    contact_node.ContactableGetStateBlockVelLevel(w);

    for (int i = 0; i < 3; i++) {
        EXPECT_DOUBLE_EQ(x(i), node->GetPos()[i]);
        EXPECT_DOUBLE_EQ(w(i), node->GetPosDt()[i]);
        EXPECT_DOUBLE_EQ(w(3 + i), w_loc[i]);
    }
    for (int i = 0; i < 4; i++)
        EXPECT_DOUBLE_EQ(x(3 + i), q[i]);

    // Increment by a rotation about the local z axis: q_new = q * q(dz), with a valid unit quaternion
    const double dz = 0.2;
    ChStateDelta dw(6, nullptr);
    dw.setZero(6, nullptr);
    dw(0) = 0.5;
    dw(5) = dz;
    ChState x_new(7, nullptr);
    contact_node.ContactableIncrementState(x, dw, x_new);
    const ChQuaterniond q_new = QuatFromAngleZ(0.3 + dz);
    EXPECT_NEAR(x_new(0), node->GetPos().x() + 0.5, 1e-15);
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(x_new(3 + i), q_new[i], 1e-15);
}

#ifdef CHRONO_FEA_MULTIPHYSICS

TEST(FEA_contact_fixed_nodes, field_xyz) {
    ChSystemSMC sys;
    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(field);
    auto n0 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(ChVector3d(0, 0, 0));
    auto n1 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(ChVector3d(1, 0, 0));
    auto n2 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(ChVector3d(0, 1, 0));
    field->AddNode(n0);
    field->AddNode(n1);
    field->AddNode(n2);
    field->NodeData(n0).SetFixed(true);
    field->NodeData(n2).SetFixed(true);

    unsigned int n;
    auto R = PaddedResidual(sys, n);
    ASSERT_EQ(n, 3);
    unsigned int off = field->NodeData(n1).DataGetOffsetVelLevel();

    // Triangle: F/3 on the free node at the centroid
    ChContactTriangleFieldXYZ triangle(n0, n1, n2, field);
    triangle.ContactForceLoadResidual_F(F, VNULL, ChVector3d(1.0 / 3, 1.0 / 3, 0), R);
    CheckResidual(R, off, F / 3);

    // Contact nodes: F on the free node only
    R.setZero();
    for (auto node : {n0, n1, n2}) {
        ChContactNodeFieldXYZ contact_node(node, field, nullptr);
        contact_node.ContactForceLoadResidual_F(F, VNULL, field->NodeData(node).GetPos(), R);
    }
    CheckResidual(R, off, F);
}

#endif
