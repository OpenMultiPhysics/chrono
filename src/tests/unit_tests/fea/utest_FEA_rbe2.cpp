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
// Tests for the rigid (RBE2) coupling ChLinkNodeSetFrameRigid.
//
// - Rigid motion: ChNodeFEAxyz and ChNodeFEAxyzrot nodes coupled to a reference that is then moved by a large
//   rotation and translation follow it exactly after a position assembly: x_i = p + R d_i, q_i = q q_0^* q_i0.
// - Component mask: with the y component (in the rotated reference axes) free, the mass-weighted position assembly
//   corrects the node positions along the reference x and z axes only.
// - Euler beam cantilever whose tip node is coupled to a reference at an offset a along the axis, loaded at the
//   reference by an axial force N, a transverse force P and a torque M: the tip carries M_B = M + P a, so
//       u_B = N L / (E A),  v_B = P L^3 / (3 E I) + M_B L^2 / (2 E I),  theta_B = P L^2 / (2 E I) + M_B L / (E I),
//   and the reference moves rigidly with the tip, v_ref = v_B + theta_B a.
// - Cantilever strip of hexahedra with the tip face coupled to a loaded reference: the coupling gives the same
//   solution as one ChLinkNodeFrame per node, transmits the load to the node set, keeps the tip face rigid, and is
//   stiffer than the statically equivalent distributed (RBE3) nodal forces.
// - Serialization: a link with ChNodeFEAxyz and ChNodeFEAxyzrot nodes and a free y component, written to an archive
//   and read back with its nodes and reference, restores the component mask, offsets and constraints: after a large
//   motion of the reference, the position assembly gives the x and z components of R^T (x_i - p) = d_i and the node
//   rotations q_i = q q_0^* q_i0 again.
//
// The solves use the sparse LU solver: the rank threshold of the sparse QR solver is relative to the largest column of
// the unscaled saddle-point matrix (steel stiffness, ~1e10), and it left the rigid coupling of the strip violated by 3 %
// of the displacements (6e-9 m against 2e-7 m), against 1e-14 m with LU.
//
// =============================================================================

#include <cmath>
#include <sstream>

#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChLinkNodeSetFrameRigid.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/serialization/ChArchiveBinary.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Rotation angle between two quaternions
static double RotationDistance(const ChQuaterniond& q1, const ChQuaterniond& q2) {
    return 2 * (q1.GetConjugate() * q2).GetVector().Length();
}

TEST(FEA_rbe2, rigid_motion) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    for (const auto& pos : {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0.5), ChVector3d(-0.5, 0.2, 1)}) {
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(pos);
        node->SetMass(1);
        mesh->AddNode(node);
        nodes.push_back(node);
    }
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes_rot;
    for (int i = 0; i < 2; i++) {
        ChFramed frame(ChVector3d(0.3 * i, -1, 0.2), QuatFromAngleAxis(0.4 + i, ChVector3d(1, -1, 2 * i).GetNormalized()));
        auto node = chrono_types::make_shared<ChNodeFEAxyzrot>(frame);
        node->SetMass(1);
        mesh->AddNode(node);
        nodes_rot.push_back(node);
    }

    auto reference = chrono_types::make_shared<ChBody>();
    reference->SetPos(ChVector3d(0.1, 0.2, 0.3));
    reference->SetRot(QuatFromAngleAxis(0.3, ChVector3d(0, 0, 1)));
    sys.AddBody(reference);

    auto rbe2 = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    rbe2->Initialize(nodes, nodes_rot, reference);
    sys.Add(rbe2);
    EXPECT_EQ(rbe2->GetNumConstraintsBilateral(), 3 * 3 + 2 * 6);

    // Initial configuration
    ChFramed ref0 = *reference;
    std::vector<ChVector3d> d(rbe2->GetNumNodes());
    for (size_t i = 0; i < nodes.size(); i++)
        d[i] = ref0.TransformPointParentToLocal(nodes[i]->GetPos());
    for (size_t j = 0; j < nodes_rot.size(); j++)
        d[nodes.size() + j] = ref0.TransformPointParentToLocal(nodes_rot[j]->GetPos());
    std::vector<ChQuaterniond> q0;
    for (auto& node : nodes_rot)
        q0.push_back(node->GetRot());

    // Large motion of the reference, then held fixed while the nodes are assembled
    reference->SetPos(ChVector3d(-0.4, 0.5, 1.2));
    reference->SetRot(QuatFromAngleAxis(1.0, ChVector3d(1, 2, 3).GetNormalized()) * ref0.GetRot());
    reference->SetFixed(true);
    auto flag = sys.DoAssembly(AssemblyAnalysis::Level::POSITION, 20, 1e-13, 0, 0);
    EXPECT_NE(flag, AssemblyAnalysis::ExitFlag::NOT_CONVERGED);

    ChQuaterniond dq = reference->GetRot() * ref0.GetRot().GetConjugate();
    for (size_t i = 0; i < nodes.size(); i++)
        EXPECT_NEAR((nodes[i]->GetPos() - reference->TransformPointLocalToParent(d[i])).Length(), 0, 1e-10) << "node " << i;
    for (size_t j = 0; j < nodes_rot.size(); j++) {
        EXPECT_NEAR((nodes_rot[j]->GetPos() - reference->TransformPointLocalToParent(d[nodes.size() + j])).Length(), 0, 1e-10) << "node " << j;
        EXPECT_NEAR(RotationDistance(nodes_rot[j]->GetRot(), dq * q0[j]), 0, 1e-10) << "node " << j;
    }
    EXPECT_NEAR(rbe2->GetConstraintViolation().lpNorm<Eigen::Infinity>(), 0, 1e-10);
}

TEST(FEA_rbe2, component_mask) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    for (const auto& pos : {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0.5), ChVector3d(-0.5, 0.2, 1)}) {
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(pos);
        node->SetMass(1);
        mesh->AddNode(node);
        nodes.push_back(node);
    }

    auto reference = chrono_types::make_shared<ChBody>();
    reference->SetRot(QuatFromAngleAxis(0.5, ChVector3d(1, 0, 0)));
    sys.AddBody(reference);

    auto rbe2 = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    rbe2->Initialize(nodes, reference);
    rbe2->SetConstrainedCoords(true, false, true);
    sys.Add(rbe2);
    EXPECT_EQ(rbe2->GetNumConstraintsBilateral(), 2 * 3);

    // Move the reference, then assemble: with equal node masses, the minimum-norm correction moves the nodes along the
    // constrained reference axes x and z only
    reference->SetPos(ChVector3d(0.2, -0.1, 0.3));
    reference->SetRot(QuatFromAngleAxis(0.8, ChVector3d(0, 1, 1).GetNormalized()) * reference->GetRot());
    reference->SetFixed(true);
    std::vector<ChVector3d> expected;
    for (size_t i = 0; i < nodes.size(); i++) {
        ChVector3d rho = reference->TransformPointParentToLocal(nodes[i]->GetPos());
        ChVector3d d = rbe2->GetNodeOffset(i);
        expected.push_back(nodes[i]->GetPos() + reference->TransformDirectionLocalToParent(ChVector3d(d.x() - rho.x(), 0, d.z() - rho.z())));
    }
    auto flag = sys.DoAssembly(AssemblyAnalysis::Level::POSITION, 20, 1e-13, 0, 0);
    EXPECT_NE(flag, AssemblyAnalysis::ExitFlag::NOT_CONVERGED);

    for (size_t i = 0; i < nodes.size(); i++)
        EXPECT_NEAR((nodes[i]->GetPos() - expected[i]).Length(), 0, 1e-10) << "node " << i;
}

TEST(FEA_rbe2, serialization) {
    std::stringstream stream;
    std::vector<ChVector3d> d;
    std::vector<ChQuaterniond> q0;
    ChQuaterniond ref_q0;
    {
        std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
        for (const auto& pos : {ChVector3d(1, 0, 0), ChVector3d(0, 1, 0.5), ChVector3d(-0.5, 0.2, 1)})
            nodes.push_back(chrono_types::make_shared<ChNodeFEAxyz>(pos));
        std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes_rot;
        for (int i = 0; i < 2; i++) {
            ChFramed frame(ChVector3d(0.3 * i, -1, 0.2), QuatFromAngleAxis(0.4 + i, ChVector3d(1, -1, 2 * i).GetNormalized()));
            nodes_rot.push_back(chrono_types::make_shared<ChNodeFEAxyzrot>(frame));
            q0.push_back(frame.GetRot());
        }

        auto reference = chrono_types::make_shared<ChBody>();
        reference->SetPos(ChVector3d(0.1, 0.2, 0.3));
        reference->SetRot(QuatFromAngleAxis(0.3, ChVector3d(0, 0, 1)));
        ref_q0 = reference->GetRot();

        auto rbe2 = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
        rbe2->Initialize(nodes, nodes_rot, reference);
        rbe2->SetConstrainedCoords(true, false, true);
        for (size_t i = 0; i < rbe2->GetNumNodes(); i++)
            d.push_back(rbe2->GetNodeOffset(i));

        ChArchiveOutBinary archive_out(stream);
        archive_out << CHNVP(rbe2);
    }

    std::shared_ptr<ChLinkNodeSetFrameRigid> rbe2;
    ChArchiveInBinary archive_in(stream);
    archive_in >> CHNVP(rbe2);
    ASSERT_TRUE(rbe2);
    ASSERT_EQ(rbe2->GetNodes().size(), (size_t)3);
    ASSERT_EQ(rbe2->GetNodesRot().size(), (size_t)2);
    EXPECT_TRUE(rbe2->IsConstrainedX() && !rbe2->IsConstrainedY() && rbe2->IsConstrainedZ());
    EXPECT_TRUE(rbe2->IsConstrainedRx() && rbe2->IsConstrainedRy() && rbe2->IsConstrainedRz());
    EXPECT_EQ(rbe2->GetNumConstraintsBilateral(), 3 * 2 + 2 * 5);
    for (size_t i = 0; i < rbe2->GetNumNodes(); i++)
        EXPECT_NEAR((rbe2->GetNodeOffset(i) - d[i]).Length(), 0, 1e-15) << "node " << i;
    auto reference = std::dynamic_pointer_cast<ChBody>(rbe2->GetReferenceFrame());
    ASSERT_TRUE(reference);
    EXPECT_NEAR(rbe2->GetConstraintViolation().lpNorm<Eigen::Infinity>(), 0, 1e-14);

    // Load the restored link in a new system, move the reference and assemble the nodes. The rotational inertia of a
    // ChNodeFEAxyzrot is zero unless set by elements, so all rotational components are constrained here: a free one
    // would leave the position assembly singular.
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    for (auto& node : rbe2->GetNodes()) {
        node->SetMass(1);
        mesh->AddNode(node);
    }
    for (auto& node : rbe2->GetNodesRot()) {
        node->SetMass(1);
        mesh->AddNode(node);
    }
    sys.AddBody(reference);
    sys.Add(rbe2);

    reference->SetPos(ChVector3d(-0.4, 0.5, 1.2));
    reference->SetRot(QuatFromAngleAxis(1.0, ChVector3d(1, 2, 3).GetNormalized()) * reference->GetRot());
    reference->SetFixed(true);
    auto flag = sys.DoAssembly(AssemblyAnalysis::Level::POSITION, 20, 1e-13, 0, 0);
    EXPECT_NE(flag, AssemblyAnalysis::ExitFlag::NOT_CONVERGED);

    // The y component in the reference frame is free: check x and z
    ChQuaterniond dq = reference->GetRot() * ref_q0.GetConjugate();
    for (size_t i = 0; i < rbe2->GetNumNodes(); i++) {
        size_t n = rbe2->GetNodes().size();
        ChVector3d pos = i < n ? rbe2->GetNodes()[i]->GetPos() : rbe2->GetNodesRot()[i - n]->GetPos();
        ChVector3d e = reference->TransformPointParentToLocal(pos) - d[i];
        EXPECT_NEAR(e.x(), 0, 1e-10) << "node " << i;
        EXPECT_NEAR(e.z(), 0, 1e-10) << "node " << i;
        if (i >= n)
            EXPECT_NEAR(RotationDistance(rbe2->GetNodesRot()[i - n]->GetRot(), dq * q0[i - n]), 0, 1e-10) << "node " << i;
    }
    EXPECT_NEAR(rbe2->GetConstraintViolation().lpNorm<Eigen::Infinity>(), 0, 1e-10);
}

TEST(FEA_rbe2, beam_tip_offset_load) {
    const double L = 1, a = 0.25;
    const double wy = 0.02, wz = 0.01, E = 2e11;
    const double EA = E * wy * wz, EI = E * wz * wy * wy * wy / 12;
    const double N = 2, P = 0.01, M = 0.005;  // small bending loads, to keep the rotations at about 1e-5

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);
    auto section = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(wy, wz, E, E / 2.6, 7800);
    ChBuilderBeamEuler builder;
    builder.BuildBeam(mesh, section, 4, ChVector3d(0, 0, 0), ChVector3d(L, 0, 0), ChVector3d(0, 1, 0));
    auto node_A = builder.GetLastBeamNodes().front();
    auto node_B = builder.GetLastBeamNodes().back();
    node_A->SetFixed(true);

    // Reference at an offset along the beam axis, with axes not aligned with the beam
    auto reference = chrono_types::make_shared<ChBody>();
    const ChVector3d ref_pos(L + a, 0, 0);
    const ChQuaterniond ref_rot = QuatFromAngleAxis(0.7, ChVector3d(1, 1, 0).GetNormalized());
    reference->SetPos(ref_pos);
    reference->SetRot(ref_rot);
    sys.AddBody(reference);
    const ChVector3d F(N, P, 0);
    const ChVector3d T(0, 0, M);
    unsigned int acc = reference->AddAccumulator();
    reference->AccumulateForce(acc, F, ref_pos, false);
    reference->AccumulateTorque(acc, T, false);

    auto rbe2 = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    rbe2->Initialize({}, {node_B}, reference);
    sys.Add(rbe2);
    ASSERT_TRUE(sys.DoStaticLinear());

    const double MB = M + P * a;
    const double uB = N * L / EA;
    const double vB = P * L * L * L / (3 * EI) + MB * L * L / (2 * EI);
    const double thB = P * L * L / (2 * EI) + MB * L / EI;

    ChVector3d dB = node_B->GetPos() - node_B->GetX0().GetPos();
    EXPECT_NEAR(dB.x(), uB, 1e-6 * uB);
    EXPECT_NEAR(dB.y(), vB, 1e-6 * vB);
    EXPECT_NEAR(dB.z(), 0, 1e-6 * vB);
    ChVector3d rB = 2 * (node_B->GetRot() * node_B->GetX0().GetRot().GetConjugate()).GetVector();
    EXPECT_NEAR(rB.z(), thB, 1e-6 * thB);

    // The reference moves rigidly with the tip
    ChVector3d dref = reference->GetPos() - ref_pos;
    ChVector3d rref = 2 * (reference->GetRot() * ref_rot.GetConjugate()).GetVector();
    EXPECT_NEAR(dref.x(), uB, 1e-6 * uB);
    EXPECT_NEAR(dref.y(), vB + thB * a, 1e-6 * vB);
    EXPECT_NEAR(dref.z(), 0, 1e-6 * vB);
    EXPECT_NEAR((rref - ChVector3d(0, 0, thB)).Length(), 0, 1e-6 * thB);

    // Reactions: the load on the node set, in the reference frame, and the force and torque on the tip node. The
    // linear solve gives them in the initial reference frame; GetNodeForce and GetNodeTorque rotate them with the
    // current reference (rotated by theta_B, about 1e-5 rad), so they are compared in the current reference frame.
    EXPECT_NEAR((rbe2->GetReactionForce() - ref_rot.RotateBack(F)).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((rbe2->GetReactionTorque() - ref_rot.RotateBack(T)).Length(), 0, 1e-9 * T.Length());
    ChMatrix33d RT = reference->GetRotMat().transpose();
    EXPECT_NEAR((RT * rbe2->GetNodeForce(0) - ref_rot.RotateBack(F)).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((RT * rbe2->GetNodeTorque(0) - ref_rot.RotateBack(ChVector3d(0, 0, MB))).Length(), 0, 1e-8 * MB);
}

// Cantilever strip of nx x 1 x 1 hexahedra along x, clamped at x = 0
struct Strip {
    Strip(ChSystem& sys) {
        auto material = chrono_types::make_shared<ChContinuumElastic>();
        material->SetYoungModulus(2e11);
        material->SetPoissonRatio(0.3);
        material->SetDensity(7800);

        mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);
        const int nx = 4;
        const double L = 1, W = 0.2, T = 0.05;
        auto id = [&](int i, int j, int k) { return (k * 2 + j) * (nx + 1) + i; };
        for (int k = 0; k <= 1; k++)
            for (int j = 0; j <= 1; j++)
                for (int i = 0; i <= nx; i++) {
                    auto node = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(i * L / nx, j * W, k * T));
                    if (i == 0)
                        node->SetFixed(true);
                    if (i == nx)
                        tip.push_back(node);
                    mesh->AddNode(node);
                    nodes.push_back(node);
                }
        for (int i = 0; i < nx; i++) {
            auto element = chrono_types::make_shared<ChElementHexaCorot_8>();
            element->SetNodes(nodes[id(i, 0, 0)], nodes[id(i + 1, 0, 0)], nodes[id(i + 1, 1, 0)], nodes[id(i, 1, 0)], nodes[id(i, 0, 1)], nodes[id(i + 1, 0, 1)],
                              nodes[id(i + 1, 1, 1)], nodes[id(i, 1, 1)]);
            element->SetMaterial(material);
            mesh->AddElement(element);
        }
    }

    std::shared_ptr<ChMesh> mesh;
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    std::vector<std::shared_ptr<ChNodeFEAxyz>> tip;
};

TEST(FEA_rbe2, cantilever_rigid_face) {
    // Small loads, so that the rotations (about 1e-6) stay at the linear level
    const ChVector3d F(1, 0.5, -2);
    const ChVector3d M(0.3, -0.1, 0.2);
    const ChVector3d ref_pos(1.1, 0.1, 0.025);

    auto make_reference = [&](ChSystem& sys) {
        auto reference = chrono_types::make_shared<ChBody>();
        reference->SetPos(ref_pos);
        sys.AddBody(reference);
        unsigned int acc = reference->AddAccumulator();
        reference->AccumulateForce(acc, F, ref_pos, false);
        reference->AccumulateTorque(acc, M, false);
        return reference;
    };

    // Rigid coupling of the tip face to the loaded reference
    ChSystemNSC sys1;
    sys1.SetGravitationalAcceleration(VNULL);
    sys1.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    Strip strip1(sys1);
    auto reference1 = make_reference(sys1);
    auto rbe2 = chrono_types::make_shared<ChLinkNodeSetFrameRigid>();
    rbe2->Initialize(strip1.tip, reference1);
    sys1.Add(rbe2);
    ASSERT_TRUE(sys1.DoStaticLinear());

    // Same coupling with one ChLinkNodeFrame per node
    ChSystemNSC sys2;
    sys2.SetGravitationalAcceleration(VNULL);
    sys2.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    Strip strip2(sys2);
    auto reference2 = make_reference(sys2);
    std::vector<std::shared_ptr<ChLinkNodeFrame>> links;
    for (auto& node : strip2.tip) {
        auto rbe2 = chrono_types::make_shared<ChLinkNodeFrame>();
        rbe2->Initialize(node, reference2);
        sys2.Add(rbe2);
        links.push_back(rbe2);
    }
    ASSERT_TRUE(sys2.DoStaticLinear());

    double umax = 0;
    for (auto& node : strip1.nodes)
        umax = std::max(umax, (node->GetPos() - node->GetX0()).Length());
    ASSERT_GT(umax, 1e-8);
    for (size_t i = 0; i < strip1.nodes.size(); i++) {
        ChVector3d u1 = strip1.nodes[i]->GetPos() - strip1.nodes[i]->GetX0();
        ChVector3d u2 = strip2.nodes[i]->GetPos() - strip2.nodes[i]->GetX0();
        EXPECT_NEAR((u1 - u2).Length(), 0, 1e-7 * umax) << "node " << i;
    }
    for (size_t i = 0; i < strip1.tip.size(); i++) {
        ChVector3d f2 = reference2->GetRotMat() * links[i]->GetReactionOnNode();
        EXPECT_NEAR((rbe2->GetNodeForce(i) - f2).Length(), 0, 1e-7 * F.Length()) << "node " << i;
    }

    // Load transmitted to the node set (the reference is not rotated initially)
    EXPECT_NEAR((rbe2->GetReactionForce() - F).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((rbe2->GetReactionTorque() - M).Length(), 0, 1e-9 * M.Length());
    ChVector3d f_sum = VNULL;
    for (size_t i = 0; i < strip1.tip.size(); i++)
        f_sum += reference1->GetRotMat().transpose() * rbe2->GetNodeForce(i);
    EXPECT_NEAR((f_sum - rbe2->GetReactionForce()).Length(), 0, 1e-12 * F.Length());

    // The tip face moves rigidly: (u_i - u_j) . (x_i - x_j) = 0 at the linear level
    for (size_t i = 0; i < strip1.tip.size(); i++) {
        for (size_t j = i + 1; j < strip1.tip.size(); j++) {
            ChVector3d dx = strip1.tip[i]->GetX0() - strip1.tip[j]->GetX0();
            ChVector3d du = (strip1.tip[i]->GetPos() - strip1.tip[i]->GetX0()) - (strip1.tip[j]->GetPos() - strip1.tip[j]->GetX0());
            EXPECT_NEAR(Vdot(du, dx), 0, 1e-6 * umax * dx.Length()) << "nodes " << i << ", " << j;
        }
    }

    // Distributed (RBE3) nodal forces with the same resultant: f_i = (F + (J^-1 Mc) x r_i) / n about the centroid
    ChSystemNSC sys3;
    sys3.SetGravitationalAcceleration(VNULL);
    sys3.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    Strip strip3(sys3);
    double n = (double)strip3.tip.size();
    ChVector3d centroid = VNULL;
    for (auto& node : strip3.tip)
        centroid += node->GetPos() / n;
    ChVector3d Mc = M + Vcross(ref_pos - centroid, F);
    ChMatrix33d J;
    J.setZero();
    for (auto& node : strip3.tip) {
        ChVector3d r = node->GetPos() - centroid;
        J += (r.Length2() * ChMatrix33d::Identity() - r.eigen() * r.eigen().transpose()) / n;
    }
    ChVector3d mu = J.inverse() * Mc.eigen();
    for (auto& node : strip3.tip)
        node->SetForce((F + Vcross(mu, node->GetPos() - centroid)) / n);
    ASSERT_TRUE(sys3.DoStaticLinear());

    // Compliance (work of the load): the rigid coupling stiffens the tip face
    ChVector3d rot1 = 2 * reference1->GetRot().GetVector();
    double work_rigid = Vdot(F, reference1->GetPos() - ref_pos) + Vdot(M, rot1);
    double work_distributed = 0;
    for (auto& node : strip3.tip)
        work_distributed += Vdot(node->GetForce(), node->GetPos() - node->GetX0());
    EXPECT_GT(work_rigid, 0);
    EXPECT_LT(work_rigid, work_distributed);
}
