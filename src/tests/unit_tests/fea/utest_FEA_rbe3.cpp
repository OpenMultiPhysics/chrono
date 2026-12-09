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
// Tests for the distributing (RBE3) coupling ChLinkNodeSetFrame.
//
// - Ring of n fixed nodes of radius R around a free reference body, with equal weights: a force F and a torque M_z on
//   the reference give the node forces F/n plus the tangential force M_z/(n R); a torque M_x gives f_i = (M_x/J_xx) x r_i
//   with J_xx = sum (y_i^2 + z_i^2) / n = R^2 / 2.
// - Cantilever strip of hexahedra: a force and a torque applied to a reference coupled to the tip nodes give the same
//   displacements as the distributed nodal forces f_i = w_i (F + (J^-1 M) x r_i) applied directly (no stiffening).
// - Free strip coupled to a light reference: the coupled system has the eigenvalues of the free strip, including the
//   six rigid body modes (the coupling removes the six degrees of freedom of the reference only).
// - Serialization: a link with unequal weights, written to an archive and read back with its nodes and reference,
//   restores the weights, offsets and constraints: in a new system it distributes the load as the original link did,
//   with the resultant F and moment M of the load.
//
// The static solves use the sparse LU solver: the rank threshold of the sparse QR solver is relative to the largest
// column of the unscaled saddle-point matrix (steel stiffness, ~1e10), which degrades the unit constraint columns.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <sstream>

#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChLinkNodeSetFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/serialization/ChArchiveBinary.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

TEST(FEA_rbe3, ring_force_distribution) {
    const int n = 8;
    const double R = 0.5;
    const ChVector3d center(1, 2, 3);
    const ChVector3d F(10, -20, 30);
    const ChVector3d M(5, 0, 40);

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    for (int i = 0; i < n; i++) {
        double a = CH_2PI * i / n;
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(center + ChVector3d(R * std::cos(a), R * std::sin(a), 0));
        node->SetFixed(true);
        mesh->AddNode(node);
        nodes.push_back(node);
    }

    auto reference = chrono_types::make_shared<ChBody>();
    reference->SetPos(center);
    sys.AddBody(reference);
    unsigned int acc = reference->AddAccumulator();
    reference->AccumulateForce(acc, F, center, false);
    reference->AccumulateTorque(acc, M, false);

    auto rbe3 = chrono_types::make_shared<ChLinkNodeSetFrame>();
    rbe3->Initialize(nodes, reference);
    sys.Add(rbe3);

    ASSERT_TRUE(sys.DoStaticLinear());

    // Reaction on the node set: the applied force and torque
    EXPECT_NEAR((rbe3->GetReactionForce() - F).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((rbe3->GetReactionTorque() - M).Length(), 0, 1e-9 * M.Length());

    ChVector3d f_sum = VNULL, m_sum = VNULL;
    for (int i = 0; i < n; i++) {
        ChVector3d r = nodes[i]->GetPos() - center;
        ChVector3d t = Vcross(ChVector3d(0, 0, 1), r) / R;  // tangential direction
        ChVector3d f_expected = F / n + t * (M.z() / (n * R)) + Vcross(ChVector3d(M.x() / (R * R / 2), 0, 0), r) / n;
        ChVector3d f = rbe3->GetNodeForce(i);
        EXPECT_NEAR((f - f_expected).Length(), 0, 1e-9 * F.Length()) << "node " << i;
        f_sum += f;
        m_sum += Vcross(r, f);
    }
    EXPECT_NEAR((f_sum - F).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((m_sum - M).Length(), 0, 1e-9 * M.Length());
}

TEST(FEA_rbe3, serialization) {
    const int n = 6;
    const double R = 0.5;
    const ChVector3d center(1, 2, 3);
    const ChVector3d F(10, -20, 30);
    const ChVector3d M(5, -8, 40);

    std::stringstream stream;
    std::vector<double> weights_in;
    std::vector<ChVector3d> forces;
    {
        ChSystemNSC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

        auto mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);
        std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
        std::vector<double> weights;
        for (int i = 0; i < n; i++) {
            double a = CH_2PI * i / n;
            auto node = chrono_types::make_shared<ChNodeFEAxyz>(center + ChVector3d(R * std::cos(a), R * std::sin(a), 0.1 * i));
            node->SetFixed(true);
            mesh->AddNode(node);
            nodes.push_back(node);
            weights.push_back(1.0 + i);
        }

        auto reference = chrono_types::make_shared<ChBody>();
        reference->SetPos(center);
        reference->SetRot(QuatFromAngleAxis(0.4, ChVector3d(1, 1, 0).GetNormalized()));
        sys.AddBody(reference);
        unsigned int acc = reference->AddAccumulator();
        reference->AccumulateForce(acc, F, center, false);
        reference->AccumulateTorque(acc, M, false);

        auto rbe3 = chrono_types::make_shared<ChLinkNodeSetFrame>();
        rbe3->Initialize(nodes, reference, weights);
        sys.Add(rbe3);
        ASSERT_TRUE(sys.DoStaticLinear());
        weights_in = rbe3->GetWeights();
        for (int i = 0; i < n; i++)
            forces.push_back(rbe3->GetNodeForce(i));

        ChArchiveOutBinary archive_out(stream);
        archive_out << CHNVP(rbe3);
    }

    std::shared_ptr<ChLinkNodeSetFrame> rbe3;
    ChArchiveInBinary archive_in(stream);
    archive_in >> CHNVP(rbe3);
    ASSERT_TRUE(rbe3);
    ASSERT_EQ(rbe3->GetNodes().size(), (size_t)n);
    ASSERT_EQ(rbe3->GetWeights().size(), (size_t)n);
    for (int i = 0; i < n; i++)
        EXPECT_DOUBLE_EQ(rbe3->GetWeights()[i], weights_in[i]);
    auto reference = std::dynamic_pointer_cast<ChBody>(rbe3->GetReferenceFrame());
    ASSERT_TRUE(reference);
    EXPECT_NEAR((reference->GetPos() - center).Length(), 0, 1e-12);

    // Load the restored link in a new system
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    for (auto& node : rbe3->GetNodes()) {
        node->SetFixed(true);
        mesh->AddNode(node);
    }
    sys.AddBody(reference);
    unsigned int acc = reference->AddAccumulator();
    reference->AccumulateForce(acc, F, center, false);
    reference->AccumulateTorque(acc, M, false);
    sys.Add(rbe3);
    ASSERT_TRUE(sys.DoStaticLinear());

    ChVector3d f_sum = VNULL, m_sum = VNULL;
    for (int i = 0; i < n; i++) {
        ChVector3d f = rbe3->GetNodeForce(i);
        EXPECT_NEAR((f - forces[i]).Length(), 0, 1e-9 * F.Length()) << "node " << i;
        f_sum += f;
        m_sum += Vcross(rbe3->GetNodes()[i]->GetPos() - center, f);
    }
    EXPECT_NEAR((f_sum - F).Length(), 0, 1e-9 * F.Length());
    EXPECT_NEAR((m_sum - M).Length(), 0, 1e-9 * M.Length());
}

// Cantilever strip of nx x 1 x 1 hexahedra along x, clamped at x = 0
struct Strip {
    Strip(ChSystem& sys, bool clamped) {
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
                    if (clamped && i == 0)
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

TEST(FEA_rbe3, cantilever_no_stiffening) {
    const ChVector3d F(100, 50, -200);
    const ChVector3d M(30, -10, 20);

    // Coupled model: load on a reference at an offset from the tip centroid
    ChSystemNSC sys1;
    sys1.SetGravitationalAcceleration(VNULL);
    sys1.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    Strip strip1(sys1, true);
    auto reference = chrono_types::make_shared<ChBody>();
    const ChVector3d ref_pos(1.1, 0.1, 0.025);
    reference->SetPos(ref_pos);
    sys1.AddBody(reference);
    unsigned int acc = reference->AddAccumulator();
    reference->AccumulateForce(acc, F, ref_pos, false);
    reference->AccumulateTorque(acc, M, false);
    auto rbe3 = chrono_types::make_shared<ChLinkNodeSetFrame>();
    rbe3->Initialize(strip1.tip, reference);
    sys1.Add(rbe3);
    ASSERT_TRUE(sys1.DoStaticLinear());

    // Equivalent nodal forces: the reference load moved to the centroid, then distributed
    ChSystemNSC sys2;
    sys2.SetGravitationalAcceleration(VNULL);
    sys2.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    Strip strip2(sys2, true);
    ChVector3d centroid = VNULL;
    for (auto& node : strip2.tip)
        centroid += node->GetPos() / (double)strip2.tip.size();
    ChVector3d Mc = M + Vcross(ref_pos - centroid, F);
    ChMatrix33d J;
    J.setZero();
    for (auto& node : strip2.tip) {
        ChVector3d r = node->GetPos() - centroid;
        J += (r.Length2() * ChMatrix33d::Identity() - r.eigen() * r.eigen().transpose()) / (double)strip2.tip.size();
    }
    ChVector3d mu = J.inverse() * Mc.eigen();
    for (auto& node : strip2.tip)
        node->SetForce((F + Vcross(mu, node->GetPos() - centroid)) / (double)strip2.tip.size());
    ASSERT_TRUE(sys2.DoStaticLinear());

    double umax = 0;
    for (size_t i = 0; i < strip2.nodes.size(); i++)
        umax = std::max(umax, (strip2.nodes[i]->GetPos() - strip2.nodes[i]->GetX0()).Length());
    ASSERT_GT(umax, 1e-7);
    for (size_t i = 0; i < strip1.nodes.size(); i++) {
        ChVector3d u1 = strip1.nodes[i]->GetPos() - strip1.nodes[i]->GetX0();
        ChVector3d u2 = strip2.nodes[i]->GetPos() - strip2.nodes[i]->GetX0();
        EXPECT_NEAR((u1 - u2).Length(), 0, 1e-8 * umax) << "node " << i;
    }
    // The node forces of the linear solve are those of the initial configuration, where the reference frame is the
    // absolute one; GetNodeForce rotates them with the current (deformed) reference, rotated by about 5e-5 rad
    for (size_t i = 0; i < strip1.tip.size(); i++) {
        ChVector3d f1 = reference->GetRotMat().transpose() * rbe3->GetNodeForce(i);
        EXPECT_NEAR((f1 - strip2.tip[i]->GetForce()).Length(), 0, 1e-8 * F.Length());
    }
}

TEST(FEA_rbe3, free_strip_eigenvalues) {
    // Free strip alone
    ChSystemNSC sys0;
    Strip strip0(sys0, false);
    sys0.Setup();
    sys0.Update();
    sys0.DescriptorPrepareInject();
    ChSparseMatrix K0s, M0s;
    sys0.GetStiffnessMatrix(K0s);
    sys0.GetMassMatrix(M0s);
    Eigen::MatrixXd K0(K0s), M0(M0s);
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eig0(K0, M0);
    Eigen::VectorXd lambda0 = eig0.eigenvalues();

    // Free strip coupled by RBE3 to a light free reference
    ChSystemNSC sys1;
    Strip strip1(sys1, false);
    auto reference = chrono_types::make_shared<ChBody>();
    reference->SetPos(ChVector3d(1.2, 0.1, 0.025));
    reference->SetMass(1e-12);
    reference->SetInertiaXX(ChVector3d(1e-15, 1e-15, 1e-15));
    sys1.AddBody(reference);
    auto rbe3 = chrono_types::make_shared<ChLinkNodeSetFrame>();
    rbe3->Initialize(strip1.tip, reference);
    sys1.Add(rbe3);
    sys1.Setup();
    sys1.Update();
    sys1.DescriptorPrepareInject();
    ChSparseMatrix Ks, Ms, Cqs;
    sys1.GetStiffnessMatrix(Ks);
    sys1.GetMassMatrix(Ms);
    sys1.GetConstraintJacobianMatrix(Cqs);
    Eigen::MatrixXd K(Ks), M(Ms), Cq(Cqs);
    ASSERT_EQ(Cq.rows(), 6);

    // Null space of Cq: the reference coordinates follow the node coordinates, q_ref = -Cq_ref^-1 * Cq_nodes * q_nodes
    int nv = (int)K.rows();
    int off_ref = (int)reference->Variables().GetOffset();
    std::vector<int> node_cols;
    for (int c = 0; c < nv; c++)
        if (c < off_ref || c >= off_ref + 6)
            node_cols.push_back(c);
    int nn = (int)node_cols.size();
    ASSERT_EQ(nn, (int)K0.rows());
    Eigen::MatrixXd Cq_ref = Cq.middleCols(off_ref, 6);
    Eigen::MatrixXd Cq_nodes(6, nn);
    for (int a = 0; a < nn; a++)
        Cq_nodes.col(a) = Cq.col(node_cols[a]);
    Eigen::FullPivLU<Eigen::MatrixXd> lu(Cq_ref);
    ASSERT_TRUE(lu.isInvertible());
    Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(nv, nn);
    for (int a = 0; a < nn; a++)
        Z(node_cols[a], a) = 1;
    Z.middleRows(off_ref, 6) = -lu.solve(Cq_nodes);

    Eigen::MatrixXd Kz = Z.transpose() * K * Z;
    Eigen::MatrixXd Mz = Z.transpose() * M * Z;
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eig1(Kz, Mz);
    Eigen::VectorXd lambda1 = eig1.eigenvalues();

    // Six rigid body modes, then the elastic modes of the free strip. The mass of the reference, carried by the tip
    // nodes through the coupling, lowers the eigenvalues of the modes localized at the tip in proportion to it (by 1.6e-6
    // for 1e-6 kg and 1e-9 kg m^2): with 1e-12 kg the shift is 1.6e-12.
    double lmax = lambda0.cwiseAbs().maxCoeff();
    for (int i = 0; i < 6; i++) {
        EXPECT_LT(std::abs(lambda0(i)), 1e-8 * lmax);
        EXPECT_LT(std::abs(lambda1(i)), 1e-8 * lmax);
    }
    for (int i = 6; i < nn; i++)
        EXPECT_NEAR(lambda1(i), lambda0(i), 1e-9 * lambda0(i)) << "mode " << i;
}
