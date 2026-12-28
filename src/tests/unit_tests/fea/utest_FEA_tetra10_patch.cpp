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
// Isoparametric curved patch test for ChElementTetraCorot_10.
//
// Verifies:
//  1) Curved, translated, and rigidly rotated 10-node quadratic tetrahedron
//     reproduces exact constant strain/stress (GetStrain/GetStress) and strain
//     energy 0.5 * u^T * K * u = V * w(eps) when Jacobian determinant is exact.
//  2) 6-tetrahedron curved mesh (Kuhn decomposition with perturbed interior
//     mid-edge node) recovers the exact linear displacement field and uniform
//     strain under DoStaticLinear().
//
// =============================================================================

#include <cmath>
#include <map>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaCorot_20.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChElementTetraCorot_10.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"

using namespace chrono;
using namespace chrono::fea;

TEST(ChElementTetraCorot_10, curved_patch_test) {
    // Affine map X = X0 + A * [r; s; t] of the reference tetrahedron, plus a planar
    // transverse curvature shift on mid-edge node 4 so Jacobian determinant remains
    // degree 1 in (r, s, t) and 4-point Gauss quadrature integrates the curved volume
    // and energy to quadrature precision.
    ChMatrix33<> A;
    A << 0.8, 0.15, 0.05,  //
        0.05, 0.7, 0.1,    //
        -0.04, 0.06, 0.9;
    ChVector3d X0(2.5, -1.3, 4.1);

    const ChVector3d xi[10] = {
        ChVector3d(0.0, 0.0, 0.0),  // 0
        ChVector3d(1.0, 0.0, 0.0),  // 1
        ChVector3d(0.0, 1.0, 0.0),  // 2
        ChVector3d(0.0, 0.0, 1.0),  // 3
        ChVector3d(0.5, 0.0, 0.0),  // 4 (0-1)
        ChVector3d(0.5, 0.5, 0.0),  // 5 (1-2)
        ChVector3d(0.0, 0.5, 0.0),  // 6 (2-0)
        ChVector3d(0.0, 0.0, 0.5),  // 7 (0-3)
        ChVector3d(0.5, 0.0, 0.5),  // 8 (1-3)
        ChVector3d(0.0, 0.5, 0.5),  // 9 (2-3)
    };

    const double c = 0.06;
    ChVector3d X[10];
    for (int i = 0; i < 10; i++)
        X[i] = X0 + A * xi[i];
    // Shift mid-edge 0-1 along A.col(1) to curve edge 0-1 while keeping det(J) linear:
    // X(r,s,t) = X0 + A * (r, s + 4*c*u*r, t) => det(J) = det(A) * (1 - 4*c*r), V = |det(A)|*(1 - c)/6
    X[4] += A.GetAxisY() * c;

    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    const double E = 2e11;
    const double nu = 0.3;
    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(E);
    material->SetPoissonRatio(nu);

    std::shared_ptr<ChNodeFEAxyz> nodes[10];
    for (int i = 0; i < 10; i++) {
        nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(X[i]);
        mesh->AddNode(nodes[i]);
    }

    auto element = chrono_types::make_shared<ChElementTetraCorot_10>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7], nodes[8], nodes[9]);
    element->SetMaterial(material);
    mesh->AddElement(element);
    element->ComputeStiffnessMatrix();

    // Constant symmetric strain field eps = G
    ChMatrix33<> G;
    G << 1.0e-4, 2.0e-5, -1.5e-5,  //
        2.0e-5, -5.0e-5, 3.0e-5,   //
        -1.5e-5, 3.0e-5, 4.0e-5;

    ChVectorDynamic<> u(30);
    for (int i = 0; i < 10; i++)
        u.segment(3 * i, 3) = (G * nodes[i]->GetX0()).eigen();

    // Verify strain energy against exact curved volume
    const double V_exact = std::abs(A.determinant()) * (1.0 - c) / 6.0;
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const double tr = G.trace();
    const double W_exact = V_exact * (0.5 * lambda * tr * tr + mu * G.cwiseProduct(G).sum());

    const ChMatrixDynamic<>& K = element->GetStiffnessMatrix();
    const double W_num = 0.5 * u.dot(K * u);
    EXPECT_NEAR(W_num, W_exact, 1e-6 * W_exact);

    // Apply constant strain + large rigid rotation Q and verify GetStrain()/GetStress()
    ChQuaternion<> Q = QuatFromAngleAxis(0.9, ChVector3d(0.3, -0.7, 0.65).GetNormalized());
    for (int i = 0; i < 10; i++) {
        nodes[i]->SetPos(Q.Rotate(nodes[i]->GetX0() + G * nodes[i]->GetX0()));
    }
    element->Update();

    const double pts[3][4] = {
        {0.25, 0.25, 0.25, 0.25},
        {0.55, 0.20, 0.15, 0.10},
        {0.10, 0.15, 0.45, 0.30},
    };
    for (int p = 0; p < 3; p++) {
        ChStrainTensor<> eps = element->GetStrain(pts[p][0], pts[p][1], pts[p][2], pts[p][3]);
        EXPECT_NEAR(eps.XX(), G(0, 0), 1e-12);
        EXPECT_NEAR(eps.YY(), G(1, 1), 1e-12);
        EXPECT_NEAR(eps.ZZ(), G(2, 2), 1e-12);
        EXPECT_NEAR(eps(3), 2.0 * G(1, 2), 1e-12);
        EXPECT_NEAR(eps(4), 2.0 * G(0, 2), 1e-12);
        EXPECT_NEAR(eps(5), 2.0 * G(0, 1), 1e-12);

        ChStressTensor<> sig = element->GetStress(pts[p][0], pts[p][1], pts[p][2], pts[p][3]);
        const double sig_xx_exact = lambda * tr + 2.0 * mu * G(0, 0);
        const double sig_yy_exact = lambda * tr + 2.0 * mu * G(1, 1);
        const double sig_zz_exact = lambda * tr + 2.0 * mu * G(2, 2);
        const double sig_yz_exact = 2.0 * mu * G(1, 2);
        const double sig_xz_exact = 2.0 * mu * G(0, 2);
        const double sig_xy_exact = 2.0 * mu * G(0, 1);
        const double tol = 1e-10 * E * 1e-4;
        EXPECT_NEAR(sig.XX(), sig_xx_exact, tol);
        EXPECT_NEAR(sig.YY(), sig_yy_exact, tol);
        EXPECT_NEAR(sig.ZZ(), sig_zz_exact, tol);
        EXPECT_NEAR(sig(3), sig_yz_exact, tol);
        EXPECT_NEAR(sig(4), sig_xz_exact, tol);
        EXPECT_NEAR(sig(5), sig_xy_exact, tol);
        EXPECT_NEAR(sig.GetYZ(), sig_yz_exact, tol);
        EXPECT_NEAR(sig.GetXZ(), sig_xz_exact, tol);
        EXPECT_NEAR(sig.GetXY(), sig_xy_exact, tol);
        ChMatrix33<> sig_mat;
        sig.ConvertToMatrix(sig_mat);
        EXPECT_NEAR(sig_mat(1, 2), sig_yz_exact, tol);
        EXPECT_NEAR(sig_mat(0, 2), sig_xz_exact, tol);
        EXPECT_NEAR(sig_mat(0, 1), sig_xy_exact, tol);
    }
}

TEST(ChElementTetraCorot_10, curved_mesh_static_patch_test) {
    // 6-tetrahedron Kuhn decomposition of [0,1]^3 sharing interior diagonal (0,0,0)-(1,1,1),
    // whose midpoint is shifted off-center so all 6 elements are curved while outer faces stay flat.
    const ChVector3d corners[8] = {
        {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
    };
    const int tets[6][4] = {
        {0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6},
    };

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(1e7);
    material->SetPoissonRatio(0.3);

    std::vector<std::shared_ptr<ChNodeFEAxyz>> corner_nodes(8);
    for (int i = 0; i < 8; i++) {
        corner_nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(corners[i] + ChVector3d(0.5, 0.5, 0.5));
        mesh->AddNode(corner_nodes[i]);
    }

    std::map<std::pair<int, int>, std::shared_ptr<ChNodeFEAxyz>> edge_nodes;
    auto get_mid = [&](int a, int b) {
        auto key = std::make_pair(std::min(a, b), std::max(a, b));
        auto it = edge_nodes.find(key);
        if (it != edge_nodes.end())
            return it->second;
        ChVector3d p = 0.5 * (corner_nodes[a]->GetX0() + corner_nodes[b]->GetX0());
        if (key.first == 0 && key.second == 6) {
            // Interior diagonal midpoint perturbed off-center -> 6 curved elements
            p += ChVector3d(0.04, -0.03, 0.02);
        }
        auto nd = chrono_types::make_shared<ChNodeFEAxyz>(p);
        mesh->AddNode(nd);
        edge_nodes[key] = nd;
        return nd;
    };

    std::vector<std::shared_ptr<ChElementTetraCorot_10>> elements;
    for (int e = 0; e < 6; e++) {
        int a = tets[e][0], b = tets[e][1], c = tets[e][2], d = tets[e][3];
        auto el = chrono_types::make_shared<ChElementTetraCorot_10>();
        el->SetNodes(corner_nodes[a], corner_nodes[b], corner_nodes[c], corner_nodes[d],  //
                     get_mid(a, b), get_mid(b, c), get_mid(c, a),                         //
                     get_mid(a, d), get_mid(b, d), get_mid(c, d));
        el->SetMaterial(material);
        mesh->AddElement(el);
        elements.push_back(el);
    }

    // Prescribe uniform isotropic dilation u = eps0 * X0 on all boundary nodes;
    // leave the perturbed interior diagonal midpoint node free.
    const double eps0 = 1e-4;
    for (auto& nd : corner_nodes) {
        nd->SetFixed(true);
        nd->SetPos(nd->GetX0() * (1.0 + eps0));
    }
    std::shared_ptr<ChNodeFEAxyz> interior_node;
    for (auto& kv : edge_nodes) {
        if (kv.first.first == 0 && kv.first.second == 6) {
            interior_node = kv.second;
        } else {
            kv.second->SetFixed(true);
            kv.second->SetPos(kv.second->GetX0() * (1.0 + eps0));
        }
    }
    ASSERT_TRUE(interior_node != nullptr);

    sys.DoStaticLinear();

    const ChVector3d u_expected = interior_node->GetX0() * eps0;
    const ChVector3d u_num = interior_node->GetPos() - interior_node->GetX0();
    EXPECT_NEAR((u_num - u_expected).Length(), 0.0, 1e-12);

    for (size_t e = 0; e < elements.size(); e++) {
        ChStrainTensor<> eps = elements[e]->GetStrain(0.25, 0.25, 0.25, 0.25);
        EXPECT_NEAR(eps.XX(), eps0, 1e-11) << "element " << e;
        EXPECT_NEAR(eps.YY(), eps0, 1e-11) << "element " << e;
        EXPECT_NEAR(eps.ZZ(), eps0, 1e-11) << "element " << e;
        EXPECT_NEAR(eps(3), 0.0, 1e-11) << "element " << e;
        EXPECT_NEAR(eps(4), 0.0, 1e-11) << "element " << e;
        EXPECT_NEAR(eps(5), 0.0, 1e-11) << "element " << e;
    }
}

namespace {

void CheckVoigtShearComponents(const ChStrainTensor<>& eps, const ChStressTensor<>& sig, const ChMatrix33<>& G, double E, double nu) {
    const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double mu = E / (2.0 * (1.0 + nu));
    const double tr = G.trace();
    // HexaCorot_8/20 approximate the corotational frame from face-centroid chords, introducing
    // O(|G|^2) ~ 1e-8 strain error (~1e-4 relative stress error) under combined shear, orders of
    // magnitude below any shear-component permutation (~5 MPa).
    const double eps_tol = 1e-8;
    const double tol = 2e-4 * E * 1e-4;

    EXPECT_NEAR(eps.XX(), G(0, 0), eps_tol);
    EXPECT_NEAR(eps.YY(), G(1, 1), eps_tol);
    EXPECT_NEAR(eps.ZZ(), G(2, 2), eps_tol);
    EXPECT_NEAR(eps(3), 2.0 * G(1, 2), eps_tol);
    EXPECT_NEAR(eps(4), 2.0 * G(0, 2), eps_tol);
    EXPECT_NEAR(eps(5), 2.0 * G(0, 1), eps_tol);

    const double sig_yz = 2.0 * mu * G(1, 2);
    const double sig_xz = 2.0 * mu * G(0, 2);
    const double sig_xy = 2.0 * mu * G(0, 1);
    EXPECT_NEAR(sig.XX(), lambda * tr + 2.0 * mu * G(0, 0), tol);
    EXPECT_NEAR(sig.YY(), lambda * tr + 2.0 * mu * G(1, 1), tol);
    EXPECT_NEAR(sig.ZZ(), lambda * tr + 2.0 * mu * G(2, 2), tol);
    EXPECT_NEAR(sig(3), sig_yz, tol);
    EXPECT_NEAR(sig(4), sig_xz, tol);
    EXPECT_NEAR(sig(5), sig_xy, tol);
    EXPECT_NEAR(sig.GetYZ(), sig_yz, tol);
    EXPECT_NEAR(sig.GetXZ(), sig_xz, tol);
    EXPECT_NEAR(sig.GetXY(), sig_xy, tol);

    ChMatrix33<> sig_mat;
    sig.ConvertToMatrix(sig_mat);
    EXPECT_NEAR(sig_mat(1, 2), sig_yz, tol);
    EXPECT_NEAR(sig_mat(0, 2), sig_xz, tol);
    EXPECT_NEAR(sig_mat(0, 1), sig_xy, tol);
}

}  // namespace

TEST(ChElementCorotVoigt, shear_component_order_all_solid_elements) {
    const double E = 2e11;
    const double nu = 0.3;
    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(E);
    material->SetPoissonRatio(nu);

    // Three distinct shear strains so any permutation of [YZ, XZ, XY] fails immediately.
    ChMatrix33<> G;
    G << 1.0e-4, 5.0e-5, -3.0e-5,  //
        5.0e-5, -4.0e-5, 2.0e-5,   //
        -3.0e-5, 2.0e-5, 6.0e-5;
    const ChQuaternion<> Q = QuatFromAngleAxis(0.75, ChVector3d(-0.4, 0.8, 0.45).GetNormalized());

    // ChElementTetraCorot_4
    {
        const ChVector3d X[4] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        std::shared_ptr<ChNodeFEAxyz> n[4];
        for (int i = 0; i < 4; ++i)
            n[i] = chrono_types::make_shared<ChNodeFEAxyz>(X[i]);
        auto el = chrono_types::make_shared<ChElementTetraCorot_4>();
        el->SetNodes(n[0], n[1], n[2], n[3]);
        el->SetMaterial(material);
        el->ComputeVolume();
        el->ComputeStiffnessMatrix();
        for (int i = 0; i < 4; ++i)
            n[i]->SetPos(Q.Rotate(n[i]->GetX0() + G * n[i]->GetX0()));
        el->Update();
        CheckVoigtShearComponents(el->GetStrain(), el->GetStress(), G, E, nu);
    }

    // ChElementHexaCorot_8
    {
        const double corners[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        std::shared_ptr<ChNodeFEAxyz> n[8];
        for (int i = 0; i < 8; ++i)
            n[i] = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(corners[i][0], corners[i][1], corners[i][2]));
        auto el = chrono_types::make_shared<ChElementHexaCorot_8>();
        el->SetNodes(n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
        el->SetMaterial(material);
        el->ComputeStiffnessMatrix();
        for (int i = 0; i < 8; ++i)
            n[i]->SetPos(Q.Rotate(n[i]->GetX0() + G * n[i]->GetX0()));
        el->Update();
        CheckVoigtShearComponents(el->GetStrain(0.2, -0.3, 0.4), el->GetStress(0.2, -0.3, 0.4), G, E, nu);
    }

    // ChElementHexaCorot_20
    {
        const double corners[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
        const int edges[12][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
        ChVector3d X[20];
        for (int i = 0; i < 8; ++i)
            X[i] = ChVector3d(corners[i][0], corners[i][1], corners[i][2]);
        for (int i = 0; i < 12; ++i)
            X[8 + i] = 0.5 * (X[edges[i][0]] + X[edges[i][1]]);
        std::shared_ptr<ChNodeFEAxyz> n[20];
        for (int i = 0; i < 20; ++i)
            n[i] = chrono_types::make_shared<ChNodeFEAxyz>(X[i]);
        auto el = chrono_types::make_shared<ChElementHexaCorot_20>();
        el->SetNodes(n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], n[10], n[11], n[12], n[13], n[14], n[15], n[16], n[17], n[18], n[19]);
        el->SetMaterial(material);
        el->ComputeStiffnessMatrix();
        for (int i = 0; i < 20; ++i)
            n[i]->SetPos(Q.Rotate(n[i]->GetX0() + G * n[i]->GetX0()));
        el->Update();
        CheckVoigtShearComponents(el->GetStrain(0.2, -0.3, 0.4), el->GetStress(0.2, -0.3, 0.4), G, E, nu);
    }
}
