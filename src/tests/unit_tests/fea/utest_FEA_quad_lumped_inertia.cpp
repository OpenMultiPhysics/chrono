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
// Unit tests for quadratic solid element HRZ positive-diagonal mass lumping and
// Reissner shell quarter-tile lumped rotary inertia:
//  1) ChElementTetraCorot_10: exact HRZ nodal weights (1/36 corner, 4/27 mid-edge),
//     strict positivity, total mass conservation, warped-element handling,
//     centroidal rotational inertia vs equal-node lumping and exact continuum,
//     and consistent Rayleigh alpha damping forces.
//  2) ChElementHexaCorot_20: exact HRZ nodal weights (7/248 corner, 2/31 mid-edge),
//     independence from reduced stiffness integration rule, strict positivity,
//     total mass conservation, warped-element handling, centroidal rotational
//     inertia, and consistent Rayleigh alpha damping forces.
//  3) ChElementShellReissner4: quarter-tile rotary inertia uses (Lx/2, Ly/2, h)
//     without dividing thickness^2 by 4, satisfying the parallel-axis theorem
//     for the exact solid rectangular plate inertia tensor.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaCorot_20.h"
#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChElementTetraCorot_10.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/physics/ChSystemNSC.h"

using namespace chrono;
using namespace chrono::fea;

TEST(QuadLumpedInertia, Tetra10_HRZ_MassAndInertia) {
    const double rho = 2500.0;
    const double alpha = 0.7;
    const ChVector3d X[10] = {
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0},  // corners
        {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.0, 0.5, 0.0},                   // edges 0-1, 1-2, 2-0
        {0.0, 0.0, 0.5}, {0.5, 0.0, 0.5}, {0.0, 0.5, 0.5},                   // edges 0-3, 1-3, 2-3
    };

    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto mat = chrono_types::make_shared<ChContinuumElastic>();
    mat->SetYoungModulus(1e7);
    mat->SetPoissonRatio(0.3);
    mat->SetDensity(rho);
    mat->SetRayleighDampingAlpha(alpha);
    mat->SetRayleighDampingBeta(0.0);

    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes(10);
    for (int i = 0; i < 10; ++i) {
        nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(X[i]);
        nodes[i]->SetPosDt(ChVector3d(0.1 * (i + 1), -0.05 * i, 0.02 * (i + 3)));
        mesh->AddNode(nodes[i]);
    }

    auto tet = chrono_types::make_shared<ChElementTetraCorot_10>();
    tet->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7], nodes[8], nodes[9]);
    tet->SetMaterial(mat);
    mesh->AddElement(tet);

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    ChMatrixDynamic<> M(30, 30);
    M.setZero();
    tet->ComputeMmatrixGlobal(M);

    // Pure diagonal and isotropic per node
    ChMatrixDynamic<> offdiag = M;
    offdiag.diagonal().setZero();
    EXPECT_DOUBLE_EQ(offdiag.cwiseAbs().maxCoeff(), 0.0);

    const double vol_exact = 1.0 / 6.0;
    const double m_exact = rho * vol_exact;
    double m_sum = 0.0;
    const ChVector3d com(0.25, 0.25, 0.25);
    double Izz_hrz = 0.0;
    for (int i = 0; i < 10; ++i) {
        const double mi = M(3 * i, 3 * i);
        EXPECT_GT(mi, 0.0);
        EXPECT_DOUBLE_EQ(M(3 * i + 1, 3 * i + 1), mi);
        EXPECT_DOUBLE_EQ(M(3 * i + 2, 3 * i + 2), mi);
        m_sum += mi;
        const double expected_w = (i < 4) ? (1.0 / 36.0) : (4.0 / 27.0);
        EXPECT_NEAR(mi / m_exact, expected_w, 1e-12);
        const ChVector3d r = X[i] - com;
        Izz_hrz += mi * (r.x() * r.x() + r.y() * r.y());
    }
    EXPECT_NEAR(m_sum, m_exact, 1e-12 * m_exact);

    // Exact continuum Izz = rho / 80 = (3/40)*m_exact; HRZ positive-diagonal gives (11/432)*rho = (11/72)*m_exact
    // (vs equal-node (3/80)*rho = +200%). Note: no positive-diagonal lumping on a single Tet10 can be below
    // (1/48)*rho = +66.67% because every node sits at distance^2 >= 1/8 from the centroid in the xy plane.
    const double Izz_exact = rho / 80.0;
    const double Izz_hrz_exact = (11.0 / 432.0) * rho;
    const double Izz_equal = 3.0 * Izz_exact;
    EXPECT_NEAR(Izz_hrz, Izz_hrz_exact, 1e-12 * Izz_hrz_exact);
    EXPECT_LT(std::abs(Izz_hrz - Izz_exact), std::abs(Izz_equal - Izz_exact));

    // Rayleigh alpha damping in ComputeInternalForces matches -alpha * M * v
    ChVectorDynamic<> Fi(30);
    tet->ComputeInternalForces(Fi);
    ChVectorDynamic<> v(30);
    for (int i = 0; i < 10; ++i)
        v.segment<3>(3 * i) = nodes[i]->GetPosDt().eigen();
    EXPECT_NEAR((Fi + alpha * M * v).norm(), 0.0, 1e-12 * (alpha * M * v).norm());

    // Warped mid-edge node keeps all masses strictly positive and conserves total mass.
    nodes[4]->SetX0(X[4] + ChVector3d(0.0, 0.08, 0.0));
    nodes[4]->SetPos(nodes[4]->GetX0());
    tet->ComputeMmatrixGlobal(M);
    double m_warped = 0.0;
    for (int i = 0; i < 10; ++i) {
        EXPECT_GT(M(3 * i, 3 * i), 0.0);
        m_warped += M(3 * i, 3 * i);
    }
    EXPECT_NEAR(m_warped, m_exact, 1e-12 * m_exact);
}

TEST(QuadLumpedInertia, Hex20_HRZ_MassAndInertia) {
    const double rho = 2700.0;
    const double alpha = 0.5;
    const double a = 0.4;
    const double b = 0.3;
    const double c = 0.2;

    const double corners[8][3] = {
        {0, 0, 0}, {a, 0, 0}, {a, b, 0}, {0, b, 0}, {0, 0, c}, {a, 0, c}, {a, b, c}, {0, b, c},
    };
    const int edges[12][2] = {
        {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
    };

    ChVector3d X[20];
    for (int i = 0; i < 8; ++i)
        X[i] = ChVector3d(corners[i][0], corners[i][1], corners[i][2]);
    for (int i = 0; i < 12; ++i)
        X[8 + i] = 0.5 * (X[edges[i][0]] + X[edges[i][1]]);

    for (bool reduced_stiffness : {false, true}) {
        ChSystemNSC sys;
        auto mesh = chrono_types::make_shared<ChMesh>();
        mesh->SetAutomaticGravity(false);
        sys.Add(mesh);

        auto mat = chrono_types::make_shared<ChContinuumElastic>();
        mat->SetYoungModulus(7e10);
        mat->SetPoissonRatio(0.3);
        mat->SetDensity(rho);
        mat->SetRayleighDampingAlpha(alpha);
        mat->SetRayleighDampingBeta(0.0);

        std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes(20);
        for (int i = 0; i < 20; ++i) {
            nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(X[i]);
            nodes[i]->SetPosDt(ChVector3d(0.03 * (i + 1), -0.02 * i, 0.01 * (i + 2)));
            mesh->AddNode(nodes[i]);
        }

        auto hex = chrono_types::make_shared<ChElementHexaCorot_20>();
        hex->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7], nodes[8], nodes[9], nodes[10], nodes[11], nodes[12], nodes[13], nodes[14],
                      nodes[15], nodes[16], nodes[17], nodes[18], nodes[19]);
        hex->SetMaterial(mat);
        if (reduced_stiffness)
            hex->SetReducedIntegrationRule();
        mesh->AddElement(hex);

        sys.Setup();
        sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

        ChMatrixDynamic<> M(60, 60);
        M.setZero();
        hex->ComputeMmatrixGlobal(M);

        ChMatrixDynamic<> offdiag = M;
        offdiag.diagonal().setZero();
        EXPECT_DOUBLE_EQ(offdiag.cwiseAbs().maxCoeff(), 0.0);

        const double m_exact = rho * a * b * c;
        const ChVector3d com(0.5 * a, 0.5 * b, 0.5 * c);
        double m_sum = 0.0;
        double Izz_hrz = 0.0;
        for (int i = 0; i < 20; ++i) {
            const double mi = M(3 * i, 3 * i);
            EXPECT_GT(mi, 0.0);
            EXPECT_DOUBLE_EQ(M(3 * i + 1, 3 * i + 1), mi);
            EXPECT_DOUBLE_EQ(M(3 * i + 2, 3 * i + 2), mi);
            m_sum += mi;
            const double expected_w = (i < 8) ? (7.0 / 248.0) : (2.0 / 31.0);
            EXPECT_NEAR(mi / m_exact, expected_w, 1e-12);
            const ChVector3d r = X[i] - com;
            Izz_hrz += mi * (r.x() * r.x() + r.y() * r.y());
        }
        EXPECT_NEAR(m_sum, m_exact, 1e-12 * m_exact);

        // Exact continuum Izz = (1/12)*m*(a^2+b^2); HRZ positive-diagonal gives (23/124)*m*(a^2+b^2)
        // (strictly closer than equal-node (1/5)*m*(a^2+b^2) = +140%).
        const double Izz_exact = (1.0 / 12.0) * m_exact * (a * a + b * b);
        const double Izz_hrz_exact = (23.0 / 124.0) * m_exact * (a * a + b * b);
        const double Izz_equal = (1.0 / 5.0) * m_exact * (a * a + b * b);
        EXPECT_NEAR(Izz_hrz, Izz_hrz_exact, 1e-12 * Izz_hrz_exact);
        EXPECT_LT(std::abs(Izz_hrz - Izz_exact), std::abs(Izz_equal - Izz_exact));

        // Rayleigh alpha damping in ComputeInternalForces matches -alpha * M * v
        ChVectorDynamic<> Fi(60);
        hex->ComputeInternalForces(Fi);
        ChVectorDynamic<> v(60);
        for (int i = 0; i < 20; ++i)
            v.segment<3>(3 * i) = nodes[i]->GetPosDt().eigen();
        EXPECT_NEAR((Fi + alpha * M * v).norm(), 0.0, 1e-12 * (alpha * M * v).norm());
    }
}

TEST(QuadLumpedInertia, ShellReissner4_QuarterTileRotaryInertia) {
    const double Lx = 0.2;
    const double Ly = 0.1;
    const double h = 0.05;  // thick enough that h^2 dominates Ly^2 / 4
    const double rho = 7800.0;
    const double total_mass = rho * Lx * Ly * h;
    const double node_mass = 0.25 * total_mass;

    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto nA = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(-0.5 * Lx, -0.5 * Ly, 0)));
    auto nB = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0.5 * Lx, -0.5 * Ly, 0)));
    auto nC = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0.5 * Lx, 0.5 * Ly, 0)));
    auto nD = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(-0.5 * Lx, 0.5 * Ly, 0)));
    mesh->AddNode(nA);
    mesh->AddNode(nB);
    mesh->AddNode(nC);
    mesh->AddNode(nD);

    auto mat = chrono_types::make_shared<ChMaterialShellReissnerIsothropic>(rho, 2e11, 0.3);
    auto shell = chrono_types::make_shared<ChElementShellReissner4>();
    shell->SetNodes(nA, nB, nC, nD);
    shell->AddLayer(h, 0.0, mat);
    mesh->AddElement(shell);

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    ChMatrixDynamic<> M(24, 24);
    M.setZero();
    shell->ComputeMmatrixGlobal(M);

    const double expected_Ixx = (1.0 / 12.0) * node_mass * (0.25 * Ly * Ly + h * h);
    const double expected_Iyy = (1.0 / 12.0) * node_mass * (0.25 * Lx * Lx + h * h);
    const double expected_Izz = (1.0 / 12.0) * node_mass * 0.25 * (Lx * Lx + Ly * Ly);

    for (int n = 0; n < 4; ++n) {
        const int off = 6 * n;
        EXPECT_NEAR(M(off + 0, off + 0), node_mass, 1e-12 * node_mass);
        EXPECT_NEAR(M(off + 3, off + 3), expected_Ixx, 1e-12 * expected_Ixx);
        EXPECT_NEAR(M(off + 4, off + 4), expected_Iyy, 1e-12 * expected_Iyy);
        EXPECT_NEAR(M(off + 5, off + 5), expected_Izz, 1e-12 * expected_Izz);
    }

    // Parallel-axis sum of the 4 quarter-tiles at (+/-Lx/4, +/-Ly/4, 0) equals the exact solid plate inertia.
    const double Ixx_total = 4.0 * (M(3, 3) + node_mass * std::pow(0.25 * Ly, 2));
    const double Iyy_total = 4.0 * (M(4, 4) + node_mass * std::pow(0.25 * Lx, 2));
    const double Izz_total = 4.0 * (M(5, 5) + node_mass * (std::pow(0.25 * Lx, 2) + std::pow(0.25 * Ly, 2)));
    EXPECT_NEAR(Ixx_total, (1.0 / 12.0) * total_mass * (Ly * Ly + h * h), 1e-12 * Ixx_total);
    EXPECT_NEAR(Iyy_total, (1.0 / 12.0) * total_mass * (Lx * Lx + h * h), 1e-12 * Iyy_total);
    EXPECT_NEAR(Izz_total, (1.0 / 12.0) * total_mass * (Lx * Lx + Ly * Ly), 1e-12 * Izz_total);
}
