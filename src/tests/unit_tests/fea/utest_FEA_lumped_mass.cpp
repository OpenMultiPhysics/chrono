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
// Unit test for the diagonal lumped mass of FEA elements, as used by the explicit
// integrators with SetDiagonalLumpingON().
//
// The default lumping of ChElementGeneric (HRZ diagonal scaling) must preserve the
// element mass for elements with a consistent mass matrix:
// - trilinear ANCF hexahedron (ChElementHexaANCF_3813): the diagonal of the
//   consistent mass matrix holds only 8/27 of the mass, the lumped mass of each
//   node must be m/8;
// - quadratic ANCF beam (ChElementBeamANCF_3333): the diagonal holds 4/5 of the
//   mass, the lumped masses of the end and middle nodes must be m/6 and 2m/3, and
//   the gradient coordinates are scaled by the same factor 5/4.
// Elements with a diagonal mass matrix (ChElementTetraCorot_4, ChElementBeamEuler)
// must keep it unchanged.
//
// =============================================================================

#include <vector>

#include "chrono/fea/ChBeamSectionEuler.h"
#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementBeamANCF_3333.h"
#include "chrono/fea/ChElementBeamEuler.h"
#include "chrono/fea/ChElementHexaANCF_3813.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChMaterialBeamANCF.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzDD.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/physics/ChSystemSMC.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Assemble the lumped mass of the system, after setting up the elements and the state offsets.
static ChVectorDynamic<> LumpedMass(ChSystem& sys, std::shared_ptr<ChMesh> mesh, double& err) {
    mesh->InitializePhase(ChPhysicsItem::InitPhase::STRUCTURE);
    sys.Setup();

    ChVectorDynamic<> Md(sys.GetNumCoordsVelLevel());
    Md.setZero();
    err = 0;
    sys.LoadLumpedMass_Md(Md, err, 1.0);
    return Md;
}

// Norm of the off-diagonal part of the element mass matrix.
static double OffDiagonalNorm(std::shared_ptr<ChElementBase> element) {
    ChMatrixDynamic<> M(element->GetNumCoordsPosLevel(), element->GetNumCoordsPosLevel());
    M.setZero();
    element->ComputeMmatrixGlobal(M);
    M.diagonal().setZero();
    return M.norm();
}

// Brick a x b x c with its first corner at p0.
static std::shared_ptr<ChElementHexaANCF_3813> AddHexa(std::shared_ptr<ChMesh> mesh,
                                                       std::shared_ptr<ChContinuumElastic> material,
                                                       const ChVector3d& p0,
                                                       double a,
                                                       double b,
                                                       double c,
                                                       std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes) {
    // node order of the trilinear shape functions
    const double corners[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    nodes.clear();
    for (const auto& corner : corners) {
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(p0 + ChVector3d(corner[0] * a, corner[1] * b, corner[2] * c));
        mesh->AddNode(node);
        nodes.push_back(node);
    }

    auto element = chrono_types::make_shared<ChElementHexaANCF_3813>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]);
    element->SetInertFlexVec(ChVector3d(a, b, c));
    element->SetMaterial(material);
    element->SetElemNum(0);
    element->SetMooneyRivlin(false);
    element->SetStockAlpha(0, 0, 0, 0, 0, 0, 0, 0, 0);
    mesh->AddElement(element);
    return element;
}

TEST(LumpedMass, HexaANCF_3813) {
    const double a = 0.3;
    const double b = 0.2;
    const double c = 0.1;
    const double rho = 1000;
    const double m = rho * a * b * c;

    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetDensity(rho);
    material->SetYoungModulus(1e7);
    material->SetPoissonRatio(0.3);

    // two disjoint elements, to check that the lumping error of the elements is accumulated
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes1, nodes2;
    auto element1 = AddHexa(mesh, material, ChVector3d(0, 0, 0), a, b, c, nodes1);
    auto element2 = AddHexa(mesh, material, ChVector3d(1, 0, 0), a, b, c, nodes2);

    double err;
    ChVectorDynamic<> Md = LumpedMass(sys, mesh, err);

    // each node gets m/8 in each direction, so that the element mass is preserved
    for (const auto& nodes : {nodes1, nodes2}) {
        double sum_x = 0;
        for (const auto& node : nodes) {
            unsigned int off = node->NodeGetOffsetVelLevel();
            for (int k = 0; k < 3; k++)
                EXPECT_NEAR(Md(off + k), m / 8, 1e-12 * m);
            sum_x += Md(off);
        }
        EXPECT_NEAR(sum_x, m, 1e-12 * m);
    }

    // the consistent mass matrix is not diagonal: the norm of its off-diagonal part is added for each element
    double offdiag = OffDiagonalNorm(element1);
    EXPECT_GT(offdiag, 0);
    EXPECT_NEAR(err, offdiag + OffDiagonalNorm(element2), 1e-12 * offdiag);
}

TEST(LumpedMass, BeamANCF_3333) {
    const double L = 0.5;
    const double h = 0.02;
    const double w = 0.03;
    const double rho = 7850;
    const double m = rho * L * h * w;

    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    auto nodeA = chrono_types::make_shared<ChNodeFEAxyzDD>(ChVector3d(0, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1));
    auto nodeB = chrono_types::make_shared<ChNodeFEAxyzDD>(ChVector3d(L, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1));
    auto nodeC = chrono_types::make_shared<ChNodeFEAxyzDD>(ChVector3d(L / 2, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1));
    mesh->AddNode(nodeA);
    mesh->AddNode(nodeB);
    mesh->AddNode(nodeC);

    auto material = chrono_types::make_shared<ChMaterialBeamANCF>(rho, 2e11, 0.3, 1.0, 1.0);
    auto element = chrono_types::make_shared<ChElementBeamANCF_3333>();
    element->SetNodes(nodeA, nodeB, nodeC);
    element->SetDimensions(L, h, w);
    element->SetMaterial(material);
    mesh->AddElement(element);

    double err;
    ChVectorDynamic<> Md = LumpedMass(sys, mesh, err);

    // quadratic shape functions along the axis: lumped masses m/6, m/6 and 2m/3
    const double expected[3] = {m / 6, m / 6, 2 * m / 3};
    const std::shared_ptr<ChNodeFEAxyzDD> nodes[3] = {nodeA, nodeB, nodeC};
    double sum_x = 0;
    for (int i = 0; i < 3; i++) {
        unsigned int off = nodes[i]->NodeGetOffsetVelLevel();
        for (int k = 0; k < 3; k++)
            EXPECT_NEAR(Md(off + k), expected[i], 1e-12 * m);
        sum_x += Md(off);
    }
    EXPECT_NEAR(sum_x, m, 1e-12 * m);

    // the diagonal of the consistent mass matrix holds 4/5 of the mass: the gradient coordinates are scaled by 5/4
    ChMatrixDynamic<> M(27, 27);
    M.setZero();
    element->ComputeMmatrixGlobal(M);
    for (int i = 0; i < 3; i++) {
        unsigned int off = nodes[i]->NodeGetOffsetVelLevel();
        for (int j = 3; j < 9; j++)
            EXPECT_NEAR(Md(off + j), 1.25 * M(9 * i + j, 9 * i + j), 1e-12 * m);
    }
    EXPECT_GT(err, 0);
}

TEST(LumpedMass, DiagonalMassUnchanged) {
    const double rho = 2700;

    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    // corotational tetrahedron: diagonal mass matrix, m/4 at each node
    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetDensity(rho);
    material->SetYoungModulus(7e10);
    material->SetPoissonRatio(0.3);

    std::vector<std::shared_ptr<ChNodeFEAxyz>> tnodes;
    for (const auto& p : {ChVector3d(0, 0, 0), ChVector3d(1, 0, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1)}) {
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(p);
        mesh->AddNode(node);
        tnodes.push_back(node);
    }
    auto tetra = chrono_types::make_shared<ChElementTetraCorot_4>();
    tetra->SetNodes(tnodes[0], tnodes[1], tnodes[2], tnodes[3]);
    tetra->SetMaterial(material);
    mesh->AddElement(tetra);

    // Euler beam (lumped mass mode): diagonal mass matrix, with rotational inertia
    auto section = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(0.02, 0.03, 7e10, 2.7e10, rho);
    section->SetConsistentMassMatrix(false);
    auto bnodeA = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(2, 0, 0)));
    auto bnodeB = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(2.4, 0.3, 0)));
    mesh->AddNode(bnodeA);
    mesh->AddNode(bnodeB);
    auto beam = chrono_types::make_shared<ChElementBeamEuler>();
    beam->SetNodes(bnodeA, bnodeB);
    beam->SetSection(section);
    mesh->AddElement(beam);

    double err;
    ChVectorDynamic<> Md = LumpedMass(sys, mesh, err);

    const double m_tetra = rho / 6;
    for (const auto& node : tnodes) {
        unsigned int off = node->NodeGetOffsetVelLevel();
        for (int k = 0; k < 3; k++)
            EXPECT_NEAR(Md(off + k), m_tetra / 4, 1e-12 * m_tetra);
    }

    ChMatrixDynamic<> M(12, 12);
    M.setZero();
    beam->ComputeMmatrixGlobal(M);
    const double m_beam = rho * 0.02 * 0.03 * 0.5;
    const std::shared_ptr<ChNodeFEAxyzrot> bnodes[2] = {bnodeA, bnodeB};
    for (int i = 0; i < 2; i++) {
        unsigned int off = bnodes[i]->NodeGetOffsetVelLevel();
        for (int k = 0; k < 3; k++)
            EXPECT_NEAR(Md(off + k), m_beam / 2, 1e-12 * m_beam);
        for (int j = 0; j < 6; j++)
            EXPECT_NEAR(Md(off + j), M(6 * i + j, 6 * i + j), 1e-12 * m_beam);
    }

    // exact lumping
    EXPECT_EQ(err, 0.0);
}
