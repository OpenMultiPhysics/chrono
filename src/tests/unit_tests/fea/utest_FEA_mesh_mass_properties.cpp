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
// Unit test for ChMesh::ComputeMassProperties with elements that do not implement ComputeNodalMass.
//
// ChMesh lumps the element masses at the nodes (ChNodeFEAbase::m_TotalMass) during its initialization, from
// ComputeNodalMass or, for elements that do not implement it (e.g. ChElementShellReissner4), from their mass matrix.
// ComputeMassProperties must report the mass of such elements as well, and must not discard the lumped nodal masses
// (used, e.g., as the mass of contactables on the mesh surface).
//
// Test: a flat 3x2 plate of ChElementShellReissner4 elements, side lengths Lx, Ly, thickness t, density rho.
// Expected: mass = rho*t*Lx*Ly, center of mass at the plate center, nodal masses summing to the plate mass.
//
// =============================================================================

#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/physics/ChSystemNSC.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

TEST(MeshMassProperties, ShellReissner4) {
    const double Lx = 0.6;
    const double Ly = 0.4;
    const double t = 0.01;
    const double rho = 7800;
    const int nx = 3;
    const int ny = 2;

    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes;
    for (int j = 0; j <= ny; j++) {
        for (int i = 0; i <= nx; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(i * Lx / nx, j * Ly / ny, 0)));
            mesh->AddNode(node);
            nodes.push_back(node);
        }
    }

    auto mat = chrono_types::make_shared<ChMaterialShellReissnerIsothropic>(rho, 2e11, 0.3);
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            auto element = chrono_types::make_shared<ChElementShellReissner4>();
            element->SetNodes(nodes[j * (nx + 1) + i], nodes[j * (nx + 1) + i + 1], nodes[(j + 1) * (nx + 1) + i + 1], nodes[(j + 1) * (nx + 1) + i]);
            element->AddLayer(t, 0, mat);
            mesh->AddElement(element);
        }
    }

    const double mass_exact = rho * t * Lx * Ly;

    double mass;
    ChVector3d com;
    ChMatrix33<> inertia;
    mesh->ComputeMassProperties(mass, com, inertia);

    EXPECT_NEAR(mass, mass_exact, 1e-12 * mass_exact);
    EXPECT_NEAR(com.x(), Lx / 2, 1e-12);
    EXPECT_NEAR(com.y(), Ly / 2, 1e-12);
    EXPECT_NEAR(com.z(), 0, 1e-12);

    // The lumped nodal masses are kept and sum to the mesh mass
    double nodal_mass = 0;
    for (auto& node : nodes) {
        EXPECT_GT(node->m_TotalMass, 0);
        nodal_mass += node->m_TotalMass;
    }
    EXPECT_NEAR(nodal_mass, mass_exact, 1e-12 * mass_exact);

    // A second evaluation gives the same result
    EXPECT_NEAR(mesh->ComputeMassProperties().mass, mass_exact, 1e-12 * mass_exact);
}
