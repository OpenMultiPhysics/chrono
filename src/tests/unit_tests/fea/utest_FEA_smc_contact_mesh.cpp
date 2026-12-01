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
// Test for SMC contacts of FEA contact surfaces: a mesh vertex or edge in contact must act once.
//
// Each triangle of a ChContactSurfaceMesh reports its own closest point, so a mesh vertex touching a box is reported
// by every triangle sharing it (up to 6 here). Without merging these contacts, the penalty stiffness and damping at
// the vertex are multiplied by that number, the explicit contact force is no longer resolved by the step, and the
// part gains energy at the impact.
//
// A soft block (0.3 x 0.08 x 0.08 m, 10 x 3 x 3 cells of ChElementTetraCorot_4 or ChElementHexaCorot_8, E = 2 MPa,
// no structural damping) is released 5 cm above a fixed box. The mechanical energy (kinetic + gravitational, with the
// lumped nodal masses) after the first contact must stay below the energy at release, for several step sizes and for
// restitution coefficients 0.2 and 1.
//
// =============================================================================

#include <cmath>
#include <tuple>

#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChContactSurfaceMesh.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Parameters: hexahedra (or tetrahedra), restitution coefficient, step size
class FEA_SMC_contact_mesh : public ::testing::TestWithParam<std::tuple<bool, double, double>> {};

TEST_P(FEA_SMC_contact_mesh, no_energy_gain) {
    bool hexa = std::get<0>(GetParam());
    double cr = std::get<1>(GetParam());
    double h = std::get<2>(GetParam());

    const double g = 9.81;
    const double rho = 1000;
    const double z0 = 0.05;
    const int nx = 10, ny = 3, nz = 3;
    const double L[3] = {0.3, 0.08, 0.08};
    const double d[3] = {L[0] / nx, L[1] / ny, L[2] / nz};

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);

    auto contact_mat = chrono_types::make_shared<ChContactMaterialSMC>();
    contact_mat->SetYoungModulus(1e7f);
    contact_mat->SetFriction(0.3f);
    contact_mat->SetRestitution((float)cr);

    auto ground = chrono_types::make_shared<ChBodyEasyBox>(2, 2, 0.2, 1000, false, true, contact_mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(2e6);
    material->SetPoissonRatio(0.3);
    material->SetDensity(rho);

    auto mesh = chrono_types::make_shared<ChMesh>();
    auto id = [&](int i, int j, int k) { return (k * (ny + 1) + j) * (nx + 1) + i; };
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    for (int k = 0; k <= nz; k++)
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                auto node = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(-0.15 + i * d[0], -0.04 + j * d[1], z0 + k * d[2]));
                mesh->AddNode(node);
                nodes.push_back(node);
            }
    for (int k = 0; k < nz; k++)
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                int c[8] = {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)};
                if (hexa) {
                    auto element = chrono_types::make_shared<ChElementHexaCorot_8>();
                    element->SetNodes(nodes[c[0]], nodes[c[1]], nodes[c[2]], nodes[c[3]], nodes[c[4]], nodes[c[5]], nodes[c[6]], nodes[c[7]]);
                    element->SetMaterial(material);
                    mesh->AddElement(element);
                    continue;
                }
                // 6 tetrahedra per cell, around the diagonal from corner 0 to corner 6
                int cb[8] = {c[0], c[1], c[3], c[2], c[4], c[5], c[7], c[6]};
                const int tets[6][4] = {{0, 1, 3, 7}, {0, 1, 7, 5}, {0, 5, 7, 4}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}};
                for (const auto& t : tets) {
                    int p[4] = {cb[t[0]], cb[t[1]], cb[t[2]], cb[t[3]]};
                    ChVector3d P0 = nodes[p[0]]->GetPos(), P1 = nodes[p[1]]->GetPos();
                    ChVector3d P2 = nodes[p[2]]->GetPos(), P3 = nodes[p[3]]->GetPos();
                    if (Vdot(Vcross(P1 - P0, P2 - P0), P3 - P0) < 0)
                        std::swap(p[1], p[2]);
                    auto element = chrono_types::make_shared<ChElementTetraCorot_4>();
                    element->SetNodes(nodes[p[0]], nodes[p[1]], nodes[p[2]], nodes[p[3]]);
                    element->SetMaterial(material);
                    mesh->AddElement(element);
                }
            }

    auto surface = chrono_types::make_shared<ChContactSurfaceMesh>(contact_mat);
    surface->AddFacesFromBoundary(*mesh, 0.002);
    mesh->AddContactSurface(surface);
    sys.Add(mesh);
    sys.Setup();

    // Mechanical energy with the lumped nodal masses
    double total_mass = 0;
    for (const auto& node : nodes)
        total_mass += node->m_TotalMass;
    ASSERT_NEAR(total_mass, rho * L[0] * L[1] * L[2], 1e-9);
    auto energy = [&]() {
        double E = 0;
        for (const auto& node : nodes)
            E += node->m_TotalMass * (0.5 * node->GetPosDt().Length2() + g * node->GetPos().z());
        return E;
    };
    double E0 = energy();

    // First impact and rebound
    bool touched = false;
    double E_max = -1e10;
    while (sys.GetChTime() < 0.2) {
        sys.DoStepDynamics(h);
        if (sys.GetNumContacts() > 0)
            touched = true;
        if (touched)
            E_max = std::max(E_max, energy());
    }

    std::cout << (hexa ? "hexahedra" : "tetrahedra") << "  cr = " << cr << "  h = " << h << ": energy at release " << E0 << "  max after contact " << E_max << std::endl;
    ASSERT_TRUE(touched);
    ASSERT_LT(E_max, E0);
}

INSTANTIATE_TEST_SUITE_P(FEA,
                         FEA_SMC_contact_mesh,
                         ::testing::Values(std::make_tuple(false, 0.2, 3e-4),
                                           std::make_tuple(false, 0.2, 2e-4),
                                           std::make_tuple(true, 0.2, 4e-4),
                                           std::make_tuple(true, 0.2, 3e-4),
                                           std::make_tuple(true, 0.2, 2e-4),
                                           std::make_tuple(true, 1.0, 4e-4),
                                           std::make_tuple(true, 1.0, 3.8e-4)));
