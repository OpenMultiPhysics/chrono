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
// Test for contacts of a mesh vertex shared by several triangles of an FEA contact surface (ChContactSurfaceMesh)
// with a box, for NSC and SMC.
//
// Each triangle of a mesh contact surface is a separate collision model and reports its own closest point, so a mesh
// vertex touching a box is reported by every triangle sharing it. The collision system must pass this vertex contact
// to the contact container only once: otherwise it is counted as several contacts (several identical unilateral
// constraints with NSC, several penalty forces with SMC).
//
// Six tetrahedra around a vertical axis share an apex node (mass m = 1 kg) that rests on a fixed box, so that 6
// boundary triangles meet at the apex. All other nodes are fixed, 5 cm or more above the apex (in the first two tests),
// so that the apex is the only point of the surface in contact. The elements are massless and practically without
// stiffness. After the apex has come to rest, there must be exactly one contact at the apex, carrying the weight of the
// node:
//    F_n = m g / s_apex,
// with s_apex the barycentric weight of the contact point at the apex. The contact point is offset from the apex by
// the sphere-swept radius r along the contact normal, so s_apex = 1 + r sin(a) / H, with a the inclination of the
// triangles and H their height at the apex (s_apex = 1.005 in the first two tests).
//
// The last test repeats the NSC case with triangles smaller than the sphere-swept radius (H = 0.89 mm, r = 1.5 mm),
// where the projection of the contact point onto the plane of a triangle is within r of all its edges. The vertex
// contact must still be recognized as such (s_apex = 1.38). The rim edges, 0.2 mm above the box, are then also within
// the contact envelope, with a positive gap; they are not counted.
//
// =============================================================================

#include <cmath>

#include "chrono/collision/ChCollisionModel.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSolverADMM.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChContactSurfaceMesh.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Count the contacts closer than a given distance and sum their normal forces
class ContactReporter : public ChContactContainer::ReportContactCallback {
  public:
    virtual bool OnReportContact(const ChVector3d& pA,
                                 const ChVector3d& pB,
                                 const ChMatrix33<>& plane_coord,
                                 double distance,
                                 double eff_radius,
                                 const ChVector3d& react_forces,
                                 const ChVector3d& react_torques,
                                 ChContactable* contactobjA,
                                 ChContactable* contactobjB,
                                 int constraint_offset) override {
        if (distance < max_distance) {
            num_contacts++;
            normal_force += std::abs(react_forces.x());
        }
        return true;
    }

    double max_distance = 0;
    int num_contacts = 0;
    double normal_force = 0;
};

// R: radius of the fan, z_rim: height of the rim above the apex, r: sphere-swept radius of the contact surface
static void RunVertexContact(ChSystem& sys, std::shared_ptr<ChContactMaterial> contact_mat, double h, double t_end, double R = 0.1, double z_rim = 0.05, double r = 0.001) {
    const double g = 9.81;
    const double m = 1;
    const int n_rim = 6;

    ChCollisionModel::SetDefaultSuggestedEnvelope(0.002);
    ChCollisionModel::SetDefaultSuggestedMargin(0.001);

    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

    // Fixed box with its top face at z = 0
    auto ground = chrono_types::make_shared<ChBodyEasyBox>(1, 1, 0.2, 1000, false, true, contact_mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    // Apex node touching the box, fixed rim nodes and top node above it
    auto mesh = chrono_types::make_shared<ChMesh>();
    auto apex = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, r));
    apex->SetMass(m);
    mesh->AddNode(apex);
    auto top = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, 2 * z_rim + r));
    top->SetFixed(true);
    mesh->AddNode(top);
    std::vector<std::shared_ptr<ChNodeFEAxyz>> rim;
    for (int i = 0; i < n_rim; i++) {
        double phi = CH_2PI * i / n_rim;
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(R * std::cos(phi), R * std::sin(phi), z_rim + r));
        node->SetFixed(true);
        mesh->AddNode(node);
        rim.push_back(node);
    }

    // Massless and practically unstressed tetrahedra (apex, rim, rim, top), so that the apex is held by the contact
    // alone. The bottom faces of their boundary form a fan of triangles around the apex.
    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(1);
    material->SetPoissonRatio(0.3);
    material->SetDensity(0);
    for (int i = 0; i < n_rim; i++) {
        std::shared_ptr<ChNodeFEAxyz> n[4] = {apex, rim[i], rim[(i + 1) % n_rim], top};
        ChVector3d e1 = n[1]->GetPos() - n[0]->GetPos();
        ChVector3d e2 = n[2]->GetPos() - n[0]->GetPos();
        ChVector3d e3 = n[3]->GetPos() - n[0]->GetPos();
        if (Vdot(Vcross(e1, e2), e3) < 0)
            std::swap(n[1], n[2]);
        auto element = chrono_types::make_shared<ChElementTetraCorot_4>();
        element->SetNodes(n[0], n[1], n[2], n[3]);
        element->SetMaterial(material);
        mesh->AddElement(element);
    }

    auto surface = chrono_types::make_shared<ChContactSurfaceMesh>(contact_mat);
    surface->DisableSelfCollisions(1);
    surface->AddFacesFromBoundary(*mesh, r);
    mesh->AddContactSurface(surface);
    sys.Add(mesh);

    while (sys.GetChTime() < t_end - h / 2)
        sys.DoStepDynamics(h);

    // Contacts at the apex (with small triangles, the rim edges are also within the contact envelope of the box)
    auto reporter = chrono_types::make_shared<ContactReporter>();
    reporter->max_distance = z_rim / 2;
    sys.GetContactContainer()->ReportAllContacts(reporter);

    // Barycentric weight of the apex at the contact point (in the final configuration)
    double dz = z_rim + r - apex->GetPos().z();
    double H = std::sqrt(std::pow(R * std::cos(CH_PI / n_rim), 2) + dz * dz);
    double sin_a = dz / H;
    double s_apex = 1 + r * sin_a / H;
    double F_expected = m * g / s_apex;

    std::cout << "contacts: " << reporter->num_contacts << "  normal force: " << reporter->normal_force << "  expected: " << F_expected << "  apex z: " << apex->GetPos().z()
              << std::endl;

    ASSERT_EQ(reporter->num_contacts, 1);
    ASSERT_NEAR(reporter->normal_force, F_expected, 0.01 * F_expected);
}

TEST(FEA_contact_mesh_vertex, NSC) {
    ChSystemNSC sys;
    // ADMM handles both the stiffness matrices of the elements and the unilateral contact constraints
    auto solver = chrono_types::make_shared<ChSolverADMM>(chrono_types::make_shared<ChSolverSparseLU>());
    solver->SetMaxIterations(500);
    solver->SetToleranceDual(1e-8);
    solver->SetTolerancePrimal(1e-8);
    sys.SetSolver(solver);
    auto contact_mat = chrono_types::make_shared<ChContactMaterialNSC>();
    contact_mat->SetFriction(0.3f);
    RunVertexContact(sys, contact_mat, 1e-3, 0.2);
}

TEST(FEA_contact_mesh_vertex, SMC) {
    ChSystemSMC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    auto contact_mat = chrono_types::make_shared<ChContactMaterialSMC>();
    contact_mat->SetYoungModulus(1e7f);
    contact_mat->SetFriction(0.3f);
    contact_mat->SetRestitution(0.2f);
    RunVertexContact(sys, contact_mat, 1e-4, 1.0);
}

TEST(FEA_contact_mesh_vertex, NSC_small_triangles) {
    ChSystemNSC sys;
    auto solver = chrono_types::make_shared<ChSolverADMM>(chrono_types::make_shared<ChSolverSparseLU>());
    solver->SetMaxIterations(500);
    solver->SetToleranceDual(1e-8);
    solver->SetTolerancePrimal(1e-8);
    sys.SetSolver(solver);
    auto contact_mat = chrono_types::make_shared<ChContactMaterialNSC>();
    contact_mat->SetFriction(0.3f);
    RunVertexContact(sys, contact_mat, 1e-3, 0.2, 0.001, 0.0002, 0.0015);
}
