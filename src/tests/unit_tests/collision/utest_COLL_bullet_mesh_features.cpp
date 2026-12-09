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
// Test for contacts at the vertices of rigid connected triangle meshes with the Bullet collision system.
//
// The Bullet collision system passes a contact at a vertex or an edge of a connected mesh to the contact container
// only once, also when several triangles sharing it report it (each triangle of a rigid mesh is a child of a compound
// shape with its own contact manifold, so a vertex in contact is reported by every triangle sharing it). The vertices of a rigid mesh are stored in the frame of
// its collision shape, and one mesh can be used by the collision shapes of several bodies, so a vertex contact of one
// body must not be taken for a repeated contact of the same vertex of another body.
//
// Two bodies share one mesh: a double pyramid of 6 triangles above and 6 below a hexagonal rim, with its lower apex
// at the origin of the mesh. Both bodies are translated and rotated about the vertical axis, rest on their lower apex
// on the same fixed box, and are guided by vertical prismatic joints. Each body must have exactly one contact, carrying
// its weight m g.
//
// A contact at an edge of a mesh whose normal is outside the normal cone of the edge (spanned by the normals of the two
// faces sharing it) is redundant: the contact point is over the interior of the neighboring face, which reports the
// actual contact. A sphere (R = 0.1 m) rests on a flat mesh of two triangles, its center over the first triangle at a
// distance d = 3 mm from the diagonal edge. The second triangle reports a contact at the edge, with a normal tilted by
// d / R = 0.03 rad and a gap of sqrt(R^2 + d^2) - R = 45 um (with SMC, a penetration if the sphere is deeper than
// d^2 / (2 R)). The sphere, on a vertical prismatic joint, must have exactly one contact, carrying its weight m g.
//
// =============================================================================

#include <cmath>
#include <limits>

#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSolverADMM.h"

#include "gtest/gtest.h"

using namespace chrono;

// Count the contacts of one body closer than a given distance and sum their normal forces
class BodyContactReporter : public ChContactContainer::ReportContactCallback {
  public:
    BodyContactReporter(ChContactable* body, double max_distance) : m_body(body), m_max_distance(max_distance) {}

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
        if ((contactobjA == m_body || contactobjB == m_body) && distance < m_max_distance) {
            num_contacts++;
            normal_force += std::abs(react_forces.x());
        }
        return true;
    }

    int num_contacts = 0;
    double normal_force = 0;

  private:
    ChContactable* m_body;
    double m_max_distance;
};

TEST(COLL_bullet_mesh_features, shared_mesh) {
    const double g = 9.81;
    const double m = 1;
    const double r = 0.001;  // sphere-swept radius of the mesh
    const double R = 0.1;    // radius of the rim
    const double z_rim = 0.05;
    const int n_rim = 6;

    ChCollisionModel::SetDefaultSuggestedEnvelope(0.002);
    ChCollisionModel::SetDefaultSuggestedMargin(0.001);

    ChSystemNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    auto solver = chrono_types::make_shared<ChSolverADMM>(chrono_types::make_shared<ChSolverSparseLU>());
    solver->SetMaxIterations(500);
    solver->SetToleranceDual(1e-8);
    solver->SetTolerancePrimal(1e-8);
    sys.SetSolver(solver);

    auto contact_mat = chrono_types::make_shared<ChContactMaterialNSC>();
    contact_mat->SetFriction(0.3f);

    // Fixed box with its top face at z = 0
    auto ground = chrono_types::make_shared<ChBodyEasyBox>(4, 2, 0.2, 1000, false, true, contact_mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    // Double pyramid with outward oriented faces: lower apex (0), upper apex (1), rim (2 ... n_rim + 1)
    auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    auto& vertices = trimesh->GetCoordsVertices();
    auto& faces = trimesh->GetIndicesVertices();
    vertices.push_back(ChVector3d(0, 0, 0));
    vertices.push_back(ChVector3d(0, 0, 2 * z_rim));
    for (int i = 0; i < n_rim; i++) {
        double phi = CH_2PI * i / n_rim;
        vertices.push_back(ChVector3d(R * std::cos(phi), R * std::sin(phi), z_rim));
    }
    for (int i = 0; i < n_rim; i++) {
        int a = 2 + i;
        int b = 2 + (i + 1) % n_rim;
        faces.push_back(ChVector3i(0, b, a));
        faces.push_back(ChVector3i(1, a, b));
    }

    // Two bodies with the same mesh, resting on the lower apex
    std::shared_ptr<ChBody> bodies[2];
    for (int k = 0; k < 2; k++) {
        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(m);
        body->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
        body->SetPos(ChVector3d(1.0 + 0.5 * k, 0.2, r));
        body->SetRot(QuatFromAngleZ(CH_PI / 7));
        auto shape = chrono_types::make_shared<ChCollisionShapeTriangleMesh>(contact_mat, trimesh, false, false, r);
        body->AddCollisionShape(shape);
        body->EnableCollision(true);
        sys.Add(body);

        auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
        guide->Initialize(body, ground, ChFrame<>(body->GetPos(), QUNIT));
        sys.Add(guide);

        bodies[k] = body;
    }

    const double h = 1e-3;
    while (sys.GetChTime() < 0.2 - h / 2)
        sys.DoStepDynamics(h);

    for (int k = 0; k < 2; k++) {
        // Contacts at the apex. The NSC container also holds separated contacts reported by Bullet (here at a rim
        // vertex, 5 cm above the box), which carry no force.
        auto reporter = chrono_types::make_shared<BodyContactReporter>(bodies[k].get(), z_rim / 2);
        sys.GetContactContainer()->ReportAllContacts(reporter);
        std::cout << "body " << k << "  contacts: " << reporter->num_contacts << "  normal force: " << reporter->normal_force << "  expected: " << m * g
                  << "  apex z: " << bodies[k]->GetPos().z() << std::endl;
        ASSERT_EQ(reporter->num_contacts, 1);
        ASSERT_NEAR(reporter->normal_force, m * g, 0.01 * m * g);
    }
}

TEST(COLL_bullet_mesh_features, sphere_near_edge) {
    const double g = 9.81;
    const double m = 1;
    const double r = 0.001;  // sphere-swept radius of the mesh
    const double R = 0.1;    // radius of the sphere
    const double d = 0.003;  // distance of the sphere center from the edge, in the plane of the mesh

    ChCollisionModel::SetDefaultSuggestedEnvelope(0.002);
    ChCollisionModel::SetDefaultSuggestedMargin(0.001);

    ChSystemNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    auto solver = chrono_types::make_shared<ChSolverADMM>(chrono_types::make_shared<ChSolverSparseLU>());
    solver->SetMaxIterations(500);
    solver->SetToleranceDual(1e-8);
    solver->SetTolerancePrimal(1e-8);
    sys.SetSolver(solver);

    auto contact_mat = chrono_types::make_shared<ChContactMaterialNSC>();
    contact_mat->SetFriction(0.3f);

    // Fixed flat mesh of two triangles, (-1,-1)-(1,-1)-(1,1) and (-1,-1)-(1,1)-(-1,1), in a translated and rotated body
    auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    auto& vertices = trimesh->GetCoordsVertices();
    auto& faces = trimesh->GetIndicesVertices();
    vertices.push_back(ChVector3d(-1, -1, 0));
    vertices.push_back(ChVector3d(1, -1, 0));
    vertices.push_back(ChVector3d(1, 1, 0));
    vertices.push_back(ChVector3d(-1, 1, 0));
    faces.push_back(ChVector3i(0, 1, 2));
    faces.push_back(ChVector3i(0, 2, 3));

    ChFrame<> frame(ChVector3d(0.3, -0.2, 0), QuatFromAngleZ(CH_PI / 5));
    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetPos(frame.GetPos());
    ground->SetRot(frame.GetRot());
    ground->SetFixed(true);
    ground->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(contact_mat, trimesh, false, false, r));
    ground->EnableCollision(true);
    sys.Add(ground);

    // Sphere over the first triangle, touching the mesh, at a distance d from the diagonal edge
    auto sphere = chrono_types::make_shared<ChBodyEasySphere>(R, 1000, false, true, contact_mat);
    sphere->SetMass(m);
    sphere->SetPos(frame.TransformPointLocalToParent(ChVector3d(d / CH_SQRT_2, -d / CH_SQRT_2, r + R)));
    sys.Add(sphere);

    auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
    guide->Initialize(sphere, ground, ChFrame<>(sphere->GetPos(), QUNIT));
    sys.Add(guide);

    const double h = 1e-3;
    while (sys.GetChTime() < 0.2 - h / 2)
        sys.DoStepDynamics(h);

    auto reporter = chrono_types::make_shared<BodyContactReporter>(sphere.get(), std::numeric_limits<double>::infinity());
    sys.GetContactContainer()->ReportAllContacts(reporter);
    std::cout << "contacts: " << reporter->num_contacts << "  normal force: " << reporter->normal_force << "  expected: " << m * g << std::endl;
    ASSERT_EQ(reporter->num_contacts, 1);
    ASSERT_NEAR(reporter->normal_force, m * g, 0.01 * m * g);
}
