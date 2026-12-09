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
// Test for contacts of a sphere with a vertex or an edge shared by several triangles of a triangle mesh, with the
// Chrono::Multicore collision detection.
//
// The Multicore collision system splits a triangle mesh into independent triangles. A sphere resting on a vertex of the
// mesh touches all the triangles sharing that vertex (6 in the flat 4 x 4 grid used here), and a sphere resting on an
// interior edge touches the 2 triangles sharing it. In both cases there must be exactly one contact, carrying the
// weight m g of the sphere.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <tuple>

#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono_multicore/physics/ChSystemMulticore.h"

#include "gtest/gtest.h"

using namespace chrono;

// Parameters: contact method, sphere on a vertex (or on an edge)
class MeshContactTest : public ::testing::TestWithParam<std::tuple<ChContactMethod, bool>> {};

TEST_P(MeshContactTest, single_contact) {
    ChContactMethod method = std::get<0>(GetParam());
    bool on_vertex = std::get<1>(GetParam());

    const double g = 9.81;
    const double mass = 5;
    const double radius = 0.1;
    const double a = 0.25;  // grid spacing
    const int n = 4;        // number of grid cells per side

    std::unique_ptr<ChSystemMulticore> sys;
    std::shared_ptr<ChContactMaterial> material;
    if (method == ChContactMethod::SMC) {
        auto sysSMC = new ChSystemMulticoreSMC;
        sysSMC->GetSettings()->solver.contact_force_model = ChSystemSMC::Hooke;
        sysSMC->GetSettings()->solver.tangential_displ_mode = ChSystemSMC::OneStep;
        sysSMC->GetSettings()->solver.use_material_properties = false;
        sys.reset(sysSMC);
        auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
        mat->SetFriction(0.4f);
        mat->SetRestitution(0);
        mat->SetKn(2e4f);
        mat->SetGn(5e2f);
        mat->SetKt(0);
        mat->SetGt(0);
        material = mat;
    } else {
        auto sysNSC = new ChSystemMulticoreNSC;
        sysNSC->GetSettings()->solver.solver_mode = SolverMode::SLIDING;
        sysNSC->GetSettings()->solver.max_iteration_normal = 0;
        sysNSC->GetSettings()->solver.max_iteration_sliding = 100;
        sysNSC->GetSettings()->solver.max_iteration_spinning = 0;
        sysNSC->ChangeSolverType(SolverType::APGD);
        sys.reset(sysNSC);
        auto mat = chrono_types::make_shared<ChContactMaterialNSC>();
        mat->SetFriction(0.4f);
        mat->SetRestitution(0);
        material = mat;
    }
    sys->SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys->SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys->GetSettings()->solver.tolerance = 1e-5;
    sys->GetSettings()->collision.collision_envelope = 0.001;

    // Flat mesh in the plane z = 0: n x n cells of size a, each split into 2 triangles along the same diagonal, with
    // upward normals. An interior vertex is shared by 6 triangles, an interior edge by 2.
    auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    auto& vertices = trimesh->GetCoordsVertices();
    auto& faces = trimesh->GetIndicesVertices();
    for (int j = 0; j <= n; j++)
        for (int i = 0; i <= n; i++)
            vertices.push_back(ChVector3d((i - n / 2) * a, (j - n / 2) * a, 0));
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            int v00 = j * (n + 1) + i;
            int v10 = v00 + 1;
            int v01 = v00 + n + 1;
            int v11 = v01 + 1;
            faces.push_back(ChVector3i(v00, v10, v11));
            faces.push_back(ChVector3i(v00, v11, v01));
        }

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    ground->EnableCollision(true);
    ground->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(material, trimesh, true, false, 0.0));
    sys->AddBody(ground);

    // Sphere touching the mesh at the center vertex, or at the middle of an interior edge (not a diagonal)
    auto ball = chrono_types::make_shared<ChBody>();
    ball->SetMass(mass);
    ball->SetInertiaXX(0.4 * mass * radius * radius * ChVector3d(1, 1, 1));
    ball->SetPos(ChVector3d(on_vertex ? 0 : a / 2, 0, radius));
    ball->EnableCollision(true);
    ball->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(material, radius));
    sys->AddBody(ball);

    while (sys->GetChTime() < 1.0)
        sys->DoStepDynamics(1e-3);

    sys->GetContactContainer()->ComputeContactForces();
    double force = std::abs(ground->GetContactForce().z());
    std::cout << (method == ChContactMethod::NSC ? "NSC" : "SMC") << (on_vertex ? ", vertex" : ", edge") << ": contacts = " << sys->GetNumContacts() << "  force = " << force
              << "  weight = " << mass * g << std::endl;

    ASSERT_EQ(sys->GetNumContacts(), 1u);
    ASSERT_NEAR(force, mass * g, 1e-3 * mass * g);
}

INSTANTIATE_TEST_SUITE_P(ChronoMulticore,
                         MeshContactTest,
                         ::testing::Values(std::make_tuple(ChContactMethod::NSC, true),
                                           std::make_tuple(ChContactMethod::NSC, false),
                                           std::make_tuple(ChContactMethod::SMC, true),
                                           std::make_tuple(ChContactMethod::SMC, false)));

// Concave fold: a flat face (z = 0, x < 0) and a face rising at 10 degrees (x > 0) share the fold edge along Y. A sphere
// penetrating the flat face near the fold, with its center outside the rising face beyond the fold, touches the flat
// face in its interior and the rising face at the fold edge. The fold edge contact of the rising face is a separate
// contact (it is not covered by the face contact of the flat face, which lies below the rising face), so there must be
// 2 contacts.
TEST(ChronoMulticore, mesh_contact_concave_fold) {
    const double radius = 0.1;
    const double theta = 10 * CH_DEG_TO_RAD;
    const double c = 0.3 * std::cos(theta);
    const double s = 0.3 * std::sin(theta);

    ChSystemMulticoreNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));
    auto material = chrono_types::make_shared<ChContactMaterialNSC>();

    // Each face is a quad split into 2 triangles; one triangle of each face contains the fold edge
    auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    auto& vertices = trimesh->GetCoordsVertices();
    auto& faces = trimesh->GetIndicesVertices();
    vertices = {ChVector3d(-0.3, -0.3, 0), ChVector3d(0, -0.3, 0), ChVector3d(0, 0.3, 0), ChVector3d(-0.3, 0.3, 0), ChVector3d(c, -0.3, s), ChVector3d(c, 0.3, s)};
    faces = {ChVector3i(0, 1, 2), ChVector3i(0, 2, 3), ChVector3i(1, 4, 5), ChVector3i(1, 5, 2)};

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    ground->EnableCollision(true);
    ground->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(material, trimesh, true, false, 0.0));
    sys.AddBody(ground);

    // Sphere center 3 mm deep into the flat face and 1.4 mm deep at the fold edge; its projection on the plane of the
    // rising face falls outside that face (beyond the fold)
    ChVector3d center(-0.0175, 0, 0.097);
    ASSERT_LT(center.x() * std::cos(theta) + center.z() * std::sin(theta), 0);
    ASSERT_LT(std::hypot(center.x(), center.z()), radius);

    auto ball = chrono_types::make_shared<ChBody>();
    ball->SetMass(1);
    ball->SetInertiaXX(ChVector3d(0.004, 0.004, 0.004));
    ball->SetPos(center);
    ball->EnableCollision(true);
    ball->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(material, radius));
    sys.AddBody(ball);

    // Contacts found at the beginning of the step
    sys.DoStepDynamics(1e-4);
    std::cout << "concave fold: contacts = " << sys.GetNumContacts() << std::endl;
    ASSERT_EQ(sys.GetNumContacts(), 2u);
}
