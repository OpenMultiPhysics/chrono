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
// Unit tests for the Bullet convex-convex perturbation guard when collision
// shapes (e.g. mesh triangles or convex hulls) are offset far from their body
// or world origin:
//  - Small mesh triangles far from the body origin resting on a large floor box
//    must be identified as the smaller shape by local bounding-sphere radius
//    (not angular motion disc) so perturbation is skipped and each triangle
//    reports a single contact point.
//  - A small polyhedral box resting on a larger offset mesh triangle still
//    receives >= 3 perturbed manifold contacts across its bottom face.
//  - A non-polyhedral shape (cylinder) impacting small or large offset mesh
//    triangles skips perturbation, maintaining symmetric normal reaction and
//    zero spurious lateral force.
//  - A small convex hull cube far from its body origin resting on a large floor
//    box selects the small hull for perturbation and achieves >= 3 contacts.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <vector>

#include "chrono/collision/ChCollisionShapeConvexHull.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

class OffsetContactReporter : public ChContactContainer::ReportContactCallback {
  public:
    OffsetContactReporter(ChContactable* body, const ChVector3d& center_world) : m_body(body), m_center(center_world) {}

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
        if (contactobjA != m_body && contactobjB != m_body)
            return true;

        num_contacts++;
        min_dist = std::min(min_dist, distance);
        max_dist = std::max(max_dist, distance);

        const ChVector3d& p = (contactobjA == m_body) ? pA : pB;
        const ChVector3d rel = p - m_center;
        max_abs_dx = std::max(max_abs_dx, std::abs(rel.x()));
        max_abs_dy = std::max(max_abs_dy, std::abs(rel.y()));
        max_abs_dz = std::max(max_abs_dz, std::abs(rel.z()));

        ChVector3d f_world = plane_coord * react_forces;
        if (contactobjA == m_body)
            f_world = -f_world;
        total_force += f_world;
        return true;
    }

    int num_contacts = 0;
    double min_dist = 1e30;
    double max_dist = -1e30;
    double max_abs_dx = 0.0;
    double max_abs_dy = 0.0;
    double max_abs_dz = 0.0;
    ChVector3d total_force = VNULL;

  private:
    ChContactable* m_body;
    ChVector3d m_center;
};

// Flat square mesh of side 'size' in the plane z = 0, centered at 'offset', with n x n cells of two triangles each.
std::shared_ptr<ChTriangleMeshConnected> FlatMeshXY(double size, int n, const ChVector3d& offset) {
    auto mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            mesh->m_vertices.push_back(offset + ChVector3d(-size / 2 + i * size / n, -size / 2 + j * size / n, 0.0));
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            int a = j * (n + 1) + i;
            mesh->m_face_v_indices.push_back(ChVector3i(a, a + 1, a + n + 2));
            mesh->m_face_v_indices.push_back(ChVector3i(a, a + n + 2, a + n + 1));
        }
    }
    return mesh;
}

// Flat square mesh of side 'size' in the plane x = offset.x() with normal +X, centered at 'offset'.
std::shared_ptr<ChTriangleMeshConnected> FlatMeshYZ(double size, int n, const ChVector3d& offset) {
    auto mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            mesh->m_vertices.push_back(offset + ChVector3d(0.0, -size / 2 + i * size / n, -size / 2 + j * size / n));
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            int a = j * (n + 1) + i;
            mesh->m_face_v_indices.push_back(ChVector3i(a, a + 1, a + n + 2));
            mesh->m_face_v_indices.push_back(ChVector3i(a, a + n + 2, a + n + 1));
        }
    }
    return mesh;
}

void RunCylinderImpactOffsetMesh(double cyl_r, double cyl_h, double patch_size, int patch_n) {
    const double dt = 1e-3;
    const double swept = 0.002;
    const ChVector3d offset(20.0, 0.0, 0.0);

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetContactStiff(true);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    ChCollisionModel::SetDefaultSuggestedEnvelope(0.002);
    ChCollisionModel::SetDefaultSuggestedMargin(0.001);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e8f);
    mat->SetPoissonRatio(0.3f);
    mat->SetRestitution(0.05f);
    mat->SetFriction(0.3f);

    // Mesh vertices are placed far from the body origin (at offset = (20, 0, 0)).
    auto wall = chrono_types::make_shared<ChBody>();
    wall->SetFixed(true);
    wall->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, FlatMeshYZ(patch_size, patch_n, offset), false, false, swept));
    wall->EnableCollision(true);
    sys.Add(wall);

    auto cyl = chrono_types::make_shared<ChBodyEasyCylinder>(ChAxis::Z, cyl_r, cyl_h, 7800, false, true, mat);
    cyl->SetPos(offset + ChVector3d(cyl_r + swept - 1e-6, 0.0, 0.0));
    cyl->SetPosDt(ChVector3d(-2.0, 0.0, 0.0));
    sys.Add(cyl);

    double max_fx = 0.0;
    double max_abs_fy = 0.0;
    double max_abs_fz = 0.0;
    int max_contacts = 0;

    for (int step = 0; step < 15; ++step) {
        sys.DoStepDynamics(dt);
        auto reporter = chrono_types::make_shared<OffsetContactReporter>(cyl.get(), offset);
        sys.GetContactContainer()->ReportAllContacts(reporter);
        max_contacts = std::max(max_contacts, reporter->num_contacts);
        max_fx = std::max(max_fx, std::abs(reporter->total_force.x()));
        max_abs_fy = std::max(max_abs_fy, std::abs(reporter->total_force.y()));
        max_abs_fz = std::max(max_abs_fz, std::abs(reporter->total_force.z()));
    }

    EXPECT_GT(max_contacts, 0);
    EXPECT_GT(max_fx, 50.0);
    EXPECT_LT(max_abs_fy, 1e-5 * max_fx);
    EXPECT_LT(max_abs_fz, 0.005 * max_fx);
    EXPECT_NEAR(cyl->GetPos().y(), 0.0, 1e-7);
    EXPECT_NEAR(cyl->GetPos().z(), 0.0, 1e-5);
}

}  // namespace

TEST(BulletMeshPerturbation, OffsetSmallMeshOnBoxFloor) {
    const double depth = 1e-5;
    const int n = 4;
    const ChVector3d offset(20.0, 0.0, 0.0);

    for (double envelope : {0.03, 0.005}) {
        ChSystemNSC sys;
        sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
        ChCollisionModel::SetDefaultSuggestedEnvelope(envelope);
        ChCollisionModel::SetDefaultSuggestedMargin(0.002);
        auto mat = chrono_types::make_shared<ChContactMaterialNSC>();

        // Floor box centered at (20, 0, -0.1) so its local bounding radius (~2.83 m) is much larger than the
        // offset triangles (~0.04 m), whereas the triangles' world-origin angular motion disc is ~20.04 m.
        auto floor = chrono_types::make_shared<ChBodyEasyBox>(4.0, 4.0, 0.2, 1000, false, true, mat);
        floor->SetPos(offset + ChVector3d(0.0, 0.0, -0.1));
        floor->SetFixed(true);
        sys.Add(floor);

        // Small mesh plate placed far from its body origin at (20, 0, 0)
        auto plate = chrono_types::make_shared<ChBody>();
        plate->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, FlatMeshXY(0.2, n, offset), false, false, 0.0));
        plate->EnableCollision(true);
        plate->SetPos(ChVector3d(0.0, 0.0, -depth));
        sys.Add(plate);

        sys.GetCollisionSystem()->BindAll();
        for (int i = 0; i < 3; ++i)
            sys.ComputeCollisions();

        auto reporter = chrono_types::make_shared<OffsetContactReporter>(plate.get(), offset);
        sys.GetContactContainer()->ReportAllContacts(reporter);

        // Without perturbation of the mesh triangles, each triangle reports exactly one contact point.
        EXPECT_EQ(reporter->num_contacts, 2 * n * n);
        EXPECT_NEAR(reporter->min_dist, -depth, 1e-6);
        EXPECT_NEAR(reporter->max_dist, -depth, 1e-6);
        EXPECT_LE(reporter->max_abs_dx, 0.1 + 1e-5);
        EXPECT_LE(reporter->max_abs_dy, 0.1 + 1e-5);
    }
}

TEST(BulletMeshPerturbation, SmallBoxOnOffsetLargeMeshTriangle) {
    const double depth = 1e-5;
    const double L = 0.2;
    const ChVector3d offset(20.0, 0.0, 0.0);

    ChSystemNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    ChCollisionModel::SetDefaultSuggestedEnvelope(0.005);
    ChCollisionModel::SetDefaultSuggestedMargin(0.002);
    auto mat = chrono_types::make_shared<ChContactMaterialNSC>();

    // Large 4 x 4 flat mesh (2 triangles, local radius ~2.83 m) placed at offset (20, 0, 0)
    auto mesh_floor = chrono_types::make_shared<ChBody>();
    mesh_floor->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, FlatMeshXY(4.0, 1, offset), true, false, 0.0));
    mesh_floor->EnableCollision(true);
    mesh_floor->SetFixed(true);
    sys.Add(mesh_floor);

    // Small cube resting inside one of the large offset triangles (local radius ~0.18 m < 2.83 m)
    auto cube = chrono_types::make_shared<ChBodyEasyBox>(L, L, L, 1000, false, true, mat);
    cube->SetPos(offset + ChVector3d(0.8, -0.8, L / 2 - depth));
    sys.Add(cube);

    sys.GetCollisionSystem()->BindAll();
    for (int i = 0; i < 3; ++i)
        sys.ComputeCollisions();

    auto reporter = chrono_types::make_shared<OffsetContactReporter>(cube.get(), cube->GetPos());
    sys.GetContactContainer()->ReportAllContacts(reporter);

    // Polyhedral box is smaller by local bounding radius and still receives >= 3 perturbed manifold points.
    EXPECT_GE(reporter->num_contacts, 3);
    EXPECT_NEAR(reporter->min_dist, -depth, 1e-6);
    EXPECT_NEAR(reporter->max_dist, -depth, 1e-6);
    EXPECT_LE(reporter->max_abs_dx, L / 2 + 1e-5);
    EXPECT_LE(reporter->max_abs_dy, L / 2 + 1e-5);
}

TEST(BulletMeshPerturbation, CylinderImpactOffsetMesh) {
    // Case 1: triangles smaller than the cylinder by local radius (mesh at offset (20, 0, 0))
    RunCylinderImpactOffsetMesh(0.04, 0.08, 0.08, 2);
    // Case 2: triangles larger than the cylinder by local radius (non-polyhedral guard skips perturbation)
    RunCylinderImpactOffsetMesh(0.015, 0.03, 0.4, 2);
}

TEST(BulletMeshPerturbation, OffsetSmallConvexHullOnBoxFloor) {
    const double depth = 1e-5;
    const double L = 0.05;
    const ChVector3d offset(20.0, 0.0, 0.0);

    ChSystemNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    ChCollisionModel::SetDefaultSuggestedEnvelope(0.005);
    ChCollisionModel::SetDefaultSuggestedMargin(0.002);
    auto mat = chrono_types::make_shared<ChContactMaterialNSC>();

    auto floor = chrono_types::make_shared<ChBodyEasyBox>(2.0, 2.0, 0.2, 1000, false, true, mat);
    floor->SetPos(offset + ChVector3d(0.0, 0.0, -0.1));
    floor->SetFixed(true);
    sys.Add(floor);

    // Small convex hull cube defined with vertices offset far from its body origin.
    std::vector<ChVector3d> pts;
    for (int i = 0; i < 8; ++i) {
        pts.push_back(offset + ChVector3d((i & 1) ? L / 2 : -L / 2, (i & 2) ? L / 2 : -L / 2, (i & 4) ? L / 2 : -L / 2));
    }
    auto hull = chrono_types::make_shared<ChBody>();
    hull->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeConvexHull>(mat, pts));
    hull->EnableCollision(true);
    hull->SetPos(ChVector3d(0.0, 0.0, L / 2 - depth));
    sys.Add(hull);

    sys.GetCollisionSystem()->BindAll();
    for (int i = 0; i < 3; ++i)
        sys.ComputeCollisions();

    auto reporter = chrono_types::make_shared<OffsetContactReporter>(hull.get(), offset);
    sys.GetContactContainer()->ReportAllContacts(reporter);

    EXPECT_GE(reporter->num_contacts, 3);
    EXPECT_NEAR(reporter->min_dist, -depth, 1e-5);
    EXPECT_NEAR(reporter->max_dist, -depth, 1e-5);
    EXPECT_LE(reporter->max_abs_dx, L / 2 + 1e-5);
    EXPECT_LE(reporter->max_abs_dy, L / 2 + 1e-5);
    EXPECT_GT(std::max(reporter->max_abs_dx, reporter->max_abs_dy), L / 2 - 2 * 0.002);
}
