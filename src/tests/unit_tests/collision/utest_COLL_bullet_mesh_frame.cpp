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
// Test for the frame of connected triangle mesh collision shapes with the Bullet collision system.
//
// A square plate made of two triangles (ChTriangleMeshConnected) is added to a fixed body with a collision shape frame
// that is translated and rotated with respect to the body frame (itself translated and rotated). The plate lies in the
// XY plane of the shape frame, so in world coordinates it passes through the origin of the composed frame
// X = X_body * X_shape, with the normal n = X.rot * (0, 0, 1). Every contact must be found on the plate placed by this
// frame:
// - a sphere (radius R) whose center is at the distance R - depth from the plate, above the point X * (u, v, 0), must
//   have one contact with distance -depth, normal along n, and contact point X * (u, v, 0) on the plate;
// - a tetrahedron mesh whose lower apex is at X * (u, v, 0) + gap * n, within the collision envelope (mesh-mesh contact,
//   triangle-triangle algorithm, which reports vertex-face contacts of meshes without thickness only before they
//   penetrate), must have a contact at its apex with distance gap and normal along n.
//
// =============================================================================

#include <cmath>
#include <string>
#include <vector>

#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/collision/ChCollisionShapeTriangleMesh.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"

#include "gtest/gtest.h"

using namespace chrono;

// Contacts of the given body: distance, normal and contact point on that body
class MeshContactReporter : public ChContactContainer::ReportContactCallback {
  public:
    MeshContactReporter(ChContactable* body) : m_body(body) {}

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
        if (contactobjA == m_body || contactobjB == m_body) {
            dist.push_back(distance);
            normal.push_back(plane_coord.GetAxisX());
            point.push_back(contactobjA == m_body ? pA : pB);
        }
        return true;
    }

    std::vector<double> dist;
    std::vector<ChVector3d> normal;
    std::vector<ChVector3d> point;

  private:
    ChContactable* m_body;
};

// Triangle mesh from vertices and faces, with the faces oriented away from the given interior point
static std::shared_ptr<ChTriangleMeshConnected> CreateMesh(const std::vector<ChVector3d>& vertices, const std::vector<ChVector3i>& faces, const ChVector3d& interior) {
    auto mesh = chrono_types::make_shared<ChTriangleMeshConnected>();
    mesh->m_vertices = vertices;
    for (auto f : faces) {
        const auto& p0 = vertices[f.x()];
        const auto& p1 = vertices[f.y()];
        const auto& p2 = vertices[f.z()];
        if (Vdot(Vcross(p1 - p0, p2 - p0), p0 - interior) < 0)
            f = ChVector3i(f.x(), f.z(), f.y());
        mesh->m_face_v_indices.push_back(f);
    }
    return mesh;
}

class BulletMeshFrame : public ::testing::Test {
  protected:
    BulletMeshFrame() : body_frame(ChVector3d(1, 2, 3), QuatFromAngleZ(CH_PI / 4)), shape_frame(ChVector3d(0.3, -0.2, 0.5), QuatFromAngleX(CH_PI / 3)) {
        sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
        mat = chrono_types::make_shared<ChContactMaterialNSC>();

        // Square plate of side 1 in the XY plane of the shape frame, normal +Z (interior point below the plate)
        auto plate_mesh = CreateMesh({{-0.5, -0.5, 0}, {0.5, -0.5, 0}, {0.5, 0.5, 0}, {-0.5, 0.5, 0}}, {{0, 1, 2}, {0, 2, 3}}, ChVector3d(0, 0, -1));
        plate = chrono_types::make_shared<ChBody>();
        plate->SetCoordsys(body_frame.GetCoordsys());
        plate->SetFixed(true);
        plate->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, plate_mesh, false, false), shape_frame);
        plate->EnableCollision(true);
        sys.Add(plate);

        // Plate frame in world coordinates
        frame = body_frame * shape_frame;
        n = frame.GetRotMat().GetAxisZ();
        p = frame.TransformPointLocalToParent(ChVector3d(0.1, -0.15, 0));
    }

    // Collide and check the contacts of the plate: all with the plate normal, the closest one with the distance
    // 'distance' at the point p on the plate
    void Check(double distance, double tol, const std::string& name) {
        sys.GetCollisionSystem()->BindAll();
        sys.ComputeCollisions();

        auto reporter = chrono_types::make_shared<MeshContactReporter>(plate.get());
        sys.GetContactContainer()->ReportAllContacts(reporter);

        std::cout << name << ": " << reporter->dist.size() << " contacts" << std::endl;
        ASSERT_GE(reporter->dist.size(), 1u);

        double min_dist = 1e30;
        ChVector3d min_point;
        for (size_t i = 0; i < reporter->dist.size(); i++) {
            std::cout << "  distance " << reporter->dist[i] << "  normal " << reporter->normal[i] << "  point " << reporter->point[i] << std::endl;
            ASSERT_NEAR(std::abs(reporter->normal[i].Dot(n)), 1.0, 1e-4);
            if (reporter->dist[i] < min_dist) {
                min_dist = reporter->dist[i];
                min_point = reporter->point[i];
            }
        }
        std::cout << "  expected distance " << distance << "  point " << p << std::endl;
        ASSERT_NEAR(min_dist, distance, tol);
        ASSERT_NEAR((min_point - p).Length(), 0.0, 1e-3);
    }

    ChSystemNSC sys;
    std::shared_ptr<ChContactMaterialNSC> mat;
    std::shared_ptr<ChBody> plate;
    ChFramed body_frame;
    ChFramed shape_frame;
    ChFramed frame;
    ChVector3d n;
    ChVector3d p;
};

TEST_F(BulletMeshFrame, sphere) {
    double R = 0.1;
    double depth = 2e-3;
    auto sphere = chrono_types::make_shared<ChBodyEasySphere>(R, 1000, false, true, mat);
    sphere->SetPos(p + (R - depth) * n);
    sys.Add(sphere);

    Check(-depth, 0.2 * depth, "sphere on plate");
}

TEST_F(BulletMeshFrame, tetrahedron) {
    // Tetrahedron with its apex at the origin of its mesh and its base at height h along +Z
    double h = 0.1;
    double r = 0.1;
    std::vector<ChVector3d> v = {{0, 0, 0}, {r, 0, h}, {-r / 2, r * std::sqrt(3.0) / 2, h}, {-r / 2, -r * std::sqrt(3.0) / 2, h}};
    auto tet_mesh = CreateMesh(v, {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 2, 3}}, ChVector3d(0, 0, 0.75 * h));

    // Apex at the distance gap from the plate, axis along the plate normal
    double gap = 2e-3;
    auto tet = chrono_types::make_shared<ChBody>();
    tet->SetCoordsys(p + gap * n, frame.GetRot());
    tet->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangleMesh>(mat, tet_mesh, false, false));
    tet->EnableCollision(true);
    sys.Add(tet);

    Check(gap, 1e-5, "tetrahedron on plate");
}
