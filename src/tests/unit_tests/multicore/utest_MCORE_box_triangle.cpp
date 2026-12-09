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
// Test for the contacts between a box and a triangle with the Chrono::Multicore collision detection.
//
// A box rests on (or is slightly penetrating, or is slightly above) a triangle in the plane z = 0 whose normal points
// up. The analytical (PRIMS) narrowphase, alone or as first stage of the hybrid algorithm, must report the contacts of
// the box face with the triangle, in both orders of the two shapes. The contact normal points from the first to the
// second shape, the contact points are on the bottom face of the box and on the triangle, and the depth is the
// (negative if overlapping) distance between them:
//   - the triangle is larger than the box face: the 4 box corners are in contact with the triangle face;
//   - the triangle is smaller than the box face: the 3 triangle vertices are in contact with the box face.
//
// Degenerate configurations must not produce invalid contacts: every reported contact must have a unit normal and
// finite points and depth, for a box on a triangle of zero area (collinear or coincident vertices), a small triangle
// lying exactly on the box face (coincident contact points), and two boxes exactly touching face to face.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "chrono/collision/ChCollisionShapeBox.h"
#include "chrono/collision/ChCollisionShapeTriangle.h"
#include "chrono/collision/multicore/ChNarrowphase.h"
#include "chrono_multicore/physics/ChSystemMulticore.h"

#include "gtest/gtest.h"

using namespace chrono;

// Contact information, as reported by the contact container
struct ContactRecord {
    ChVector3d pA;
    ChVector3d pB;
    ChVector3d normal;  // from the first to the second shape
    double depth;
    double eff_radius;
    ChBody* bodyA;
};

class ContactCollector : public ChContactContainer::ReportContactCallback {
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
        contacts.push_back({pA, pB, plane_coord.GetAxisX(), distance, eff_radius, dynamic_cast<ChBody*>(contactobjA)});
        return true;
    }

    std::vector<ContactRecord> contacts;
};

// Parameters: narrowphase algorithm, box created before the triangle (box is first shape) or after, triangle larger
// than the box face (else smaller), signed distance between the box and the triangle (negative if overlapping)
class BoxTriangleTest : public ::testing::TestWithParam<std::tuple<ChNarrowphase::Algorithm, bool, bool, double>> {};

TEST_P(BoxTriangleTest, face_contacts) {
    ChNarrowphase::Algorithm algorithm = std::get<0>(GetParam());
    bool box_first = std::get<1>(GetParam());
    bool large_triangle = std::get<2>(GetParam());
    double depth = std::get<3>(GetParam());

    const double h = 0.1;  // box half-size
    const double tol = 1e-6;

    ChSystemMulticoreNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));
    sys.GetSettings()->collision.narrowphase_algorithm = algorithm;
    sys.GetSettings()->collision.collision_envelope = 0.001;
    auto material = chrono_types::make_shared<ChContactMaterialNSC>();

    // Triangle in the plane z = 0, counter-clockwise when seen from above (normal in the +Z direction). The large
    // triangle contains the footprint of the box, the small one is contained in it.
    ChVector3d v0(-1, -1, 0), v1(1, -1, 0), v2(0, 1, 0);
    ChVector3d box_center_xy(0, -0.3, 0);
    if (!large_triangle) {
        v0 = ChVector3d(-0.05, -0.05, 0);
        v1 = ChVector3d(+0.05, -0.05, 0);
        v2 = ChVector3d(0, +0.05, 0);
        box_center_xy = ChVector3d(0, 0, 0);
    }

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    ground->EnableCollision(true);
    ground->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangle>(material, v0, v1, v2));

    // Box above the triangle, its bottom face at z = depth
    auto box = chrono_types::make_shared<ChBody>();
    box->SetMass(1);
    box->SetInertiaXX(ChVector3d(0.01, 0.01, 0.01));
    box->SetPos(box_center_xy + ChVector3d(0, 0, h + depth));
    box->EnableCollision(true);
    box->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeBox>(material, 2 * h, 2 * h, 2 * h));

    // The two shapes are paired in the order in which their bodies were added to the system
    if (box_first) {
        sys.AddBody(box);
        sys.AddBody(ground);
    } else {
        sys.AddBody(ground);
        sys.AddBody(box);
    }

    // Contacts found at the beginning of the step
    sys.DoStepDynamics(1e-5);
    auto collector = chrono_types::make_shared<ContactCollector>();
    sys.GetContactContainer()->ReportAllContacts(collector);
    const auto& contacts = collector->contacts;

    // Expected contact points, in the plane of the box face: box corners or triangle vertices
    std::vector<ChVector3d> xy;
    if (large_triangle) {
        xy = {box_center_xy + ChVector3d(-h, -h, 0), box_center_xy + ChVector3d(+h, -h, 0), box_center_xy + ChVector3d(+h, +h, 0), box_center_xy + ChVector3d(-h, +h, 0)};
    } else {
        xy = {v0, v1, v2};
    }

    ASSERT_EQ(contacts.size(), xy.size());

    for (const auto& c : contacts) {
        // The normal points from the first to the second shape, that is from the box to the triangle (-Z) if the box
        // is first and from the triangle to the box (+Z) otherwise
        bool box_is_A = (c.bodyA == box.get());
        ASSERT_EQ(box_is_A, box_first);
        ChVector3d normal_expected(0, 0, box_is_A ? -1 : +1);
        ASSERT_NEAR((c.normal - normal_expected).Length(), 0, tol);

        // The distance is the signed distance between the two contact points along the normal
        ASSERT_NEAR(c.depth, depth, tol);
        ASSERT_NEAR((c.pB - c.pA).Dot(c.normal), c.depth, tol);

        // The contact point on the box is on its bottom face, the other one on the triangle
        const ChVector3d& p_box = box_is_A ? c.pA : c.pB;
        const ChVector3d& p_tri = box_is_A ? c.pB : c.pA;
        ASSERT_NEAR(p_box.z(), depth, tol);
        ASSERT_NEAR(p_tri.z(), 0, tol);
        ASSERT_NEAR(p_box.x(), p_tri.x(), tol);
        ASSERT_NEAR(p_box.y(), p_tri.y(), tol);

        // Contact at a box corner or a triangle vertex, each one reported once
        int count = 0;
        for (const auto& p : xy) {
            if (std::abs(p_tri.x() - p.x()) < tol && std::abs(p_tri.y() - p.y()) < tol)
                count++;
        }
        ASSERT_EQ(count, 1);

        ASSERT_NEAR(c.eff_radius, ChNarrowphase::GetDefaultEdgeRadius(), tol);
    }

    for (size_t i = 0; i < contacts.size(); i++) {
        for (size_t j = i + 1; j < contacts.size(); j++) {
            const auto& pi = (contacts[i].bodyA == box.get()) ? contacts[i].pA : contacts[i].pB;
            const auto& pj = (contacts[j].bodyA == box.get()) ? contacts[j].pA : contacts[j].pB;
            ASSERT_GT((pi - pj).Length(), 1e-3);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(ChronoMulticore,
                         BoxTriangleTest,
                         ::testing::Combine(::testing::Values(ChNarrowphase::Algorithm::PRIMS, ChNarrowphase::Algorithm::HYBRID),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Values(-0.005, +0.0005)));

// Check that all contacts reported for the given bodies have a unit normal and finite points and depth
static void CheckFiniteContacts(ChNarrowphase::Algorithm algorithm, const std::vector<std::shared_ptr<ChBody>>& bodies, const std::string& name) {
    ChSystemMulticoreNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));
    sys.GetSettings()->collision.narrowphase_algorithm = algorithm;
    sys.GetSettings()->collision.collision_envelope = 0.001;
    for (const auto& body : bodies)
        sys.AddBody(body);

    sys.DoStepDynamics(1e-5);
    auto collector = chrono_types::make_shared<ContactCollector>();
    sys.GetContactContainer()->ReportAllContacts(collector);

    std::cout << name << (algorithm == ChNarrowphase::Algorithm::PRIMS ? " (PRIMS)" : " (HYBRID)") << ": " << collector->contacts.size() << " contacts" << std::endl;
    for (const auto& c : collector->contacts) {
        ASSERT_TRUE(std::isfinite(c.normal.x()) && std::isfinite(c.normal.y()) && std::isfinite(c.normal.z()));
        ASSERT_NEAR(c.normal.Length(), 1.0, 1e-6);
        ASSERT_TRUE(std::isfinite(c.depth));
        ASSERT_TRUE(std::isfinite(c.pA.Length()) && std::isfinite(c.pB.Length()));
    }
    for (const auto& body : bodies)
        ASSERT_TRUE(std::isfinite(body->GetPos().Length()) && std::isfinite(body->GetRot().Length()));
}

TEST(ChNarrowphasePRIMS, degenerate_contacts) {
    const double h = 0.1;  // box half-size
    auto material = chrono_types::make_shared<ChContactMaterialNSC>();

    auto make_box = [&](const ChVector3d& pos) {
        auto box = chrono_types::make_shared<ChBody>();
        box->SetMass(1);
        box->SetInertiaXX(ChVector3d(0.01, 0.01, 0.01));
        box->SetPos(pos);
        box->EnableCollision(true);
        box->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeBox>(material, 2 * h, 2 * h, 2 * h));
        return box;
    };
    auto make_triangle = [&](const ChVector3d& v0, const ChVector3d& v1, const ChVector3d& v2) {
        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        ground->EnableCollision(true);
        ground->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeTriangle>(material, v0, v1, v2));
        return ground;
    };

    for (auto algorithm : {ChNarrowphase::Algorithm::PRIMS, ChNarrowphase::Algorithm::HYBRID}) {
        // Triangle of zero area (collinear vertices) under a box penetrating it
        CheckFiniteContacts(algorithm, {make_triangle(ChVector3d(-0.05, 0, 0), ChVector3d(0.05, 0, 0), ChVector3d(0, 0, 0)), make_box(ChVector3d(0, 0, h - 0.005))},
                            "collinear triangle");
        // Triangle with two coincident vertices
        CheckFiniteContacts(algorithm, {make_triangle(ChVector3d(-0.05, -0.05, 0), ChVector3d(0.05, -0.05, 0), ChVector3d(0.05, -0.05, 0)), make_box(ChVector3d(0, 0, h - 0.005))},
                            "coincident triangle vertices");
        // Small triangle exactly on the bottom face of the box (contact points on the triangle edges coincide)
        CheckFiniteContacts(algorithm, {make_triangle(ChVector3d(-0.05, -0.05, 0), ChVector3d(0.05, -0.05, 0), ChVector3d(0, 0.05, 0)), make_box(ChVector3d(0, 0, h))},
                            "triangle on box face");
        // Two boxes exactly touching face to face, and a box exactly touching another one at an edge
        CheckFiniteContacts(algorithm, {make_box(ChVector3d(0, 0, 0)), make_box(ChVector3d(0.05, 0.05, 2 * h))}, "boxes face to face");
        CheckFiniteContacts(algorithm, {make_box(ChVector3d(0, 0, 0)), make_box(ChVector3d(2 * h, 0, 2 * h))}, "boxes edge to edge");
    }
}
