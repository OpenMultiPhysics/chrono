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
// Ray tests of the multicore collision system against a convex hull (generic convex shape, GJK ray cast).
//
// The hull is the box [-0.5,0.5] x [-0.3,0.3] x [-0.2,0.2] in the body frame, and the body is rotated by 30 degrees
// about z, so that its bounding box is larger than the hull. In the body frame, rays run along +y with a small slope
// in x:
//  - from (0.60, -1.5, 0.05) to (0.45, 2, 0.05): x = 0.60 - 0.15*t, y = -1.5 + 3.5*t, so x > 0.52 over the whole
//    extent of the box in y (t in [0.343, 0.514]). The ray crosses the bounding box but passes by the hull, and must
//    not hit it.
//  - from (0.55, -1.5, 0.05) to (0.45, 2, 0.05): x = 0.5 at t = 0.5, where y = 0.25 is inside the face x = 0.5. The ray
//    hits the box at (0.5, 0.25, 0.05) with normal (1, 0, 0).
//
// =============================================================================

#include <vector>

#include "chrono/collision/ChCollisionShapeConvexHull.h"
#include "chrono_multicore/physics/ChSystemMulticore.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChCollisionSystemMulticore, ray_convex_hull) {
    ChSystemMulticoreNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::MULTICORE);
    sys.SetGravitationalAcceleration(VNULL);
    sys.GetSettings()->collision.collision_envelope = 0;

    auto material = chrono_types::make_shared<ChContactMaterialNSC>();

    std::vector<ChVector3d> points;
    for (int ix = -1; ix <= 1; ix += 2)
        for (int iy = -1; iy <= 1; iy += 2)
            for (int iz = -1; iz <= 1; iz += 2)
                points.push_back(ChVector3d(0.5 * ix, 0.3 * iy, 0.2 * iz));

    ChQuaternion<> rot = QuatFromAngleZ(CH_PI / 6);
    auto body = chrono_types::make_shared<ChBody>();
    body->SetRot(rot);
    body->SetFixed(true);
    body->EnableCollision(true);
    body->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeConvexHull>(material, points));
    sys.AddBody(body);

    // Run one step to set up the collision data
    sys.DoStepDynamics(1e-3);

    ChCollisionSystem::ChRayhitResult result;

    // Grazing ray that passes by the hull
    bool hit = sys.GetCollisionSystem()->RayHit(rot.Rotate(ChVector3d(0.60, -1.5, 0.05)), rot.Rotate(ChVector3d(0.45, 2, 0.05)), result);
    EXPECT_FALSE(hit);

    // Grazing ray that hits the face x = 0.5
    hit = sys.GetCollisionSystem()->RayHit(rot.Rotate(ChVector3d(0.55, -1.5, 0.05)), rot.Rotate(ChVector3d(0.45, 2, 0.05)), result);
    ASSERT_TRUE(hit);
    EXPECT_NEAR(result.dist_factor, 0.5, 1e-6);
    ChVector3d point = rot.RotateBack(result.abs_hitPoint);
    ChVector3d normal = rot.RotateBack(result.abs_hitNormal);
    EXPECT_NEAR(point.x(), 0.5, 1e-6);
    EXPECT_NEAR(point.y(), 0.25, 1e-6);
    EXPECT_NEAR(point.z(), 0.05, 1e-6);
    EXPECT_NEAR(normal.x(), 1.0, 1e-6);
}
