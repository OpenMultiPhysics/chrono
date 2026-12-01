// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All right reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Test of ChDeformableTire::ReportTireForceLocal: a deformable tire whose contact surface (node cloud of radius 0.01 m)
// touches the terrain carries load while its undeformed outer disc is still above the terrain. The tire force must be
// reported in that case (before, it was reported only once the undeformed disc reached below the terrain surface).
//
// =============================================================================

#include <memory>
#include <string>

#include "gtest/gtest.h"

#include "chrono/physics/ChSystemSMC.h"
#include "chrono_vehicle/terrain/RigidTerrain.h"
#include "chrono_vehicle/wheeled_vehicle/ChSpindle.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChFEATire.h"

#include "chrono_models/vehicle/hmmwv/HMMWV_Wheel.h"
#include "chrono_models/vehicle/hmmwv/tire/HMMWV_ANCFTire.h"
#include "chrono_models/vehicle/hmmwv/tire/HMMWV_ReissnerTire.h"

using namespace chrono;
using namespace chrono::vehicle;

// Tire on a fixed spindle, with its undeformed outer disc 'gap' above flat rigid ground. Returns the tire force reported
// in the tire frame and the resultant of the tire-rim reactions after 'num_steps' steps.
static void TireOnGround(std::shared_ptr<ChFEATire> tire, double radius, double gap, int num_steps, TerrainForce& local, TerrainForce& global) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    sys.SetSolverType(ChSolver::Type::SPARSE_LU);

    auto spindle = chrono_types::make_shared<ChSpindle>();
    spindle->SetMass(15);
    spindle->SetInertiaXX(ChVector3d(1, 1, 1));
    spindle->SetPos(ChVector3d(0, 0, radius + gap));
    spindle->SetFixed(true);
    sys.AddBody(spindle);

    auto wheel = chrono_types::make_shared<hmmwv::HMMWV_Wheel>("wheel");
    wheel->Initialize(nullptr, spindle, LEFT);
    tire->SetContactSurfaceType(ChTire::ContactSurfaceType::NODE_CLOUD, 0.01);
    wheel->SetTire(tire);
    std::static_pointer_cast<ChTire>(tire)->Initialize(wheel);

    RigidTerrain terrain(&sys);
    ChContactMaterialData minfo;
    minfo.mu = 0.9f;
    minfo.Y = 2e7f;
    terrain.AddPatch(minfo.CreateMaterial(ChContactMethod::SMC), ChCoordsys<>(ChVector3d(0, 0, 0), QUNIT), 10, 10);
    terrain.Initialize();

    for (int i = 0; i < num_steps; i++)
        sys.DoStepDynamics(5e-4);

    ChCoordsys<> frame;
    local = tire->ReportTireForceLocal(&terrain, frame);
    global = tire->ReportTireForce(&terrain);
}

static void TestTire(std::shared_ptr<ChFEATire> tire) {
    // Undeformed disc 5 mm above the ground, contact nodes (radius 10 mm) 5 mm into it: the tire carries about 4-5 kN.
    TerrainForce local, global;
    TireOnGround(tire, 0.4673, 0.005, 2, local, global);
    EXPECT_GT(global.force.z(), 1000.0);
    // On flat horizontal ground the tire frame is aligned with the global frame.
    EXPECT_NEAR(local.force.z(), global.force.z(), 1e-6 * global.force.z());
}

TEST(ChDeformableTire, ReportTireForceLocal_Reissner) {
    TestTire(chrono_types::make_shared<hmmwv::HMMWV_ReissnerTire>("tire"));
}

TEST(ChDeformableTire, ReportTireForceLocal_ANCF) {
    TestTire(chrono_types::make_shared<hmmwv::HMMWV_ANCFTire>("tire"));
}

TEST(ChDeformableTire, ReportTireForceLocal_NoContact) {
    // Undeformed disc 20 mm above the ground (contact nodes 10 mm above it): no tire force is reported.
    auto tire = chrono_types::make_shared<hmmwv::HMMWV_ReissnerTire>("tire");
    TerrainForce local, global;
    TireOnGround(tire, 0.4673, 0.02, 1, local, global);
    EXPECT_EQ(local.force.Length(), 0.0);
    EXPECT_EQ(local.moment.Length(), 0.0);
}
