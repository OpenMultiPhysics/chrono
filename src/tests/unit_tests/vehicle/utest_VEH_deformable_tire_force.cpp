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
// Test of ChRigidTire::ReportTireForceLocal: a rigid tire on a spindle that can only translate vertically rests on flat
// rigid ground. In static equilibrium the contact force equals the weight m g of the spindle (with wheel and tire), and
// the tire frame is at the contact point below the wheel center, X forward and Z up, so the local force is (0, 0, m g)
// and the moment about the contact point vanishes.
//
// =============================================================================

#include <memory>
#include <string>

#include "gtest/gtest.h"

#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChIterativeSolverVI.h"
#include "chrono_vehicle/terrain/RigidTerrain.h"
#include "chrono_vehicle/wheeled_vehicle/ChSpindle.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChFEATire.h"

#include "chrono_models/vehicle/hmmwv/HMMWV_Wheel.h"
#include "chrono_models/vehicle/hmmwv/tire/HMMWV_ANCFTire.h"
#include "chrono_models/vehicle/hmmwv/tire/HMMWV_ReissnerTire.h"
#include "chrono_models/vehicle/hmmwv/tire/HMMWV_RigidTire.h"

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

TEST(ChRigidTire, ReportTireForceLocal) {
    ChSystemNSC sys;
    const double g = 9.81;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetSolverType(ChSolver::Type::BARZILAIBORWEIN);
    auto solver = std::static_pointer_cast<ChIterativeSolverVI>(sys.GetSolver());
    solver->SetMaxIterations(200);
    solver->SetTolerance(1e-10);

    auto tire = chrono_types::make_shared<hmmwv::HMMWV_RigidTire>("tire");
    const double radius = tire->GetRadius();

    // Spindle with the tire just touching the ground, free to move only along the vertical
    auto spindle = chrono_types::make_shared<ChSpindle>();
    spindle->SetMass(15);
    spindle->SetInertiaXX(ChVector3d(1, 1, 1));
    spindle->SetPos(ChVector3d(0, 0, radius));
    sys.AddBody(spindle);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);
    auto prismatic = chrono_types::make_shared<ChLinkLockPrismatic>();
    prismatic->Initialize(ground, spindle, ChFrame<>(ChVector3d(0, 0, radius), QUNIT));
    sys.AddLink(prismatic);

    auto wheel = chrono_types::make_shared<hmmwv::HMMWV_Wheel>("wheel");
    wheel->Initialize(nullptr, spindle, LEFT);
    wheel->SetTire(tire);
    std::static_pointer_cast<ChTire>(tire)->Initialize(wheel);

    RigidTerrain terrain(&sys);
    ChContactMaterialData minfo;
    minfo.mu = 0.9f;
    terrain.AddPatch(minfo.CreateMaterial(ChContactMethod::NSC), ChCoordsys<>(ChVector3d(0, 0, 0), QUNIT), 10, 10);
    terrain.Initialize();

    // Settle in static equilibrium
    for (int i = 0; i < 200; i++)
        sys.DoStepDynamics(1e-3);

    // Weight of the spindle, including the masses added by the wheel and the tire
    const double weight = spindle->GetMass() * g;

    ChCoordsys<> frame;
    TerrainForce local = tire->ReportTireForceLocal(&terrain, frame);

    // Tire frame: on the ground below the wheel center, aligned with the global frame (flat horizontal ground)
    EXPECT_NEAR(frame.pos.x(), spindle->GetPos().x(), 1e-6);
    EXPECT_NEAR(frame.pos.y(), spindle->GetPos().y(), 1e-6);
    EXPECT_NEAR(frame.pos.z(), 0.0, 1e-6);
    EXPECT_NEAR(frame.rot.e0(), 1.0, 1e-8);

    // Contact force: the weight, along the tire frame Z axis, with no moment about the contact point
    EXPECT_NEAR(local.force.z(), weight, 1e-2 * weight);
    EXPECT_NEAR(local.force.x(), 0.0, 1e-3 * weight);
    EXPECT_NEAR(local.force.y(), 0.0, 1e-3 * weight);
    EXPECT_NEAR(local.moment.Length(), 0.0, 1e-3 * weight * radius);
}
