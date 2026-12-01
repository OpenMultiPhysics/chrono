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
// Tests for wheeled vehicles initialized with a non-zero forward speed v0 and wheel angular velocities v0/R:
// - all vehicle bodies start with the chassis velocity
// - the driveline, transmission and engine shafts start at speeds consistent with the wheel spin
//   (driveshaft = w / conical ratio, motorshaft = driveshaft / gear ratio)
// - an automatic transmission in automatic shift mode starts in the gear selected by its shift schedule
// - with zero driver inputs on flat terrain, the vehicle momentum does not jump in the first step and the speed loss
//   over 0.5 s is only due to rolling resistance and engine drag
// - JSON-specified vehicles accept initial wheel angular velocities
// - a trailer starts with the velocity of the towing vehicle, its wheels rolling without slip
// - the nodes of deformable (ANCF, Reissner) tires start with the rigid-body velocity field of their wheel
// - a tracked vehicle starts with its track in a steady motion without slip (lower run at rest, sprocket and road
//   wheels spinning, driveline and powertrain shafts at consistent speeds)
//
// =============================================================================

#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/terrain/RigidTerrain.h"
#include "chrono_vehicle/utils/ChVehicleUtilsJSON.h"
#include "chrono_vehicle/wheeled_vehicle/vehicle/WheeledVehicle.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChFEATire.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/solver/ChIterativeSolverVI.h"

#include "chrono_models/vehicle/hmmwv/HMMWV.h"
#include "chrono_models/vehicle/kraz/Kraz.h"
#include "chrono_models/vehicle/m113/M113.h"
#include "chrono_models/vehicle/man/MAN_5t.h"
#include "chrono_models/vehicle/sedan/Sedan.h"

using namespace chrono;
using namespace chrono::vehicle;

static const double v0 = 10.0;    // initial forward speed (m/s)
static const double step = 1e-3;  // integration step size (s)

// -----------------------------------------------------------------------------

// Velocity of the center of mass of all bodies of the given vehicle (global X component).
static double ComSpeed(ChWheeledVehicle& vehicle) {
    double mass = 0;
    double momentum = 0;
    for (auto& body : vehicle.GetSystem()->GetBodies()) {
        if (VehicleObjTag::ExtractVehicleTag(body->GetTag()) != vehicle.GetVehicleTag())
            continue;
        mass += body->GetMass();
        momentum += body->GetMass() * body->GetPosDt().x();
    }
    return momentum / mass;
}

// Check that all vehicle bodies move with the chassis.
static void CheckBodyVelocities(ChWheeledVehicle& vehicle) {
    for (auto& body : vehicle.GetSystem()->GetBodies()) {
        if (VehicleObjTag::ExtractVehicleTag(body->GetTag()) != vehicle.GetVehicleTag())
            continue;
        EXPECT_NEAR(body->GetPosDt().x(), v0, 1e-12) << body->GetName();
        EXPECT_NEAR(body->GetPosDt().y(), 0, 1e-12) << body->GetName();
        EXPECT_NEAR(body->GetPosDt().z(), 0, 1e-12) << body->GetName();
    }
}

// Check the drivetrain speeds at initialization: driveshaft = w / conical_ratio, motorshaft = driveshaft / gear_ratio,
// engine speed = motorshaft speed (clamped to max_engine_speed for engine models that limit their speed).
static void CheckDrivetrainSpeeds(ChWheeledVehicle& vehicle, double omega, double conical_ratio, double gear_ratio, double max_engine_speed = 1e30) {
    double driveshaft = omega / conical_ratio;
    double motorshaft = driveshaft / gear_ratio;
    auto powertrain = vehicle.GetPowertrainAssembly();
    EXPECT_NEAR(vehicle.GetDriveline()->GetOutputDriveshaftSpeed(), driveshaft, 1e-9 * driveshaft);
    EXPECT_NEAR(powertrain->GetTransmission()->GetOutputMotorshaftSpeed(), motorshaft, 1e-9 * motorshaft);
    EXPECT_NEAR(powertrain->GetEngine()->GetMotorSpeed(), std::min(motorshaft, max_engine_speed), 1e-9 * motorshaft);
}

// Place a rigid terrain patch under the tires (with a small static deflection), run 0.5 s with zero driver inputs and
// check the vehicle momentum: no jump in the first step, and a speed loss explained by rolling resistance and engine
// drag (at most max_loss).
static void CheckCoasting(ChWheeledVehicle& vehicle, double max_loss) {
    double ground = 1e9;
    for (auto& axle : vehicle.GetAxles())
        for (auto& wheel : axle->GetWheels())
            ground = std::min(ground, wheel->GetPos().z() - wheel->GetTire()->GetRadius());

    RigidTerrain terrain(vehicle.GetSystem());
    ChContactMaterialData minfo;
    minfo.mu = 0.9f;
    minfo.cr = 0.01f;
    minfo.Y = 2e7f;
    auto mat = minfo.CreateMaterial(vehicle.GetSystem()->GetContactMethod());
    terrain.AddPatch(mat, ChCoordsys<>(ChVector3d(0, 0, ground + 0.015), QUNIT), 200, 20);
    terrain.Initialize();

    DriverInputs inputs = {0, 0, 0, 0};
    double time = 0;
    double v_com = ComSpeed(vehicle);
    EXPECT_NEAR(v_com, v0, 1e-12);

    for (int i = 0; i < 500; i++) {
        terrain.Synchronize(time);
        vehicle.Synchronize(time, inputs, terrain);
        terrain.Advance(step);
        vehicle.Advance(step);
        time += step;
        double v_new = ComSpeed(vehicle);
        if (i == 0) {
            // Before the drivetrain and the vehicle bodies were initialized consistently, the first step removed
            // 2 to 3 m/s (an acceleration of the order of -2000 m/s^2).
            EXPECT_LT(std::abs(v_new - v_com) / step, 0.5);
        }
        v_com = v_new;
    }

    EXPECT_LT(v_com, v0);
    EXPECT_GT(v_com, v0 - max_loss);
}

// -----------------------------------------------------------------------------

// HMMWV_Full: driveline, transmission and engine type; conical gear ratio 0.2 (HMMWV_Driveline2WD/4WD);
// HMMWV_AutomaticTransmissionShafts: gear ratios 0.2, 0.4, 0.8, upshift at 2500 rpm (261.8 rad/s). At v0 = 10 m/s the
// driveshaft speed is 106.4 rad/s, so the shift schedule selects 3rd gear (in-gear shaft speed 133.0 rad/s).
static void TestHMMWV(DrivelineTypeWV drive_type, double max_loss) {
    hmmwv::HMMWV_Full hmmwv;
    hmmwv.SetContactMethod(ChContactMethod::NSC);
    hmmwv.SetDriveType(drive_type);
    hmmwv.SetEngineType(EngineModelType::SHAFTS);
    hmmwv.SetTransmissionType(TransmissionModelType::AUTOMATIC_SHAFTS);
    hmmwv.SetTireType(TireModelType::TMEASY);
    hmmwv.SetTireStepSize(step);
    hmmwv.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT));
    hmmwv.SetInitFwdVel(v0);
    const double radius = 0.4699;  // HMMWV_TMeasyTire unloaded radius
    double omega = v0 / radius;
    hmmwv.SetInitWheelAngVel({omega, omega, omega, omega});
    hmmwv.Initialize();

    auto& vehicle = hmmwv.GetVehicle();
    ASSERT_NEAR(vehicle.GetTire(0, LEFT)->GetRadius(), radius, 1e-4);
    CheckBodyVelocities(vehicle);
    EXPECT_EQ(vehicle.GetPowertrainAssembly()->GetTransmission()->GetCurrentGear(), 3);
    CheckDrivetrainSpeeds(vehicle, omega, 0.2, 0.8);
    CheckCoasting(vehicle, max_loss);
}

TEST(ChVehicleInitialSpeed, HMMWV_4WD_shafts) {
    // Expected loss over 0.5 s: rolling resistance (0.01 g) and engine drag in 3rd gear (0.17 m/s in total)
    TestHMMWV(DrivelineTypeWV::AWD, 0.3);
}

TEST(ChVehicleInitialSpeed, HMMWV_2WD_shafts) {
    TestHMMWV(DrivelineTypeWV::RWD, 0.3);
}

TEST(ChVehicleInitialSpeed, Sedan) {
    // Sedan: ChShaftsDriveline2WD with conical gear ratio 0.2, simple-map engine and transmission.
    sedan::Sedan sedan;
    sedan.SetContactMethod(ChContactMethod::NSC);
    sedan.SetTireType(TireModelType::TMEASY);
    sedan.SetTireStepSize(step);
    sedan.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT));
    sedan.SetInitFwdVel(v0);
    const double radius = 0.3266;  // Sedan_TMeasyTire unloaded radius
    double omega = v0 / radius;
    sedan.SetInitWheelAngVel({omega, omega, omega, omega});
    sedan.Initialize();

    auto& vehicle = sedan.GetVehicle();
    ASSERT_NEAR(vehicle.GetTire(0, LEFT)->GetRadius(), radius, 1e-3);
    CheckBodyVelocities(vehicle);
    double driveshaft = omega / 0.2;
    EXPECT_NEAR(vehicle.GetDriveline()->GetOutputDriveshaftSpeed(), driveshaft, 1e-9 * driveshaft);
    // Simple-map transmission: motorshaft speed = |driveshaft speed| / gear ratio (first gear ratio < 1);
    // simple-map engine: engine speed = motorshaft speed, clamped to the maximum engine speed.
    auto powertrain = vehicle.GetPowertrainAssembly();
    EXPECT_GT(powertrain->GetTransmission()->GetOutputMotorshaftSpeed(), driveshaft);
    EXPECT_GT(powertrain->GetEngine()->GetMotorSpeed(), driveshaft);
    CheckCoasting(vehicle, 0.3);
}

TEST(ChVehicleInitialSpeed, MAN_5t) {
    // MAN_5t: ChShaftsDriveline4WD with conical gear ratio 1/(3.947*1.706*1.02), simple-map powertrain.
    man::MAN_5t truck;
    truck.SetContactMethod(ChContactMethod::NSC);
    truck.SetTireType(TireModelType::TMEASY);
    truck.SetTireStepSize(step);
    truck.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.8), QUNIT));
    truck.SetInitFwdVel(v0);
    const double radius = 0.629;  // MAN_5t_TMeasyTire unloaded radius
    double omega = v0 / radius;
    truck.SetInitWheelAngVel({omega, omega, omega, omega});
    truck.Initialize();

    auto& vehicle = truck.GetVehicle();
    ASSERT_NEAR(vehicle.GetTire(0, LEFT)->GetRadius(), radius, 1e-3);
    CheckBodyVelocities(vehicle);
    double driveshaft = omega * 3.947 * 1.706 * 1.02;
    EXPECT_NEAR(vehicle.GetDriveline()->GetOutputDriveshaftSpeed(), driveshaft, 1e-9 * driveshaft);
    auto powertrain = vehicle.GetPowertrainAssembly();
    EXPECT_GT(powertrain->GetTransmission()->GetOutputMotorshaftSpeed(), driveshaft);
    CheckCoasting(vehicle, 0.3);
}

TEST(ChVehicleInitialSpeed, JSON_vehicle) {
    WheeledVehicle vehicle(GetVehicleDataFile("hmmwv/vehicle/HMMWV_Vehicle_4WD.json"), ChContactMethod::NSC, false, false);
    EXPECT_THROW(vehicle.SetInitWheelAngVel({1.0}), std::invalid_argument);

    const double omega = 20;
    vehicle.SetInitWheelAngVel(std::vector<double>(2 * vehicle.GetNumberAxles(), omega));
    vehicle.Initialize(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT), v0);

    // Axle shafts spin opposite to the wheels (see ChSuspension::GetAxleSpeed)
    for (unsigned int i = 0; i < vehicle.GetNumberAxles(); i++) {
        EXPECT_NEAR(vehicle.GetSpindleOmega(i, LEFT), -omega, 1e-12);
        EXPECT_NEAR(vehicle.GetSpindleOmega(i, RIGHT), -omega, 1e-12);
    }
    CheckBodyVelocities(vehicle);

    // Powertrain created after the vehicle: shafts engine and automatic shafts transmission (gear ratios 0.2, 0.4, 0.8,
    // upshift at 261.8 rad/s), driveline HMMWV_Driveline4WD.json (conical gear ratio 0.2). The driveshaft speed is
    // 100 rad/s, so the shift schedule selects 2nd gear.
    auto engine = ReadEngineJSON(GetVehicleDataFile("hmmwv/powertrain/HMMWV_EngineShafts.json"));
    auto transmission = ReadTransmissionJSON(GetVehicleDataFile("hmmwv/powertrain/HMMWV_AutomaticTransmissionShafts.json"));
    vehicle.InitializePowertrain(chrono_types::make_shared<ChPowertrainAssembly>(engine, transmission));
    EXPECT_EQ(transmission->GetCurrentGear(), 2);
    CheckDrivetrainSpeeds(vehicle, omega, 0.2, 0.4);
}

TEST(ChVehicleInitialSpeed, AtRest) {
    // A vehicle initialized at rest keeps all drivetrain speeds at zero.
    hmmwv::HMMWV_Full hmmwv;
    hmmwv.SetEngineType(EngineModelType::SHAFTS);
    hmmwv.SetTransmissionType(TransmissionModelType::AUTOMATIC_SHAFTS);
    hmmwv.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.5), QUNIT));
    hmmwv.Initialize();
    auto& vehicle = hmmwv.GetVehicle();
    EXPECT_EQ(vehicle.GetDriveline()->GetOutputDriveshaftSpeed(), 0);
    EXPECT_EQ(vehicle.GetPowertrainAssembly()->GetTransmission()->GetOutputMotorshaftSpeed(), 0);
    EXPECT_EQ(vehicle.GetPowertrainAssembly()->GetEngine()->GetMotorSpeed(), 0);
    for (auto& body : vehicle.GetSystem()->GetBodies())
        EXPECT_EQ(body->GetPosDt().Length(), 0) << body->GetName();
}

// -----------------------------------------------------------------------------

TEST(ChVehicleInitialSpeed, Trailer) {
    // The trailer chassis, its axle bodies and wheels start with the velocity of the towing vehicle (before, they were
    // at rest and the tractor lost about 6 m/s in the first step); the trailer wheels roll without slip (w = v0 / R).
    kraz::Kraz kraz;
    kraz.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.6), QUNIT));
    kraz.SetInitFwdVel(v0);
    kraz.Initialize();
    auto& tractor = kraz.GetTractor();
    auto& trailer = kraz.GetTrailer();

    // All tractor and trailer bodies translate with v0 (the trailer parts carry the tag of the towing vehicle)
    CheckBodyVelocities(tractor);
    EXPECT_NEAR(trailer.GetChassis()->GetBody()->GetPosDt().x(), v0, 1e-12);

    for (auto& axle : trailer.GetAxles()) {
        for (auto& wheel : axle->GetWheels()) {
            double omega = v0 / wheel->GetTire()->GetRadius();
            EXPECT_NEAR(wheel->GetSpindle()->GetPosDt().x(), v0, 1e-12);
            EXPECT_NEAR(wheel->GetSpindle()->GetAngVelLocal().y(), omega, 1e-12 * omega);
            EXPECT_NEAR(axle->m_suspension->GetAxleSpeed(wheel->GetSide()), -omega, 1e-12 * omega);
        }
    }
}

TEST(ChVehicleInitialSpeed, Kraz_wheel_spin) {
    // Kraz::SetInitWheelAngVel sets the initial spin of the tractor wheels (left and right of each axle, front to back).
    // Before, the values were stored but not used: the tractor wheels started without spin.
    std::vector<double> omega = {17.0, 17.5, 18.0, 18.5, 19.0, 19.5};
    kraz::Kraz kraz;
    kraz.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.6), QUNIT));
    kraz.SetInitFwdVel(v0);
    kraz.SetInitWheelAngVel(omega);
    kraz.Initialize();
    auto& tractor = kraz.GetTractor();
    for (size_t a = 0; a < tractor.GetAxles().size(); a++) {
        auto axle = tractor.GetAxle((int)a);
        for (auto& wheel : axle->GetWheels()) {
            double w = omega[2 * a + (wheel->GetSide() == LEFT ? 0 : 1)];
            EXPECT_NEAR(wheel->GetSpindle()->GetAngVelLocal().y(), w, 1e-12 * w);
            EXPECT_NEAR(axle->m_suspension->GetAxleSpeed(wheel->GetSide()), -w, 1e-12 * w);
        }
    }
}

// Check that all nodes of the deformable tires move with the rigid-body velocity field of their wheel: position rates
// v + w x r, ANCF gradient rates w x D, angular velocities of nodes with rotational coordinates w.
static void TestDeformableTire(TireModelType tire_type) {
    const double radius = 0.4673;  // HMMWV_ANCFTire, HMMWV_ReissnerTire
    double omega = v0 / radius;
    hmmwv::HMMWV_Full hmmwv;
    hmmwv.SetContactMethod(ChContactMethod::SMC);
    hmmwv.SetTireType(tire_type);
    hmmwv.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 1.0), QUNIT));
    hmmwv.SetInitFwdVel(v0);
    hmmwv.SetInitWheelAngVel({omega, omega, omega, omega});
    hmmwv.Initialize();

    int num_nodes = 0;
    for (auto& axle : hmmwv.GetVehicle().GetAxles()) {
        for (auto& wheel : axle->GetWheels()) {
            auto tire = std::dynamic_pointer_cast<ChFEATire>(wheel->GetTire());
            ASSERT_TRUE(tire);
            auto spindle = wheel->GetSpindle();
            ChVector3d w = spindle->GetAngVelParent();
            EXPECT_NEAR(w.y(), omega, 1e-12 * omega);
            for (auto& node : tire->GetMesh()->GetNodes()) {
                num_nodes++;
                if (auto xyz = std::dynamic_pointer_cast<fea::ChNodeFEAxyz>(node)) {
                    ChVector3d vel = spindle->PointSpeedLocalToParent(spindle->TransformPointParentToLocal(xyz->GetPos()));
                    EXPECT_NEAR((xyz->GetPosDt() - vel).Length(), 0, 1e-10);
                    if (auto xyzD = std::dynamic_pointer_cast<fea::ChNodeFEAxyzD>(node)) {
                        // Before, the gradient rates were zero (error |w x D| = w = 21.4 1/s)
                        EXPECT_NEAR((xyzD->GetSlope1Dt() - Vcross(w, xyzD->GetSlope1())).Length(), 0, 1e-10);
                    }
                } else if (auto xyzrot = std::dynamic_pointer_cast<fea::ChNodeFEAxyzrot>(node)) {
                    ChVector3d vel = spindle->PointSpeedLocalToParent(spindle->TransformPointParentToLocal(xyzrot->GetPos()));
                    EXPECT_NEAR((xyzrot->GetPosDt() - vel).Length(), 0, 1e-10);
                    // Before, the node angular velocities were zero
                    EXPECT_NEAR((xyzrot->GetAngVelParent() - w).Length(), 0, 1e-10);
                }
            }
        }
    }
    EXPECT_GT(num_nodes, 0);
}

TEST(ChVehicleInitialSpeed, ANCF_tire) {
    TestDeformableTire(TireModelType::ANCF);
}

TEST(ChVehicleInitialSpeed, Reissner_tire) {
    TestDeformableTire(TireModelType::REISSNER);
}

// M113 with single-pin track shoes, braked differential steering driveline (conical gear ratio 0.5) and shafts power
// train, initialized at u = 5 m/s.
TEST(ChVehicleInitialSpeed, M113) {
    const double u = 5.0;
    m113::M113 m113;
    m113.SetContactMethod(ChContactMethod::NSC);
    m113.SetTrackShoeType(TrackShoeType::SINGLE_PIN);
    m113.SetDrivelineType(DrivelineTypeTV::BDS);
    m113.SetEngineType(EngineModelType::SHAFTS);
    m113.SetTransmissionType(TransmissionModelType::AUTOMATIC_SHAFTS);
    m113.SetInitPosition(ChCoordsys<>(ChVector3d(0, 0, 0.8), QUNIT));
    m113.SetInitFwdVel(u);
    m113.Initialize();
    auto& vehicle = m113.GetVehicle();
    auto sys = vehicle.GetSystem();
    sys->SetSolverType(ChSolver::Type::BARZILAIBORWEIN);
    std::static_pointer_cast<ChIterativeSolverVI>(sys->GetSolver())->SetMaxIterations(150);

    auto chassis = vehicle.GetChassisBody();
    double sprocket_speed = 0;
    for (auto side : {LEFT, RIGHT}) {
        auto track = vehicle.GetTrackAssembly(side);
        size_t n = track->GetNumTrackShoes();
        double pitch = track->GetTrackShoe(0)->GetPitch();
        int num_lower = 0;
        int num_upper = 0;
        for (size_t i = 0; i < n; i++) {
            auto shoe = track->GetTrackShoe(i)->GetShoeBody();
            auto prev = track->GetTrackShoe((i + n - 1) % n)->GetShoeBody();
            auto next = track->GetTrackShoe((i + 1) % n)->GetShoeBody();
            // shoes within a straight run (same orientation as both neighbors)
            ChQuaternion<> q1 = shoe->GetRot().GetConjugate() * prev->GetRot();
            ChQuaternion<> q2 = shoe->GetRot().GetConjugate() * next->GetRot();
            if (std::abs(std::abs(q1.e0()) - 1) > 1e-12 || std::abs(std::abs(q2.e0()) - 1) > 1e-12)
                continue;
            ChVector3d v_rel = shoe->GetPosDt() - chassis->GetPosDt();
            EXPECT_NEAR(shoe->GetAngVelParent().Length(), 0, 1e-12);
            EXPECT_NEAR(v_rel.Length(), u, 1e-9);
            if (std::abs(shoe->GetRot().GetAxisZ().z() - 1) < 1e-12) {
                // lower run (shoe parallel to the chassis): at rest relative to the ground
                EXPECT_NEAR(shoe->GetPosDt().Length(), 0, 1e-9);
                num_lower++;
            } else if (shoe->GetRot().GetAxisZ().z() < -0.99) {
                // upper run (upside down): moves forward with about twice the chassis speed
                EXPECT_GT(shoe->GetPosDt().x(), 1.99 * u);
                num_upper++;
            }
        }
        EXPECT_GT(num_lower, 10);
        EXPECT_GT(num_upper, 10);

        // Sprocket: rotates with the shoes wrapped around it. With the shoe pins on the circle of the assembly radius R,
        // each shoe turns by 2 asin(p / 2R) per pitch p.
        auto sprocket = track->GetSprocket();
        double R = sprocket->GetAssemblyRadius();
        double w_sprocket = (2 / pitch) * std::asin(pitch / (2 * R)) * u;
        EXPECT_NEAR(sprocket->GetGearBody()->GetAngVelLocal().y(), w_sprocket, 1e-9 * w_sprocket);
        EXPECT_NEAR(sprocket->GetAxle()->GetPosDt(), -w_sprocket, 1e-9 * w_sprocket);
        sprocket_speed = w_sprocket;

        // Road wheels: roll on the lower run
        for (size_t i = 0; i < track->GetNumTrackSuspensions(); i++) {
            auto susp = track->GetTrackSuspension(i);
            double w_wheel = u / susp->GetWheelRadius();
            EXPECT_NEAR(susp->GetWheelBody()->GetPosDt().x(), u, 1e-12);
            EXPECT_NEAR(susp->GetWheelBody()->GetAngVelLocal().y(), w_wheel, 1e-12 * w_wheel);
            EXPECT_NEAR(susp->GetCarrierBody()->GetPosDt().x(), u, 1e-12);
        }
        EXPECT_NEAR(track->GetIdler()->GetCarrierBody()->GetPosDt().x(), u, 1e-12);
        EXPECT_GT(track->GetIdler()->GetWheelBody()->GetAngVelLocal().y(), 0);
    }

    // Driveline and powertrain: driveshaft = (-axle speed) / (-conical ratio), engine = transmission motorshaft
    double driveshaft = sprocket_speed / 0.5;
    EXPECT_NEAR(vehicle.GetDriveline()->GetOutputDriveshaftSpeed(), driveshaft, 1e-9 * driveshaft);
    auto powertrain = vehicle.GetPowertrainAssembly();
    double motorshaft = powertrain->GetTransmission()->GetOutputMotorshaftSpeed();
    EXPECT_GT(motorshaft, driveshaft);
    EXPECT_NEAR(powertrain->GetEngine()->GetMotorSpeed(), motorshaft, 1e-9 * motorshaft);

    // First step (no terrain): the chassis keeps its speed. Before, the track at rest took about 0.6 m/s from it in
    // the first step (1/3 of the momentum is in the track).
    DriverInputs inputs = {0, 0, 0, 0};
    double step_tv = 5e-4;
    m113.Synchronize(0, inputs);
    m113.Advance(step_tv);
    EXPECT_NEAR(chassis->GetPosDt().x(), u, 0.05);
}
