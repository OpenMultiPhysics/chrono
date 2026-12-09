// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: Radu Serban
// =============================================================================
//
// Base class for a track assembly which consists of one sprocket, one idler,
// a collection of track suspensions, a collection of rollers, and a collection
// of track shoes.
//
// The reference frame for a vehicle follows the ISO standard: Z-axis up, X-axis
// pointing forward, and Y-axis towards the left of the vehicle.
//
// =============================================================================

#include <cmath>

#include "chrono_vehicle/tracked_vehicle/ChTrackAssembly.h"

#include "chrono/input_output/ChOutputASCII.h"
#ifdef CHRONO_HAS_HDF5
    #include "chrono/input_output/ChOutputHDF5.h"
#endif

namespace chrono {
namespace vehicle {

ChTrackAssembly::ChTrackAssembly(const std::string& name, VehicleSide side)
    : ChPart(name), m_side(side) {}

// -----------------------------------------------------------------------------
// Initial velocities of a track assembly attached to a moving chassis.
//
// The chassis moves with forward speed u (velocity component along the chassis X axis). In a steady motion without
// slip, the track loop moves relative to the chassis with speed u along itself, so that the shoes of the lower run are
// at rest with respect to the ground and those of the upper run move with twice the chassis velocity. The road wheels
// and rollers roll on the straight runs (relative angular velocity u/r, r being the wheel radius), and the shoes wrapped
// around a wheel (sprocket, idler) rotate with the wheel about its center.
//
// The relative motion of the track shoes is obtained from the assembled track. Over the time T = pitch/u, a shoe moves
// onto the pose of its successor along the loop. If this displacement is a rotation by an angle theta about the center
// of a wheel (the shoe is wrapped around the wheel), the shoe is given the relative angular velocity theta/T about the
// wheel center, and the wheel spins with the same angular velocity. All other shoes (straight runs and transitions
// between runs and wraps) translate relative to the chassis with speed u, along the line joining their two neighbors.
// Other bodies of a track shoe (connectors, web segments) move rigidly with the shoe body.
// -----------------------------------------------------------------------------

// Set the velocity of a body that moves with the chassis and (possibly) spins about the chassis Y axis.
static void SetVelocityOnChassis(ChBody& body, const ChBodyAuxRef& chassis_body, double spin) {
    body.SetPosDt(chassis_body.PointSpeedLocalToParent(chassis_body.TransformPointParentToLocal(body.GetPos())));
    body.SetAngVelParent(chassis_body.GetAngVelParent() + spin * chassis_body.GetFrameRefToAbs().GetRotMat().GetAxisY());
}

// The bodies of each track shoe are provided in 'shoe_bodies' (the main shoe body and, e.g., connectors or web segments).
static void InitializeTrackVelocities(ChTrackAssembly& track, ChChassis& chassis, const std::vector<std::vector<std::shared_ptr<ChBody>>>& shoe_bodies) {
    auto chassis_body = chassis.GetBody();
    if (chassis.IsFixed() || (chassis_body->GetPosDt() == VNULL && chassis_body->GetAngVelParent() == VNULL))
        return;

    const ChFrame<>& chassis_frame = chassis_body->GetFrameRefToAbs();
    ChVector3d ydir = chassis_frame.GetRotMat().GetAxisY();
    double u = Vdot(chassis_body->GetPosDt(), chassis_frame.GetRotMat().GetAxisX());

    // Wheel bodies and their radii (sprocket, idler, road wheels, rollers)
    std::vector<std::shared_ptr<ChBody>> wheels;
    std::vector<double> radii;
    wheels.push_back(track.GetSprocket()->GetGearBody());
    radii.push_back(track.GetSprocket()->GetAssemblyRadius());
    wheels.push_back(track.GetIdler()->GetWheelBody());
    radii.push_back(track.GetIdler()->GetWheelRadius());
    for (size_t i = 0; i < track.GetNumTrackSuspensions(); i++) {
        wheels.push_back(track.GetTrackSuspension(i)->GetWheelBody());
        radii.push_back(track.GetTrackSuspension(i)->GetWheelRadius());
    }
    for (size_t i = 0; i < track.GetNumRollers(); i++) {
        wheels.push_back(track.GetRoller(i)->GetBody());
        radii.push_back(track.GetRoller(i)->GetRadius());
    }

    // Relative motion of the track shoes
    size_t num_shoes = track.GetNumTrackShoes();
    std::vector<ChVector3d> shoe_vel(num_shoes, VNULL);  // velocity of the shoe center, relative to the chassis
    std::vector<double> shoe_omega(num_shoes, 0);        // angular velocity about the chassis Y axis, relative to the chassis
    std::vector<int> shoe_wheel(num_shoes, -1);          // index of the wheel the shoe is wrapped around (if any)
    if (num_shoes > 2 && u != 0) {
        // Direction of the track motion along the loop. Relative to the chassis, the lower run moves backward (for u > 0),
        // i.e. clockwise in the chassis X-Z plane. Compare with the orientation of the shoe sequence (signed area).
        double area = 0;
        for (size_t i = 0; i < num_shoes; i++) {
            auto p = chassis_frame.TransformPointParentToLocal(track.GetTrackShoe(i)->GetShoeBody()->GetPos());
            auto q = chassis_frame.TransformPointParentToLocal(track.GetTrackShoe((i + 1) % num_shoes)->GetShoeBody()->GetPos());
            area += p.x() * q.z() - q.x() * p.z();
        }
        size_t step = (area < 0) ? 1 : num_shoes - 1;

        double rate = u / track.GetTrackShoe(0)->GetPitch();  // 1/T
        for (size_t i = 0; i < num_shoes; i++) {
            auto shoe = track.GetTrackShoe(i)->GetShoeBody();
            auto next = track.GetTrackShoe((i + step) % num_shoes)->GetShoeBody();
            auto prev = track.GetTrackShoe((i + num_shoes - step) % num_shoes)->GetShoeBody();

            // Translation along the track
            shoe_vel[i] = u * (next->GetPos() - prev->GetPos()).GetNormalized();

            // Rotation angle and center of the rigid displacement onto the successor shoe. With r = p - center:
            // d = R(theta) r - r = 2 sin(theta/2) R(theta/2) (Y x r).
            ChQuaternion<> q = next->GetRot() * shoe->GetRot().GetConjugate();
            if (q.e0() < 0)
                q = -q;
            double theta = Vdot(q.GetRotVec(), ydir);
            if (std::abs(theta) < 1e-6)
                continue;
            ChVector3d y_cross_r = QuatFromAngleAxis(-theta / 2, ydir).Rotate(next->GetPos() - shoe->GetPos()) / (2 * std::sin(theta / 2));
            ChVector3d center = shoe->GetPos() + Vcross(ydir, y_cross_r);
            for (size_t k = 0; k < wheels.size(); k++) {
                ChVector3d offset = center - wheels[k]->GetPos();
                offset -= Vdot(offset, ydir) * ydir;
                if (offset.Length() < 0.1 * radii[k]) {
                    shoe_wheel[i] = (int)k;
                    shoe_omega[i] = rate * theta;
                    shoe_vel[i] = shoe_omega[i] * y_cross_r;
                    break;
                }
            }
        }
    }

    // Wheels: chassis motion plus spin. A wheel with wrapped shoes rotates with these shoes; all others roll on a
    // straight track run.
    for (size_t k = 0; k < wheels.size(); k++) {
        double sum = 0;
        int count = 0;
        for (size_t i = 0; i < num_shoes; i++) {
            if (shoe_wheel[i] == (int)k) {
                sum += shoe_omega[i];
                count++;
            }
        }
        SetVelocityOnChassis(*wheels[k], *chassis_body, count > 0 ? sum / count : u / radii[k]);
    }

    // Sprocket axle shaft (connected to the gear body with direction -Y)
    auto gear = track.GetSprocket()->GetGearBody();
    track.GetSprocket()->GetAxle()->SetPosDt(-gear->GetAngVelLocal().y());

    // Idler and suspension carrier bodies
    SetVelocityOnChassis(*track.GetIdler()->GetCarrierBody(), *chassis_body, 0);
    for (size_t i = 0; i < track.GetNumTrackSuspensions(); i++)
        SetVelocityOnChassis(*track.GetTrackSuspension(i)->GetCarrierBody(), *chassis_body, 0);

    // Track shoes and their other bodies
    for (size_t i = 0; i < num_shoes; i++) {
        auto shoe_body = track.GetTrackShoe(i)->GetShoeBody();
        SetVelocityOnChassis(*shoe_body, *chassis_body, shoe_omega[i]);
        shoe_body->SetPosDt(shoe_body->GetPosDt() + shoe_vel[i]);
        for (auto& body : shoe_bodies[i]) {
            if (body == shoe_body)
                continue;
            body->SetPosDt(shoe_body->PointSpeedLocalToParent(shoe_body->TransformPointParentToLocal(body->GetPos())));
            body->SetAngVelParent(shoe_body->GetAngVelParent());
        }
    }
}

// -----------------------------------------------------------------------------
// Get the complete state for the specified track shoe.
// -----------------------------------------------------------------------------
BodyState ChTrackAssembly::GetTrackShoeState(size_t id) const {
    BodyState state;

    state.pos = GetTrackShoePos(id);
    state.rot = GetTrackShoeRot(id);
    state.lin_vel = GetTrackShoeLinVel(id);
    state.ang_vel = GetTrackShoeAngVel(id);

    return state;
}

// -----------------------------------------------------------------------------
// Get the complete states for all track shoes.
// -----------------------------------------------------------------------------
void ChTrackAssembly::GetTrackShoeStates(BodyStates& states) const {
    size_t num_shoes = GetNumTrackShoes();
    assert(states.size() == num_shoes);

    for (size_t i = 0; i < num_shoes; ++i)
        states[i] = GetTrackShoeState(i);
}

// -----------------------------------------------------------------------------
// Initialize this track assembly subsystem.
// -----------------------------------------------------------------------------
void ChTrackAssembly::Initialize(std::shared_ptr<ChChassis> chassis, const ChVector3d& location, bool create_shoes) {
    m_parent = chassis;
    m_rel_loc = location;

    // Initialize the sprocket, idler, and brake
    GetSprocket()->Initialize(chassis, location + GetSprocketLocation(), this);
    m_brake->Initialize(chassis, GetSprocket());

    // Initialize the suspension subsystems
    for (size_t i = 0; i < m_suspensions.size(); ++i) {
        m_suspensions[i]->Initialize(chassis, location + GetRoadWhelAssemblyLocation(static_cast<int>(i)), this);
    }

    // Initialize the idler subsystem (after suspension, for idler templates that attach to a suspension arm)
    m_idler->Initialize(chassis, location + GetIdlerLocation(), this);

    // Initialize the roller subsystems (always attached to chassis body)
    for (size_t i = 0; i < m_rollers.size(); ++i) {
        m_rollers[i]->Initialize(chassis, chassis->GetBody(), location + GetRollerLocation(static_cast<int>(i)), this);
    }

    if (!create_shoes) {
        RemoveTrackShoes();
        return;
    }

    // Assemble the track. This positions all track shoes around the sprocket, road wheels, and idler
    // (implemented by derived classes)
    bool ccw = Assemble(chassis);

    // Loop over all track shoes
    // - allow them to connect themselves to their neighbor
    // - add terrain loads to chassis container (these are used only when co-simulating with external terrain)
    size_t num_shoes = GetNumTrackShoes();
    for (size_t i = 0; i < num_shoes; ++i) {
        auto this_shoe = GetTrackShoe(i);
        auto next_shoe = (i == num_shoes - 1) ? GetTrackShoe(0) : GetTrackShoe(i + 1);
        this_shoe->Connect(next_shoe, this, chassis.get(), ccw);
        auto fload = chrono_types::make_shared<ChLoadBodyForce>(this_shoe->GetShoeBody(), VNULL, false, VNULL, false);
        auto tload = chrono_types::make_shared<ChLoadBodyTorque>(this_shoe->GetShoeBody(), VNULL, false);
        fload->SetName(this_shoe->m_name + "_terrain_force");
        tload->SetName(this_shoe->m_name + "_terrain_torque");
        m_shoe_terrain_forces.push_back(fload);
        m_shoe_terrain_torques.push_back(tload);
        chassis->AddTerrainLoad(fload);
        chassis->AddTerrainLoad(tload);
    }

    // If the chassis moves (e.g., for a vehicle initialized with a non-zero forward velocity), start the track assembly
    // in the corresponding steady motion without slip
    std::vector<std::vector<std::shared_ptr<ChBody>>> shoe_bodies(num_shoes);
    for (size_t i = 0; i < num_shoes; ++i)
        shoe_bodies[i] = GetTrackShoe(i)->GetBodyList();
    InitializeTrackVelocities(*this, *chassis, shoe_bodies);

    // Mark as initialized
    ChPart::Initialize();
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::InitializeInertiaProperties() {
    m_mass = 0;

    GetSprocket()->AddMass(m_mass);

    m_idler->AddMass(m_mass);

    for (auto& suspension : m_suspensions)
        suspension->AddMass(m_mass);

    for (auto& roller : m_rollers)
        roller->AddMass(m_mass);

    for (size_t i = 0; i < GetNumTrackShoes(); ++i)
        GetTrackShoe(i)->AddMass(m_mass);
}

void ChTrackAssembly::UpdateInertiaProperties() {
    m_xform = m_parent->GetTransform().TransformLocalToParent(ChFrame<>(m_rel_loc, QUNIT));

    ChVector3d com(0);
    ChMatrix33<> inertia(0);

    GetSprocket()->AddInertiaProperties(com, inertia);

    m_idler->AddInertiaProperties(com, inertia);

    for (auto& suspension : m_suspensions)
        suspension->AddInertiaProperties(com, inertia);

    for (auto& roller : m_rollers)
        roller->AddInertiaProperties(com, inertia);

    for (size_t i = 0; i < GetNumTrackShoes(); ++i)
        GetTrackShoe(i)->AddInertiaProperties(com, inertia);

    m_com.SetPos(GetTransform().TransformPointParentToLocal(com / GetMass()));
    m_com.SetRot(GetTransform().GetRot());

    const ChMatrix33<>& A = GetTransform().GetRotMat();
    m_inertia = A.transpose() * (inertia - CompositeInertia::InertiaShiftMatrix(com)) * A;
}

// -----------------------------------------------------------------------------

ChTrackSuspension::ForceTorque ChTrackAssembly::ReportSuspensionForce(size_t id) const {
    return m_suspensions[id]->ReportSuspensionForce();
}

double ChTrackAssembly::ReportTrackLength() const {
    if (GetTrackShoe(0))
        return GetTrackShoe(0)->GetPitch() * GetNumTrackShoes();
    return 0;
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::SetSprocketVisualizationType(VisualizationType vis) {
    GetSprocket()->SetVisualizationType(vis);
}

void ChTrackAssembly::SetIdlerVisualizationType(VisualizationType vis) {
    GetIdler()->SetVisualizationType(vis);
}

void ChTrackAssembly::SetIdlerWheelVisualizationType(VisualizationType vis) {
    GetIdler()->GetIdlerWheel()->SetVisualizationType(vis);
}

void ChTrackAssembly::SetSuspensionVisualizationType(VisualizationType vis) {
    for (size_t i = 0; i < m_suspensions.size(); ++i) {
        m_suspensions[i]->SetVisualizationType(vis);
    }
}

void ChTrackAssembly::SetRoadWheelVisualizationType(VisualizationType vis) {
    for (size_t i = 0; i < m_suspensions.size(); ++i) {
        m_suspensions[i]->GetRoadWheel()->SetVisualizationType(vis);
    }
}

void ChTrackAssembly::SetRollerVisualizationType(VisualizationType vis) {
    for (size_t i = 0; i < m_rollers.size(); ++i) {
        m_rollers[i]->SetVisualizationType(vis);
    }
}

void ChTrackAssembly::SetTrackShoeVisualizationType(VisualizationType vis) {
    SetVisualizationType(vis);
    for (size_t i = 0; i < GetNumTrackShoes(); ++i) {
        GetTrackShoe(i)->SetVisualizationType(vis);
    }
}

// -----------------------------------------------------------------------------

// Update the state of this track assembly at the current time.
// -----------------------------------------------------------------------------
void ChTrackAssembly::Synchronize(double time, double braking) {
    // Zero out applied torque on sprocket axle
    GetSprocket()->m_axle->SetAppliedLoad(0.0);

    // Apply braking input
    m_brake->Synchronize(time, braking);
}

void ChTrackAssembly::Synchronize(double time, double braking, const TerrainForces& shoe_forces) {
    Synchronize(time, braking);

    // Apply track shoe forces
    for (size_t i = 0; i < GetNumTrackShoes(); ++i) {
        m_shoe_terrain_forces[i]->SetForce(shoe_forces[i].force, false);
        m_shoe_terrain_forces[i]->SetApplicationPoint(shoe_forces[i].point, false);
        m_shoe_terrain_torques[i]->SetTorque(shoe_forces[i].moment, false);
    }
}

void ChTrackAssembly::Advance(double step) {
    m_brake->Advance(step);
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::SetOutput(bool state) {
    m_output = state;
    GetSprocket()->SetOutput(state);
    m_brake->SetOutput(state);
    m_idler->SetOutput(state);
    for (auto suspension : m_suspensions)
        suspension->SetOutput(state);
    for (auto roller : m_rollers)
        roller->SetOutput(state);
    if (GetNumTrackShoes() > 0)
        GetTrackShoe(0)->SetOutput(state);
}

// -----------------------------------------------------------------------------

std::vector<std::shared_ptr<ChBody>> ChTrackAssembly::GetBodyList() const {
    std::vector<std::shared_ptr<ChBody>> bodies;

    {
        auto b = GetSprocket()->GetBodyList();
        bodies.insert(bodies.end(), b.begin(), b.end());
    }

    {
        auto b = m_idler->GetComponents().bodies;
        bodies.insert(bodies.end(), b.begin(), b.end());
    }

    for (auto& suspension : m_suspensions) {
        auto b = suspension->GetComponents().bodies;
        bodies.insert(bodies.end(), b.begin(), b.end());
    }

    for (auto& roller : m_rollers) {
        auto b = roller->GetBodyList();
        bodies.insert(bodies.end(), b.begin(), b.end());
    }

    for (size_t i = 0; i < GetNumTrackShoes(); ++i) {
        auto b = GetTrackShoe(i)->GetBodyList();
        bodies.insert(bodies.end(), b.begin(), b.end());
    }

    return bodies;
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::ExportComponentList(rapidjson::Document& jsonDocument) const {
    ChPart::ExportComponentList(jsonDocument);

    jsonDocument.AddMember("number shoes", static_cast<int>(GetNumTrackShoes()), jsonDocument.GetAllocator());

    {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        GetSprocket()->ExportComponentList(jsonSubDocument);
        jsonDocument.AddMember("sprocket", jsonSubDocument, jsonDocument.GetAllocator());
    }

    {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        m_brake->ExportComponentList(jsonSubDocument);
        jsonDocument.AddMember("brake", jsonSubDocument, jsonDocument.GetAllocator());
    }

    {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        m_idler->ExportComponentList(jsonSubDocument);
        jsonDocument.AddMember("idler", jsonSubDocument, jsonDocument.GetAllocator());
    }

    rapidjson::Value suspArray(rapidjson::kArrayType);
    for (auto suspension : m_suspensions) {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        suspension->ExportComponentList(jsonSubDocument);
        suspArray.PushBack(jsonSubDocument, jsonDocument.GetAllocator());
    }
    jsonDocument.AddMember("suspensions", suspArray, jsonDocument.GetAllocator());

    rapidjson::Value rollerArray(rapidjson::kArrayType);
    for (auto roller : m_rollers) {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        roller->ExportComponentList(jsonSubDocument);
        rollerArray.PushBack(jsonSubDocument, jsonDocument.GetAllocator());
    }
    jsonDocument.AddMember("rollers", rollerArray, jsonDocument.GetAllocator());

    if (GetNumTrackShoes() > 0) {
        rapidjson::Document jsonSubDocument(&jsonDocument.GetAllocator());
        jsonSubDocument.SetObject();
        GetTrackShoe(0)->ExportComponentList(jsonSubDocument);
        jsonDocument.AddMember("shoe 0", jsonSubDocument, jsonDocument.GetAllocator());
    }
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::InitializeOutput(ChOutput::Format output_format, ChOutput::Mode out_mode, const std::string& out_dir, const std::string& out_name) {
    // Resize output structures
    m_out_suspensions.resize(m_suspensions.size());
    m_out_rollers.resize(m_rollers.size());

    // For each vehicle subsystem, collect components from their parts
    m_out_sprocket.comp.push_back(&GetSprocket()->GetComponents());
    m_out_brake.comp.push_back(&m_brake->GetComponents());
    m_out_idler.comp.push_back(&m_idler->GetComponents());
    m_out_idler.comp.push_back(&m_idler->GetIdlerWheel()->GetComponents());
    if (GetNumTrackShoes() > 0)
        m_out_shoe.comp.push_back(&GetTrackShoe(0)->GetComponents());
    for (size_t i = 0; i < m_suspensions.size(); i++) {
        m_out_suspensions[i].comp.push_back(&m_suspensions[i]->GetComponents());
        m_out_suspensions[i].comp.push_back(&m_suspensions[i]->GetRoadWheel()->GetComponents());
    }
    for (size_t i = 0; i < m_rollers.size(); i++)
        m_out_rollers[i].comp.push_back(&m_rollers[i]->GetComponents());

    // For each vehicle subsystem, create its output DB
    switch (output_format) {
        case ChOutput::Format::ASCII:
            m_out_sprocket.db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_sprocket", out_mode);
            m_out_brake.db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_brake", out_mode);
            m_out_idler.db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_idler", out_mode);
            if (GetNumTrackShoes() > 0)
                m_out_shoe.db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_shoe_0", out_mode);
            for (size_t i = 0; i < m_suspensions.size(); i++)
                m_out_suspensions[i].db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_suspension_" + std::to_string(i), out_mode);
            for (size_t i = 0; i < m_rollers.size(); i++)
                m_out_rollers[i].db = chrono_types::make_unique<ChOutputASCII>(out_dir, out_name + "_roller_" + std::to_string(i), out_mode);
            break;
        case ChOutput::Format::HDF5:
#ifdef CHRONO_HAS_HDF5
            m_out_sprocket.db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_sprocket", out_mode);
            m_out_brake.db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_brake", out_mode);
            m_out_idler.db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_idler", out_mode);
            if (GetNumTrackShoes() > 0)
                m_out_shoe.db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_shoe_0", out_mode);
            for (size_t i = 0; i < m_suspensions.size(); i++)
                m_out_suspensions[i].db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_suspension_" + std::to_string(i), out_mode);
            for (size_t i = 0; i < m_rollers.size(); i++)
                m_out_rollers[i].db = chrono_types::make_unique<ChOutputHDF5>(out_dir, out_name + "_roller_" + std::to_string(i), out_mode);
#endif
            break;
    }
}

void ChTrackAssembly::WriteOutput(int frame, double time) const {
    m_out_sprocket.Write(frame, time);

    m_out_brake.Write(frame, time);

    m_out_idler.Write(frame, time);

    for (size_t i = 0; i < m_suspensions.size(); i++)
        m_out_suspensions[i].Write(frame, time);

    for (size_t i = 0; i < m_rollers.size(); i++)
        m_out_rollers[i].Write(frame, time);

    if (GetNumTrackShoes() > 0)
        m_out_shoe.Write(frame, time);
}

// -----------------------------------------------------------------------------

void ChTrackAssembly::SaveCheckpoint(ChCheckpoint& database) const {
    ChPart::SaveCheckpoint(database);

    GetSprocket()->SaveCheckpoint(database);

    m_brake->SaveCheckpoint(database);

    m_idler->SaveCheckpoint(database);

    for (const auto& suspension : m_suspensions) {
        suspension->SaveCheckpoint(database);
        suspension->GetRoadWheel()->SaveCheckpoint(database);
    }

    for (const auto roller : m_rollers) {
        roller->SaveCheckpoint(database);
    }

    for (int i = 0; i < GetNumTrackShoes(); i++) {
        GetTrackShoe(0)->SaveCheckpoint(database);
    }
}

void ChTrackAssembly::LoadCheckpoint(ChCheckpoint& database) {
    ChPart::LoadCheckpoint(database);

    GetSprocket()->LoadCheckpoint(database);

    m_brake->LoadCheckpoint(database);

    m_idler->LoadCheckpoint(database);

    for (const auto& suspension : m_suspensions) {
        suspension->LoadCheckpoint(database);
        suspension->GetRoadWheel()->LoadCheckpoint(database);
    }

    for (const auto roller : m_rollers) {
        roller->LoadCheckpoint(database);
    }

    for (int i = 0; i < GetNumTrackShoes(); i++) {
        GetTrackShoe(0)->LoadCheckpoint(database);
    }
}

// -----------------------------------------------------------------------------
// Log constraint violations
// -----------------------------------------------------------------------------
void ChTrackAssembly::LogConstraintViolations() {
    std::cout << "SPROCKET constraint violations\n";
    GetSprocket()->LogConstraintViolations();
    std::cout << "IDLER constraint violations\n";
    m_idler->LogConstraintViolations();
    for (size_t i = 0; i < m_suspensions.size(); i++) {
        std::cout << "SUSPENSION #" << i << " constraint violations\n";
        m_suspensions[i]->LogConstraintViolations();
    }
    for (size_t i = 0; i < m_rollers.size(); i++) {
        std::cout << "ROLLER #" << i << " constraint violations\n";
        m_rollers[i]->LogConstraintViolations();
    }
}

}  // end namespace vehicle
}  // end namespace chrono
