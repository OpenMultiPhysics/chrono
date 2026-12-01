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
// Base class for a deformable tire (FEA or multibody)
//
// =============================================================================

#include "chrono/input_output/ChCheckpointASCII.h"

#include "chrono_vehicle/wheeled_vehicle/tire/ChDeformableTire.h"

namespace chrono {
namespace vehicle {

// -----------------------------------------------------------------------------
ChDeformableTire::ChDeformableTire(const std::string& name) : ChTire(name), m_pressure_enabled(true), m_contact_enabled(true) {}

// -----------------------------------------------------------------------------
void ChDeformableTire::Initialize(std::shared_ptr<ChWheel> wheel) {
    ChTire::Initialize(wheel);

    // If pressure was not explicitly specified, fall back to the default value.
    if (m_pressure_enabled && m_pressure <= 0)
        m_pressure = GetDefaultPressure();
}

// -----------------------------------------------------------------------------
double ChDeformableTire::GetTireMass() const {
    return m_mass;
}

ChVector3d ChDeformableTire::GetTireInertia() const {
    return m_inertia.diagonal();
}

// -----------------------------------------------------------------------------
void ChDeformableTire::WriteCheckpoint(ChCheckpoint::Format format, const std::string& filename) const {
    switch (format) {
        case ChCheckpoint::Format::ASCII: {
            ChCheckpointASCII database(ChCheckpoint::Type::COMPONENT);
            database.SetTime(m_wheel->GetSpindle()->GetChTime());
            SaveCheckpoint(database);
            database.WriteFile(filename);
            break;
        }
        default:
            std::cerr << "Error: unrecognized checkpoint format" << std::endl;
            throw std::runtime_error("Unrecognized checkpoint format");
    }
}

void ChDeformableTire::ReadCheckpoint(ChCheckpoint::Format format, const std::string& filename) {
    switch (format) {
        case ChCheckpoint::Format::ASCII: {
            ChCheckpointASCII database(ChCheckpoint::Type::COMPONENT);
            database.ReadFile(filename);
            LoadCheckpoint(database);
            break;
        }
        default:
            std::cerr << "Error: unrecognized checkpoint format" << std::endl;
            throw std::runtime_error("Unrecognized checkpoint format");
    }
}

// -----------------------------------------------------------------------------
TerrainForce ChDeformableTire::GetTireForce() const {
    TerrainForce tire_force;
    tire_force.point = m_wheel->GetPos();
    tire_force.force = ChVector3d(0, 0, 0);
    tire_force.moment = ChVector3d(0, 0, 0);
    return tire_force;
}

TerrainForce ChDeformableTire::ReportTireForceLocal(ChTerrain* terrain, ChCoordsys<>& tire_frame) const {
    // A loaded deformable tire deflects, so its undeformed outer disc reaches below the terrain when in contact. The
    // contact surface extends beyond the mesh by its node radius (node cloud) or thickness (triangle mesh), so a
    // stiff tire can carry load while its undeformed disc is still above the terrain by up to that amount.
    ChCoordsys<> frame;
    double depth;
    if (!CalculateContactFrame(terrain, frame, depth) || depth <= -m_contact_surface_dim)
        return TerrainForce();

    // Resultant of the tire-wheel connection reactions (global frame, at the wheel center) in the tire frame.
    tire_frame = frame;
    return TransformToTireFrame(ReportTireForce(terrain), frame);
}

}  // end namespace vehicle
}  // end namespace chrono
