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
// Base class for a wheeled trailer system.
//
// =============================================================================

#include "chrono_vehicle/wheeled_vehicle/ChWheeledTrailer.h"
#include "chrono_vehicle/ChWorldFrame.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ChDeformableTire.h"

namespace chrono {
namespace vehicle {

// If the trailer moves and the wheel does not spin yet, start the wheel rolling without slip on a tire of given radius:
// set the angular velocity of the spindle and the speed of the corresponding suspension axle shaft.
static void InitializeWheelSpin(const ChAxleList& axles, std::shared_ptr<ChWheel> wheel, double radius) {
    auto spindle = wheel->GetSpindle();
    if (radius <= 0 || spindle->IsFixed() || spindle->GetAngVelLocal().y() != 0)
        return;

    // Forward speed of the wheel center (along the rolling direction, normal to the spindle axis and to the vertical)
    ChVector3d axis = spindle->GetRotMat().GetAxisY();
    ChVector3d fwd = Vcross(axis, ChWorldFrame::Vertical());
    if (fwd.Length() < 1e-6)
        return;
    double omega = Vdot(spindle->GetPosDt(), fwd.GetNormalized()) / radius;
    if (omega == 0)
        return;

    spindle->SetAngVelLocal(spindle->GetAngVelLocal() + ChVector3d(0, omega, 0));
    for (auto& axle : axles) {
        for (auto& w : axle->GetWheels()) {
            if (w == wheel) {
                // the suspension axle shaft spins opposite to the spindle
                axle->m_suspension->GetAxle(wheel->GetSide())->SetPosDt(-omega);
                return;
            }
        }
    }
}

ChWheeledTrailer::ChWheeledTrailer(const std::string& name, ChSystem* system) : m_name(name) {}

void ChWheeledTrailer::Initialize(std::shared_ptr<ChChassis> frontChassis) {
    m_chassis->Initialize(frontChassis, VehicleCollisionFamily::CHASSIS_FAMILY);
    m_connector->Initialize(frontChassis, m_chassis);
}

void ChWheeledTrailer::InitializeTire(std::shared_ptr<ChTire> tire,
                                      std::shared_ptr<ChWheel> wheel,
                                      VisualizationType tire_vis,
                                      ChTire::CollisionType tire_coll) {
    wheel->SetTire(tire);

    // If the trailer moves, its wheels start rolling without slip. A deformable tire takes the velocities of its nodes
    // from the wheel when it is initialized, so the wheel spin must be set first. The (effective) radius of other tire
    // models is known only after their initialization.
    bool deformable = std::dynamic_pointer_cast<ChDeformableTire>(tire) != nullptr;
    if (deformable)
        InitializeWheelSpin(m_axles, wheel, tire->GetRadius());
    tire->Initialize(wheel);
    if (!deformable)
        InitializeWheelSpin(m_axles, wheel, tire->GetRadius());

    tire->SetVisualizationType(tire_vis);
    tire->SetCollisionType(tire_coll);
}

void ChWheeledTrailer::SetChassisVisualizationType(VisualizationType vis) {
    m_chassis->SetVisualizationType(vis);
}

void ChWheeledTrailer::SetSuspensionVisualizationType(VisualizationType vis) {
    for (auto& axle : m_axles) {
        axle->m_suspension->SetVisualizationType(vis);
    }
}

void ChWheeledTrailer::SetWheelVisualizationType(VisualizationType vis) {
    for (auto& axle : m_axles) {
        for (auto& wheel : axle->m_wheels) {
            wheel->SetVisualizationType(vis);
        }
    }
}

void ChWheeledTrailer::SetTireVisualizationType(VisualizationType vis) {
    for (auto& axle : m_axles) {
        for (auto& wheel : axle->m_wheels) {
            if (wheel->GetTire())
                wheel->GetTire()->SetVisualizationType(vis);
        }
    }
}

// Synchronize the trailer subsystem at the specified time
void ChWheeledTrailer::Synchronize(double time, const DriverInputs& driver_inputs, const ChTerrain& terrain) {
    // Synchronize the trailer's axle subsystems
    // (this applies tire forces to suspension spindles and braking input)
    for (auto axle : m_axles) {
        for (auto& wheel : axle->GetWheels()) {
            wheel->GetTire()->Synchronize(time, terrain);
            axle->Synchronize(time, driver_inputs);
        }
    }
}

// Advance state of the trailer subsystem by the specified step
void ChWheeledTrailer::Advance(double step) {
    for (auto axle : m_axles) {
        for (auto& wheel : axle->GetWheels()) {
            wheel->GetTire()->Advance(step);
        }
        axle->Advance(step);
    }
}

}  // end namespace vehicle
}  // end namespace chrono
