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
// Authors: Alessandro Tasora, Radu Serban
// =============================================================================

#include "chrono/physics/ChLinkLockBrake.h"

namespace chrono {

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChLinkLockBrake)

class ChLinkLockBrake_Mode_enum_mapper : public ChLinkLockBrake {
  public:
    CH_ENUM_MAPPER_BEGIN(Mode);
    CH_ENUM_VAL(Mode::ROTATION);
    CH_ENUM_VAL(Mode::TRANSLATEX);
    CH_ENUM_MAPPER_END(Mode);
};

ChLinkLockBrake::ChLinkLockBrake() : brake_torque(0), stick_ratio(1.1), brake_mode(Mode::ROTATION), last_dir(-1), must_stick(false) {
    // Mask: initialize our LinkMaskLF (lock formulation mask)
    mask.SetLockMask(false, false, false, false, false, false, false);
    BuildLink();
}

ChLinkLockBrake::ChLinkLockBrake(const ChLinkLockBrake& other) : ChLinkLock(other) {
    brake_torque = other.brake_torque;
    stick_ratio = other.stick_ratio;
    brake_mode = other.brake_mode;

    last_dir = other.last_dir;
    must_stick = other.must_stick;
}

void ChLinkLockBrake::SetBrakeMode(Mode mmode) {
    if (mmode != brake_mode) {
        brake_mode = mmode;

        // reset mask for default free brake
        mask.Constr_E3().SetMode(ChConstraint::Mode::FREE);
        mask.Constr_X().SetMode(ChConstraint::Mode::FREE);
        BuildLink();
        must_stick = false;
        last_dir = -1;
    }
}

void ChLinkLockBrake::SetDisabled(bool mdis) {
    ChLinkLock::SetDisabled(mdis);

    mask.Constr_E3().SetMode(ChConstraint::Mode::FREE);
    mask.Constr_X().SetMode(ChConstraint::Mode::FREE);
    BuildLink();
    must_stick = false;
}

// Switch between sticking and sliding. This is done here, at the beginning of a step and before the system counts the
// constraints, so that the number of constraints does not change while the time stepper iterates within a step.
void ChLinkLockBrake::Setup() {
    ChLinkLock::Setup();

    if (!marker1 || !marker2)
        return;

    // Relative position and speed at the current state (the link may not have been updated yet, as at the first step)
    marker1->UpdateState();
    marker2->UpdateState();
    UpdateRelMarkerCoords();

    ChConstraintTwoBodies& constraint = (brake_mode == Mode::ROTATION) ? mask.Constr_E3() : mask.Constr_X();
    bool can_stick = brake_torque != 0 && stick_ratio > 1.0;

    if (must_stick) {
        // Sticking: release when the reaction (the one acting on body 2) exceeds the static torque or force in two
        // consecutive steps, in the same direction. One step is not enough: the reaction of the first step after
        // sticking includes the impulse that cancels the residual relative speed, and with time steppers that impose
        // the constraints at position level (HHT, Newmark) this impulse alternates in sign over the following steps.
        double reaction = (brake_mode == Mode::ROTATION) ? react_torque.z() : react_force.x();
        int excess_dir = -1;
        if (std::abs(reaction) > stick_ratio * std::abs(brake_torque))
            excess_dir = (reaction > 0) ? 1 : 0;
        bool release = !can_stick || (excess_dir != -1 && excess_dir == last_dir);
        last_dir = excess_dir;
        if (release) {
            constraint.SetMode(ChConstraint::Mode::FREE);
            BuildLink();
            must_stick = false;
            // The relative speed is still zero: slide in the direction of the load carried by the constraint.
            last_dir = (reaction > 0) ? 1 : ((reaction < 0) ? 0 : -1);
            Update(GetChTime(), UpdateFlags::UPDATE_ALL_NO_VISUAL);
        }
        return;
    }

    // Sliding direction at the end of the last step
    double speed = (brake_mode == Mode::ROTATION) ? relWvel.z() : relM_dt.pos.x();
    int dir = (speed > 0) ? 1 : ((speed < 0) ? 0 : -1);

    if (can_stick && (dir == -1 || (last_dir != -1 && dir != last_dir))) {
        // The relative speed vanished or reversed during the last step: lock the relative rotation (translation) at
        // its current value. The lock-formulation constraint drives the relative coordinate to zero, so the frame of
        // marker 1 is moved to coincide with the current position about the Z axis (along the X axis) of marker 2.
        if (brake_mode == Mode::ROTATION) {
            double angle = 2 * std::atan2(relM.rot.e3(), relM.rot.e0());
            marker1->ImposeRelativeTransform(ChFramed(marker1->GetPos(), Qcross(marker1->GetRot(), QuatFromAngleZ(-angle))));
        } else {
            ChVector3d shift = marker2->GetAbsFrame().GetRotMat().GetAxisX() * relM.pos.x();
            marker1->ImposeAbsoluteTransform(ChFramed(marker1->GetAbsCoordsys().pos - shift, marker1->GetAbsCoordsys().rot));
        }
        constraint.SetMode(ChConstraint::Mode::LOCK);
        BuildLink();
        must_stick = true;
        last_dir = -1;
        Update(GetChTime(), UpdateFlags::UPDATE_ALL_NO_VISUAL);
        return;
    }

    if (dir != -1)
        last_dir = dir;
}

// Update forces: if not sticking, apply the brake torque (force) against the sliding direction found at the beginning
// of the step. The direction is kept during the step, so that the force does not switch sign while the time stepper
// iterates; a reversal of the relative speed is handled in Setup().
void ChLinkLockBrake::UpdateForces(double time) {
    // First, inherit to parent class
    ChLinkLock::UpdateForces(time);

    if (this->IsDisabled() || must_stick || brake_torque == 0 || last_dir == -1)
        return;

    double force = (last_dir == 1) ? -brake_torque : brake_torque;

    if (brake_mode == Mode::ROTATION)
        C_torque = Vadd(C_torque, Vmul(VECT_Z, force));
    else
        C_force = Vadd(C_force, Vmul(VECT_X, force));
}

void ChLinkLockBrake::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChLinkLockBrake>();

    // serialize parent class
    ChLinkLock::ArchiveOut(archive_out);

    // serialize all member data:
    archive_out << CHNVP(brake_torque);
    archive_out << CHNVP(stick_ratio);

    ChLinkLockBrake_Mode_enum_mapper::Mode_mapper typemapper;
    archive_out << CHNVP(typemapper(brake_mode), "ChLinkLockBrake__Mode");
}

/// Method to allow de serialization of transient data from archives.
void ChLinkLockBrake::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    /*int version =*/archive_in.VersionRead<ChLinkLockBrake>();

    // deserialize parent class
    ChLinkLock::ArchiveIn(archive_in);

    // deserialize all member data:
    archive_in >> CHNVP(brake_torque);
    archive_in >> CHNVP(stick_ratio);

    ChLinkLockBrake_Mode_enum_mapper::Mode_mapper typemapper;
    archive_in >> CHNVP(typemapper(brake_mode), "ChLinkLockBrake__Mode");
}

}  // end namespace chrono
