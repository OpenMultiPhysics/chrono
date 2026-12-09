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

#ifndef CHLINKBRAKE_H
#define CHLINKBRAKE_H

#include "chrono/physics/ChLinkLock.h"

namespace chrono {

/// Link representing a brake between two rigid bodies,
/// including the sticking effect.
/// It could be used to represent also linear brakes.
/// This constraint can behave also as a clutch.
///
/// While sliding, the brake applies the brake torque (or force) against the relative motion about the Z axis (or
/// along the X axis) of the link frame. When the relative speed reverses or vanishes, the brake sticks: the relative
/// rotation (or translation) is locked at its current value until the reaction exceeds the static torque, i.e. the
/// sticking coefficient times the brake torque. The stick-slip state is switched at the beginning of a time step.
///
///  ***OBSOLETE***: consider using a ChLinkMotorRotation and add a ChShaftsClutch between shafts
class ChApi ChLinkLockBrake : public ChLinkLock {
  public:
    enum class Mode { ROTATION, TRANSLATEX };

    ChLinkLockBrake();
    ChLinkLockBrake(const ChLinkLockBrake& other);
    virtual ~ChLinkLockBrake() {}

    /// "Virtual" copy constructor (covariant return type).
    virtual ChLinkLockBrake* Clone() const override { return new ChLinkLockBrake(*this); }

    /// Switch between sticking and sliding, at the beginning of a step.
    virtual void Setup() override;

    virtual void UpdateForces(double time) override;

    virtual void SetDisabled(bool mdis) override;

    double GetBrakeTorque() const { return brake_torque; }

    void SetBrakeTorque(double mset) { brake_torque = mset; }

    double GetStickingCoeff() const { return stick_ratio; }

    /// Set the sticking coefficient, as a ratio respect to the brake torque.
    /// If less than 1, the brake will not have any sticking effect.
    void SetStickingCoeff(double mset) { stick_ratio = mset; }

    Mode GetBrakeMode() const { return brake_mode; }

    void SetBrakeMode(Mode mmode);

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive_out) override;

    /// Method to allow deserialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive_in) override;

  protected:
    double brake_torque;  ///< applied torque.
    double stick_ratio;  ///< static sticking torque = stick ratio * brake torque (if <1, sticking effect is turned off)

    Mode brake_mode;  ///< default works as traditional rotating brake, but can also be linear, on x

    int last_dir;     ///< sliding direction (1= positive, 0= negative, -1= none), or direction of excess reaction while sticking -- internal
    bool must_stick;  ///< true while the brake sticks (the relative DOF is locked) -- internal
};

CH_CLASS_VERSION(ChLinkLockBrake, 0)

}  // end namespace chrono

#endif
