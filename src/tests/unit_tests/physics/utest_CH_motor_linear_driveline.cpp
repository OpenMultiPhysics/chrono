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
// Tests for ChLinkMotorLinearDriveline with moving and rotating guide bodies.
//
// A slider and guide are connected by ChLinkMotorLinearDriveline in zero
// gravity with an internal 1D driveline (ChShaftsPlanetary +
// ChShaftsMotorSpeed) driving relative motion along Z. When the guide
// translates faster than the constraint recovery clamp (0.6 m/s) or rotates
// faster than 0.6 rad/s, the guide-side inner shafts (innershaft2lin and
// innershaft2rot) must track the guide velocity with zero lag and exact
// conservation of total linear and angular momentum.
//
// =============================================================================

#include <cmath>

#include "chrono/functions/ChFunctionConst.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkMotorLinearDriveline.h"
#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsMotorSpeed.h"
#include "chrono/physics/ChShaftsPlanetary.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/utils/ChConstants.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

void RunDrivelineTest(double v2_z0, double omega2_0, const ChVector3d& rot_dir, ChTimestepper::Type stepper_type) {
    const double m1 = 2.0;
    const double m2 = 3.0;
    const double m_s1 = 1.5;
    const double m_s2 = 2.5;
    const double I1_z = 0.4;
    const double I2_z = 0.5;
    const double I_s2rot = 0.3;
    const double I_B = 0.2;
    const double ratio_pinion = 5.0;  // v_s1 - v_s2 = omega_B / ratio_pinion
    const double omega_drive = 10.0;  // rad/s constant motor speed between shaftB and innershaft2rot
    const double dt = 1e-3;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetMaxPenetrationRecoverySpeed(0.6);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(stepper_type);
    if (stepper_type == ChTimestepper::Type::HHT) {
        auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(sys.GetTimestepper());
        hht->SetAlpha(-0.2);
        hht->SetStepControl(false);
    }

    const ChVector3d w0 = rot_dir * omega2_0;
    const double wB0 = omega2_0 + omega_drive;
    const double v_rel0 = wB0 / ratio_pinion;

    auto guide = chrono_types::make_shared<ChBody>();
    guide->SetMass(m2);
    guide->SetInertiaXX(ChVector3d(0.5, 0.5, I2_z));
    guide->SetPosDt(ChVector3d(0, 0, v2_z0));
    guide->SetAngVelLocal(w0);
    sys.AddBody(guide);

    auto slider = chrono_types::make_shared<ChBody>();
    slider->SetMass(m1);
    slider->SetInertiaXX(ChVector3d(0.4, 0.4, I1_z));
    slider->SetPosDt(ChVector3d(0, 0, v2_z0 + v_rel0));
    slider->SetAngVelLocal(w0);
    sys.AddBody(slider);

    auto motor = chrono_types::make_shared<ChLinkMotorLinearDriveline>();
    motor->Initialize(slider, guide, ChFrame<>(VNULL, QUNIT));
    motor->SetInnerShaft2RotDirection(rot_dir);
    motor->GetInnerShaft1Lin()->SetInertia(m_s1);
    motor->GetInnerShaft2Lin()->SetInertia(m_s2);
    motor->GetInnerShaft2Rot()->SetInertia(I_s2rot);
    motor->GetInnerShaft1Lin()->SetPosDt(v2_z0 + v_rel0);
    motor->GetInnerShaft2Lin()->SetPosDt(v2_z0);
    motor->GetInnerShaft2Rot()->SetPosDt(omega2_0);
    sys.Add(motor);

    auto shaftB = chrono_types::make_shared<ChShaft>();
    shaftB->SetInertia(I_B);
    shaftB->SetPosDt(wB0);
    sys.AddShaft(shaftB);

    auto drive = chrono_types::make_shared<ChShaftsMotorSpeed>();
    drive->Initialize(shaftB, motor->GetInnerShaft2Rot());
    drive->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(omega_drive));
    sys.Add(drive);

    auto rack = chrono_types::make_shared<ChShaftsPlanetary>();
    rack->Initialize(motor->GetInnerShaft2Lin(), shaftB, motor->GetInnerShaft1Lin());
    rack->SetTransmissionRatios(-1.0, -1.0 / ratio_pinion, 1.0);
    sys.Add(rack);

    const double M1 = m1 + m_s1;
    const double M2 = m2 + m_s2;
    const double M_red = M1 * M2 / (M1 + M2);
    const double I_reflected = M_red / (ratio_pinion * ratio_pinion);
    const double Pz0 = M1 * (v2_z0 + v_rel0) + M2 * v2_z0;
    const double Lz_eff0 = (I1_z + I2_z + I_s2rot) * omega2_0 + (I_B + I_reflected) * wB0;

    while (sys.GetChTime() < 0.75 - dt / 2) {
        sys.DoStepDynamics(dt);

        const ChVector3d guide_z = guide->GetRotMat().GetAxisZ();
        const double v2_along_z = guide->GetPosDt().Dot(guide_z);
        const double v1_along_z = slider->GetPosDt().Dot(guide_z);
        const double w2_along_dir = guide->GetAngVelLocal().Dot(rot_dir);

        // Zero lag on inner shafts relative to guide and slider.
        // Under 1st-order EULER_IMPLICIT_LINEARIZED, when the guide rotates about an axis orthogonal to Z
        // the linear-shaft constraint is enforced along the step-start Z axis, leaving an O(w * dt) ~ 3e-3 m/s
        // projection residual after the orientation update (compared to the 0.6 m/s clamp-saturation lag).
        const double lin_vel_tol = (rot_dir.z() > 0.9) ? 1e-8 : 5e-3;
        const double lin_pos_tol = (rot_dir.z() > 0.9) ? 1e-8 : 1e-5;
        EXPECT_NEAR(motor->GetInnerShaft2Lin()->GetPosDt(), v2_along_z, lin_vel_tol);
        EXPECT_NEAR(motor->GetInnerShaft1Lin()->GetPosDt(), v1_along_z, lin_vel_tol);
        EXPECT_NEAR(motor->GetInnerShaft2Rot()->GetPosDt(), w2_along_dir, 1e-8);
        EXPECT_NEAR(shaftB->GetPosDt() - motor->GetInnerShaft2Rot()->GetPosDt(), omega_drive, 1e-8);
        EXPECT_NEAR(motor->GetMotorPos() - (motor->GetInnerShaft1Lin()->GetPos() - motor->GetInnerShaft2Lin()->GetPos()), 0.0, lin_pos_tol);

        // When rot_dir == VECT_Z, the guide Z axis stays fixed in space so Pz and Lz_eff are strictly conserved
        if (rot_dir.z() > 0.9) {
            const double Pz =
                m1 * slider->GetPosDt().z() + m_s1 * motor->GetInnerShaft1Lin()->GetPosDt() + m2 * guide->GetPosDt().z() + m_s2 * motor->GetInnerShaft2Lin()->GetPosDt();
            // ChShaftsPlanetary (-1, -1/r, +1) has no housing shaft, so its pinion reaction torque -lambda/r
            // equals -(M_red / r^2) * a_B and shifts the conserved angular momentum by I_reflected * w_B.
            const double Lz_eff = I1_z * slider->GetAngVelLocal().z() + I2_z * guide->GetAngVelLocal().z() + I_s2rot * motor->GetInnerShaft2Rot()->GetPosDt() +
                                  (I_B + I_reflected) * shaftB->GetPosDt();
            EXPECT_NEAR(Pz, Pz0, 1e-8);
            EXPECT_NEAR(Lz_eff, Lz_eff0, 1e-8);

            // Closed-form velocity check from momentum conservation
            const double I_stator = I1_z + I2_z + I_s2rot;
            const double I_rotor = I_B + I_reflected;
            const double w2_exact = (Lz_eff0 - I_rotor * omega_drive) / (I_stator + I_rotor);
            const double wB_exact = w2_exact + omega_drive;
            const double vrel_exact = wB_exact / ratio_pinion;
            const double v2_exact = (Pz0 - M1 * vrel_exact) / (M1 + M2);
            EXPECT_NEAR(guide->GetAngVelLocal().z(), w2_exact, 1e-8);
            EXPECT_NEAR(guide->GetPosDt().z(), v2_exact, 1e-8);
        }
    }
}

void RunDirectLinearDriveTest() {
    const double m1 = 2.0;
    const double m2 = 3.0;
    const double m_s1 = 1.5;
    const double m_s2 = 2.5;
    const double I1_z = 0.4;
    const double I2_z = 0.5;
    const double I_s2rot = 0.3;
    const double v2_z0 = 2.0;
    const double omega2_0 = 2.5;
    const double v_drive = 1.2;
    const double dt = 1e-3;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetMaxPenetrationRecoverySpeed(0.6);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto guide = chrono_types::make_shared<ChBody>();
    guide->SetMass(m2);
    guide->SetInertiaXX(ChVector3d(0.5, 0.5, I2_z));
    guide->SetPosDt(ChVector3d(0, 0, v2_z0));
    guide->SetAngVelLocal(ChVector3d(0, 0, omega2_0));
    sys.AddBody(guide);

    auto slider = chrono_types::make_shared<ChBody>();
    slider->SetMass(m1);
    slider->SetInertiaXX(ChVector3d(0.4, 0.4, I1_z));
    slider->SetPosDt(ChVector3d(0, 0, v2_z0 + v_drive));
    slider->SetAngVelLocal(ChVector3d(0, 0, omega2_0));
    sys.AddBody(slider);

    auto motor = chrono_types::make_shared<ChLinkMotorLinearDriveline>();
    motor->Initialize(slider, guide, ChFrame<>(VNULL, QUNIT));
    motor->GetInnerShaft1Lin()->SetInertia(m_s1);
    motor->GetInnerShaft2Lin()->SetInertia(m_s2);
    motor->GetInnerShaft2Rot()->SetInertia(I_s2rot);
    motor->GetInnerShaft1Lin()->SetPosDt(v2_z0 + v_drive);
    motor->GetInnerShaft2Lin()->SetPosDt(v2_z0);
    motor->GetInnerShaft2Rot()->SetPosDt(omega2_0);
    sys.Add(motor);

    auto drive = chrono_types::make_shared<ChShaftsMotorSpeed>();
    drive->Initialize(motor->GetInnerShaft1Lin(), motor->GetInnerShaft2Lin());
    drive->SetSpeedFunction(chrono_types::make_shared<ChFunctionConst>(v_drive));
    sys.Add(drive);

    const double Pz0 = (m1 + m_s1) * (v2_z0 + v_drive) + (m2 + m_s2) * v2_z0;
    const double Lz0 = (I1_z + I2_z + I_s2rot) * omega2_0;

    while (sys.GetChTime() < 0.5 - dt / 2) {
        sys.DoStepDynamics(dt);

        EXPECT_NEAR(motor->GetInnerShaft2Lin()->GetPosDt(), guide->GetPosDt().z(), 1e-9);
        EXPECT_NEAR(motor->GetInnerShaft1Lin()->GetPosDt(), slider->GetPosDt().z(), 1e-9);
        EXPECT_NEAR(motor->GetInnerShaft2Rot()->GetPosDt(), guide->GetAngVelLocal().z(), 1e-9);
        EXPECT_NEAR(motor->GetMotorPos() - (motor->GetInnerShaft1Lin()->GetPos() - motor->GetInnerShaft2Lin()->GetPos()), 0.0, 1e-9);

        const double Pz = m1 * slider->GetPosDt().z() + m_s1 * motor->GetInnerShaft1Lin()->GetPosDt() + m2 * guide->GetPosDt().z() + m_s2 * motor->GetInnerShaft2Lin()->GetPosDt();
        const double Lz = I1_z * slider->GetAngVelLocal().z() + I2_z * guide->GetAngVelLocal().z() + I_s2rot * motor->GetInnerShaft2Rot()->GetPosDt();
        EXPECT_NEAR(Pz, Pz0, 1e-9);
        EXPECT_NEAR(Lz, Lz0, 1e-9);
    }
}

}  // namespace

TEST(ChLinkMotorLinearDriveline, moving_guide_translation) {
    RunDrivelineTest(2.0, 0.0, VECT_Z, ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
}

TEST(ChLinkMotorLinearDriveline, direct_linear_drive_conservation) {
    RunDirectLinearDriveTest();
}

TEST(ChLinkMotorLinearDriveline, rotating_guide_z_and_translation) {
    RunDrivelineTest(2.0, 2.5, VECT_Z, ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
}

TEST(ChLinkMotorLinearDriveline, rotating_guide_y_orthogonal) {
    RunDrivelineTest(1.5, 2.5, VECT_Y, ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
}

TEST(ChLinkMotorLinearDriveline, rotating_and_translating_guide_hht) {
    RunDrivelineTest(2.0, 2.5, VECT_Z, ChTimestepper::Type::HHT);
}
