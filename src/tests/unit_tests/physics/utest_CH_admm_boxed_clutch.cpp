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
// Tests for ChSolverADMM with boxed constraints (ChShaftsClutch) and empty
// zero-DOF systems.
//
// 1. Slipping clutch: shaft A (inertia J = 0.05 kg*m^2) driven by a constant
//    applied torque T_a = 25 N*m and connected to a fixed shaft B through a
//    ChShaftsClutch with torque limit T_max = 10 N*m. Because T_a > T_max, the
//    clutch must slip at its saturation limit:
//      reaction on A = -10.0 N*m,  alpha_A = (25 - 10) / 0.05 = 300 rad/s^2.
//    Both BASIC and NESTEROV acceleration modes, with and without diagonal
//    preconditioning, must honor the boxed multiplier bounds and adaptive
//    penalty.
// 2. Empty / fixed-only zero-DOF system (nv = 0, nc = 0) under ChSolverADMM
//    with ChSolverSparseLU must advance steps cleanly without hanging.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsClutch.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSolverADMM.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChSolverADMM, boxed_clutch_slipping) {
    const double inertia = 0.05;
    const double applied_torque = 25.0;
    const double max_torque = 10.0;
    const double dt = 1e-3;
    const int num_steps = 50;

    const double expected_accel = (applied_torque - max_torque) / inertia;
    const double expected_speed = expected_accel * (num_steps * dt);

    for (auto accel : {ChSolverADMM::AdmmAcceleration::BASIC, ChSolverADMM::AdmmAcceleration::NESTEROV}) {
        for (bool precond : {false, true}) {
            ChSystemNSC sys;

            auto solver = chrono_types::make_shared<ChSolverADMM>();
            solver->SetAcceleration(accel);
            solver->SetDiagonalPreconditioner(precond);
            solver->SetMaxIterations(500);
            solver->SetTolerancePrimal(1e-8);
            solver->SetToleranceDual(1e-8);
            sys.SetSolver(solver);

            auto shaftA = chrono_types::make_shared<ChShaft>();
            shaftA->SetInertia(inertia);
            shaftA->SetAppliedLoad(applied_torque);
            sys.AddShaft(shaftA);

            auto shaftB = chrono_types::make_shared<ChShaft>();
            shaftB->SetFixed(true);
            sys.AddShaft(shaftB);

            auto clutch = chrono_types::make_shared<ChShaftsClutch>();
            clutch->Initialize(shaftA, shaftB);
            clutch->SetTorqueLimit(max_torque);
            sys.Add(clutch);

            for (int k = 0; k < num_steps; k++)
                sys.DoStepDynamics(dt);

            const std::string tag = std::string(accel == ChSolverADMM::AdmmAcceleration::BASIC ? "BASIC" : "NESTEROV") + (precond ? " + precond" : " + no_precond");

            EXPECT_TRUE(std::isfinite(solver->GetErrorPrimal())) << tag;
            EXPECT_TRUE(std::isfinite(solver->GetErrorDual())) << tag;
            EXPECT_NEAR(clutch->GetReaction1(), -max_torque, 1e-2) << tag;
            EXPECT_NEAR(clutch->GetReaction2(), max_torque, 1e-2) << tag;
            EXPECT_NEAR(shaftA->GetPosDt2(), expected_accel, 0.2) << tag;
            EXPECT_NEAR(shaftA->GetPosDt(), expected_speed, 1e-2) << tag;
        }
    }
}

TEST(ChSolverADMM, empty_system_zero_dofs) {
    const double dt = 1e-3;
    const int num_steps = 10;

    for (auto accel : {ChSolverADMM::AdmmAcceleration::BASIC, ChSolverADMM::AdmmAcceleration::NESTEROV}) {
        for (bool add_fixed_bodies : {false, true}) {
            for (bool use_hht : {false, true}) {
                ChSystemSMC sys;

                auto ls = chrono_types::make_shared<ChSolverSparseLU>();
                auto solver = chrono_types::make_shared<ChSolverADMM>(ls);
                solver->SetAcceleration(accel);
                solver->SetDiagonalPreconditioner(true);
                sys.SetSolver(solver);

                if (use_hht) {
                    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
                    hht->SetStepControl(false);
                    sys.SetTimestepper(hht);
                }

                if (add_fixed_bodies) {
                    auto b1 = chrono_types::make_shared<ChBody>();
                    b1->SetFixed(true);
                    sys.AddBody(b1);

                    auto b2 = chrono_types::make_shared<ChBody>();
                    b2->SetPos(ChVector3d(1, 0, 0));
                    b2->SetFixed(true);
                    sys.AddBody(b2);
                }

                sys.Setup();
                EXPECT_EQ(sys.GetSystemDescriptor()->CountActiveVariables(), 0);
                EXPECT_EQ(sys.GetSystemDescriptor()->CountActiveConstraints(), 0);

                for (int k = 0; k < num_steps; k++)
                    sys.DoStepDynamics(dt);

                EXPECT_NEAR(sys.GetChTime(), num_steps * dt, 1e-12);
                EXPECT_EQ(solver->GetIterations(), 0);
                EXPECT_DOUBLE_EQ(solver->GetErrorPrimal(), 0.0);
                EXPECT_DOUBLE_EQ(solver->GetErrorDual(), 0.0);
            }
        }
    }
}
