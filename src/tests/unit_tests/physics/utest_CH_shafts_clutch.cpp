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
// Tests for ChShaftsClutch with direct and VI solvers.
//
// Two shafts A and B (inertias JA and JB), connected by a clutch [ c ]. Shaft A
// starts with speed wA0 and is loaded by a constant torque Ta, shaft B starts
// at rest:
//
//       A           B
//  Ta  ||---[ c ]---||
//
//  - Clutch with zero modulation, or disabled: no torque is transmitted, so
//      wA(t) = wA0 + Ta / JA * t,   wB(t) = 0
//    with any solver (a direct solver must not turn the clutch into a lock).
//  - Clutch with a torque limit larger than any torque required to lock it:
//    the shafts reach the common speed (JA * wA0 + JB * wB0) / (JA + JB) in the
//    first step (impulse), the reaction torque on A in that step being
//    JA * (w - wA0) / dt, and then accelerate together at Ta / (JA + JB).
//  - Switching the modulation from 0 to 1 and back to 0 changes the number of
//    constraints of the system between steps.
//
// =============================================================================

#include <cmath>
#include <memory>

#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsClutch.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChSolverADMM.h"

#include "gtest/gtest.h"

using namespace chrono;

const double JA = 0.5;     // inertia of shaft A
const double JB = 0.6;     // inertia of shaft B
const double wA0 = 30;     // initial speed of shaft A
const double Ta = 2;       // torque applied to shaft A
const double step = 1e-3;  // time step

class ShaftsClutchTest : public ::testing::TestWithParam<ChSolver::Type> {
  protected:
    void Create(ChTimestepper::Type integrator) {
        sys = std::make_unique<ChSystemNSC>();

        if (GetParam() == ChSolver::Type::ADMM)
            sys->SetSolver(chrono_types::make_shared<ChSolverADMM>());
        else
            sys->SetSolverType(GetParam());
        if (sys->GetSolver()->IsIterative())
            sys->GetSolver()->AsIterative()->SetMaxIterations(200);

        sys->SetTimestepperType(integrator);

        shaftA = chrono_types::make_shared<ChShaft>();
        shaftA->SetInertia(JA);
        shaftA->SetPosDt(wA0);
        shaftA->SetPosDt2(Ta / JA);  // consistent initial acceleration (used by HHT) for the shafts not coupled
        shaftA->SetAppliedLoad(Ta);
        sys->Add(shaftA);

        shaftB = chrono_types::make_shared<ChShaft>();
        shaftB->SetInertia(JB);
        sys->Add(shaftB);

        clutch = chrono_types::make_shared<ChShaftsClutch>();
        clutch->Initialize(shaftA, shaftB);
        sys->Add(clutch);
    }

    std::unique_ptr<ChSystemNSC> sys;
    std::shared_ptr<ChShaft> shaftA;
    std::shared_ptr<ChShaft> shaftB;
    std::shared_ptr<ChShaftsClutch> clutch;
};

// Clutch that cannot transmit any torque (zero modulation, or disabled): the shafts are independent.
TEST_P(ShaftsClutchTest, free) {
    for (auto integrator : {ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, ChTimestepper::Type::HHT}) {
        if (integrator == ChTimestepper::Type::HHT && GetParam() == ChSolver::Type::ADMM)
            continue;

        for (bool disabled : {false, true}) {
            Create(integrator);
            clutch->SetTorqueLimit(60);
            clutch->SetModulation(disabled ? 1 : 0);
            clutch->SetDisabled(disabled);

            int num_steps = 1000;
            for (int i = 0; i < num_steps; i++) {
                sys->DoStepDynamics(step);
                ASSERT_EQ(sys->GetNumConstraintsBilateral(), 0u);
            }

            double time = num_steps * step;
            ASSERT_NEAR(shaftA->GetPosDt(), wA0 + Ta / JA * time, 1e-8);
            ASSERT_NEAR(shaftB->GetPosDt(), 0.0, 1e-8);
            ASSERT_EQ(clutch->GetReaction1(), 0.0);
            ASSERT_EQ(clutch->GetReaction2(), 0.0);
        }
    }
}

// Clutch with a large torque limit: the shafts lock together.
TEST_P(ShaftsClutchTest, lock) {
    if (GetParam() == ChSolver::Type::ADMM)
        GTEST_SKIP() << "ADMM does not solve bilateral constraints exactly";

    Create(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    clutch->SetTorqueLimit(1e6);
    clutch->SetModulation(1);

    // First step: impulsive lock (the applied torque contributes the impulse Ta * dt)
    sys->DoStepDynamics(step);
    ASSERT_EQ(sys->GetNumConstraintsBilateral(), 1u);
    double w1 = (JA * wA0 + Ta * step) / (JA + JB);
    double T1 = JA * (w1 - wA0) / step - Ta;  // reaction torque on shaft A
    ASSERT_NEAR(shaftA->GetPosDt(), w1, 1e-8);
    ASSERT_NEAR(shaftB->GetPosDt(), w1, 1e-8);
    ASSERT_NEAR(clutch->GetReaction1(), T1, 1e-6 * std::abs(T1));
    ASSERT_NEAR(clutch->GetReaction2(), -T1, 1e-6 * std::abs(T1));

    // Then the shafts accelerate together, with reaction torque on shaft A equal to -Ta * JB / (JA + JB)
    int num_steps = 100;
    for (int i = 0; i < num_steps; i++)
        sys->DoStepDynamics(step);
    double w = w1 + Ta / (JA + JB) * (num_steps * step);
    ASSERT_NEAR(shaftA->GetPosDt(), w, 1e-8);
    ASSERT_NEAR(shaftB->GetPosDt(), w, 1e-8);
    ASSERT_NEAR(clutch->GetReaction1(), -Ta * JB / (JA + JB), 1e-6);
}

// Clutch released, engaged and released again: the number of constraints changes between steps.
TEST_P(ShaftsClutchTest, switching) {
    if (GetParam() == ChSolver::Type::ADMM)
        GTEST_SKIP() << "ADMM does not solve bilateral constraints exactly";

    Create(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    clutch->SetTorqueLimit(1e6);
    int num_steps = 100;
    double duration = num_steps * step;

    // Released: shaft A accelerates at Ta / JA, shaft B stays at rest
    clutch->SetModulation(0);
    for (int i = 0; i < num_steps; i++)
        sys->DoStepDynamics(step);
    ASSERT_EQ(sys->GetNumConstraintsBilateral(), 0u);
    double wA = wA0 + Ta / JA * duration;
    ASSERT_NEAR(shaftA->GetPosDt(), wA, 1e-8);
    ASSERT_NEAR(shaftB->GetPosDt(), 0.0, 1e-8);

    // Engaged: momentum JA * wA plus the impulse Ta * duration, shared by both shafts
    clutch->SetModulation(1);
    for (int i = 0; i < num_steps; i++)
        sys->DoStepDynamics(step);
    ASSERT_EQ(sys->GetNumConstraintsBilateral(), 1u);
    double w = (JA * wA + Ta * duration) / (JA + JB);
    ASSERT_NEAR(shaftA->GetPosDt(), w, 1e-8);
    ASSERT_NEAR(shaftB->GetPosDt(), w, 1e-8);

    // Released again: shaft A accelerates at Ta / JA, shaft B keeps its speed
    clutch->SetModulation(0);
    for (int i = 0; i < num_steps; i++)
        sys->DoStepDynamics(step);
    ASSERT_EQ(sys->GetNumConstraintsBilateral(), 0u);
    ASSERT_NEAR(shaftA->GetPosDt(), w + Ta / JA * duration, 1e-8);
    ASSERT_NEAR(shaftB->GetPosDt(), w, 1e-8);
    ASSERT_EQ(clutch->GetReaction1(), 0.0);
}

INSTANTIATE_TEST_SUITE_P(ChronoSolver, ShaftsClutchTest, ::testing::Values(ChSolver::Type::SPARSE_QR, ChSolver::Type::SPARSE_LU, ChSolver::Type::PSOR, ChSolver::Type::ADMM));
