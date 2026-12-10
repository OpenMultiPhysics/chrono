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
// Test linear solver setup failure propagation and recovery in
// ChTimestepperImplicit (EULER_IMPLICIT_LINEARIZED and NEWMARK).
//
// =============================================================================

#include <stdexcept>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

class FailingThenRecoveringSolver : public ChDirectSolverLS {
  public:
    virtual Type GetType() const override { return Type::CUSTOM; }

    bool fail_setup = false;
    unsigned int num_analyze = 0;

  private:
    virtual bool FactorizeMatrix(bool analyze) override {
        if (fail_setup)
            return false;
        if (analyze) {
            m_engine.analyzePattern(m_mat);
            num_analyze++;
        }
        m_engine.factorize(m_mat);
        return m_engine.info() == Eigen::Success;
    }

    virtual bool SolveSystem() override {
        m_sol = m_engine.solve(m_rhs);
        return m_engine.info() == Eigen::Success;
    }

    virtual void PrintErrorMessage() override {}

    Eigen::SparseLU<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_engine;
};

}  // namespace

TEST(ChTimestepperImplicit, solver_setup_failure_propagation) {
    for (auto type : {ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, ChTimestepper::Type::NEWMARK}) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(ChVector3d(0, -9.81, 0));
        sys.SetTimestepperType(type);
        auto solver = chrono_types::make_shared<FailingThenRecoveringSolver>();
        sys.SetSolver(solver);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetInertiaXX(ChVector3d(0.1, 0.1, 0.1));
        sys.AddBody(body);

        auto implicit = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());
        ASSERT_NE(implicit, nullptr);

        // With AcceptTerminatedStep(true), failed setup does not count as a solve and preserves analyze for recovery
        solver->fail_setup = true;
        implicit->AcceptTerminatedStep(true);
        sys.DoStepDynamics(1e-3);
        EXPECT_EQ(implicit->GetNumStepSolveCalls(), 0u);
        EXPECT_EQ(implicit->GetNumTerminated(), 1u);
        EXPECT_EQ(solver->num_analyze, 0u);

        solver->fail_setup = false;
        sys.DoStepDynamics(1e-3);
        EXPECT_EQ(solver->num_analyze, 1u);
        EXPECT_GT(implicit->GetNumStepSolveCalls(), 0u);

        // With AcceptTerminatedStep(false), failed setup propagates as a runtime_error
        solver->fail_setup = true;
        implicit->AcceptTerminatedStep(false);
        EXPECT_THROW(sys.DoStepDynamics(1e-3), std::runtime_error);
    }
}
