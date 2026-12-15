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
// Unit tests for ChSolverADMM:
// - step-size adjustment does not trigger redundant refactorization at iter == 0
// - symbolic sparsity analysis is reused when the KKT sparsity pattern repeats
// - structural changes with equal matrix size and nnz still re-run analysis
// - cold-start and warm-start paths agree with the analytic LCP solution
//
// =============================================================================

#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSolverADMM.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/solver/ChVariablesGeneric.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

class CountingSparseLU : public ChDirectSolverLS {
  public:
    virtual Type GetType() const override { return Type::CUSTOM; }

    unsigned int num_analyze = 0;
    unsigned int num_factorize = 0;

  private:
    virtual bool FactorizeMatrix(bool analyze) override {
        if (analyze) {
            m_engine.analyzePattern(m_mat);
            ++num_analyze;
        }
        m_engine.factorize(m_mat);
        ++num_factorize;
        return m_engine.info() == Eigen::Success;
    }

    virtual bool SolveSystem() override {
        m_sol = m_engine.solve(m_rhs);
        return m_engine.info() == Eigen::Success;
    }

    virtual void PrintErrorMessage() override {}

    Eigen::SparseLU<ChSparseMatrix, Eigen::COLAMDOrdering<int>> m_engine;
};

void BuildSystem(ChVariablesGeneric& v0,
                 ChVariablesGeneric& v1,
                 ChVariablesGeneric& v2,
                 ChConstraintTwoGeneric& c0,
                 ChSystemDescriptor& sysd,
                 bool couple_v1) {
    v0.GetMass()(0, 0) = 2.0;
    v1.GetMass()(0, 0) = 4.0;
    v2.GetMass()(0, 0) = 5.0;
    v0.GetInvMass()(0, 0) = 0.5;
    v1.GetInvMass()(0, 0) = 0.25;
    v2.GetInvMass()(0, 0) = 0.2;

    v0.Force()(0) = -6.0;
    v1.Force()(0) = 4.0;
    v2.Force()(0) = 10.0;

    c0 = ChConstraintTwoGeneric(&v0, couple_v1 ? &v1 : &v2);
    c0.SetMode(ChConstraint::Mode::UNILATERAL);
    c0.Get_Cq_a()(0) = 1.0;
    c0.Get_Cq_b()(0) = -1.0;
    c0.SetRightHandSide(0.0);

    sysd.BeginInsertion();
    sysd.InsertVariables(&v0);
    sysd.InsertVariables(&v1);
    sysd.InsertVariables(&v2);
    sysd.InsertConstraint(&c0);
    sysd.EndInsertion();
}

}  // namespace

TEST(ChSolverADMM, stepadjust_skip_iter0_and_symbolic_reuse) {
    for (auto accel : {ChSolverADMM::AdmmAcceleration::BASIC, ChSolverADMM::AdmmAcceleration::NESTEROV}) {
        for (bool warm_start : {false, true}) {
            ChVariablesGeneric v0(1), v1(1), v2(1);
            ChConstraintTwoGeneric c0;
            ChSystemDescriptor sysd;
            BuildSystem(v0, v1, v2, c0, sysd, true);

            auto ls = chrono_types::make_shared<CountingSparseLU>();
            ChSolverADMM admm(ls);
            admm.SetAcceleration(accel);
            admm.EnableWarmStart(warm_start);
            admm.SetDiagonalPreconditioner(true);
            admm.SetStepAdjustPolicy(ChSolverADMM::AdmmStepType::BALANCED_UNSCALED);
            admm.SetStepAdjustEach(1);
            admm.SetStepAdjustThreshold(1.0001);
            admm.SetTolerancePrimal(1e-10);
            admm.SetToleranceDual(1e-10);

            // 1) A 1-iteration solve runs only iter == 0: no redundant stepadjust refactorization is allowed.
            admm.SetMaxIterations(1);
            admm.Solve(sysd);
            EXPECT_EQ(ls->num_analyze, 1u) << "accel=" << accel << " warm=" << warm_start;
            EXPECT_EQ(ls->num_factorize, 1u) << "accel=" << accel << " warm=" << warm_start;

            // 2) Re-solving the exact same sparsity pattern reuses the symbolic analysis (num_analyze stays 1).
            admm.SetMaxIterations(200);
            admm.Solve(sysd);
            EXPECT_EQ(ls->num_analyze, 1u) << "accel=" << accel << " warm=" << warm_start;

            // Analytic check when c0 couples (v0, v1):
            //   v0 - v1 = 0 => (f0 + l)/m0 = (f1 - l)/m1 => (-6 + l)/2 = (4 - l)/4 => l = 16/3.
            const double l_expected_v1 = 16.0 / 3.0;
            EXPECT_NEAR(c0.GetLagrangeMultiplier(), l_expected_v1, 1e-7);

            // 3) Rewiring c0 from v1 to v2 keeps dim (4x4) and nnz unchanged, yet alters column indices;
            //    ADMM must detect the changed pattern and trigger a new symbolic analysis.
            ChSystemDescriptor sysd2;
            BuildSystem(v0, v1, v2, c0, sysd2, false);
            admm.Solve(sysd2);
            EXPECT_EQ(ls->num_analyze, 2u) << "accel=" << accel << " warm=" << warm_start;

            // Analytic check when c0 couples (v0, v2):
            //   (f0 + l)/m0 = (f2 - l)/m2 => (-6 + l)/2 = (10 - l)/5 => l = 50/7.
            const double l_expected_v2 = 50.0 / 7.0;
            EXPECT_NEAR(c0.GetLagrangeMultiplier(), l_expected_v2, 1e-7);
        }
    }
}
