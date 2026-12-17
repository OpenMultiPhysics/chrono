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
// Unit tests for opt-in stagnation early-exit in ChIterativeSolverVI
// (ChSolverPSOR, ChSolverBB, ChSolverAPGD):
//  - Default settings have stagnation window == 0 (disabled), leaving solver
//    iteration counts and solutions unchanged.
//  - On a feasible multi-contact VI problem, enabling stagnation early-exit
//    does not prematurely interrupt normal convergence to exact KKT reactions.
//  - On a multi-contact VI problem whose residual stagnates below the
//    configurable floor while tolerance is unreachable, opt-in stagnation
//    exits cleanly well before max_iterations, and lowering the floor below the
//    plateau suppresses early-exit.
//  - ArchiveOut / ArchiveIn round-trips the stagnation parameters cleanly.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <sstream>
#include <vector>

#include "chrono/serialization/ChArchiveBinary.h"
#include "chrono/solver/ChConstraintContactNormal.h"
#include "chrono/solver/ChConstraintContactTangential.h"
#include "chrono/solver/ChConstraintTuple.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverPSOR.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/solver/ChVariablesBodyOwnMass.h"
#include "chrono/solver/ChVariablesGeneric.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

std::vector<std::shared_ptr<ChIterativeSolverVI>> MakeSolvers() {
    return {chrono_types::make_shared<ChSolverPSOR>(), chrono_types::make_shared<ChSolverBB>(), chrono_types::make_shared<ChSolverAPGD>()};
}

// Helper holding a multi-contact VI problem:
// - 3 bodies resting on ground with 3 frictional contact triplets (9 constraints, mu = 0.5)
//   plus body-body tangential coupling.
// - Optionally an overconstrained unilateral contact pair on a 4th variable whose opposing
//   constraints (b = -2e-4) create an unreachable residual plateau around O(1e-4).
struct MultiContactVIProblem {
    ChVariablesBodyOwnMass ground;
    std::vector<ChVariablesBodyOwnMass> bodies;
    std::vector<std::unique_ptr<ChConstraintContactNormal>> normals;
    std::vector<std::unique_ptr<ChConstraintContactTangential>> tangents_u;
    std::vector<std::unique_ptr<ChConstraintContactTangential>> tangents_v;
    ChVariablesGeneric pinch_var;
    ChVariablesGeneric pinch_ground;
    std::unique_ptr<ChConstraintTwoGeneric> pinch_pos;
    std::unique_ptr<ChConstraintTwoGeneric> pinch_neg;
    ChSystemDescriptor sysd;

    std::vector<double> expected_fn;

    explicit MultiContactVIProblem(bool add_stagnating_pinch) : bodies(3), pinch_var(1), pinch_ground(1) {
        ground.SetDisabled(true);
        pinch_ground.SetDisabled(true);

        const double masses[3] = {1.0, 2.0, 1.5};
        const double forces_z[3] = {-10.0, -20.0, -15.0};
        const double forces_x[3] = {2.0, -3.0, 1.5};  // within friction cone mu = 0.5

        sysd.BeginInsertion();
        sysd.InsertVariables(&ground);

        for (int i = 0; i < 3; ++i) {
            bodies[i].SetBodyMass(masses[i]);
            bodies[i].SetBodyInertia(ChMatrix33<>(0.1 * masses[i]));
            bodies[i].Force().setZero();
            bodies[i].Force()(0) = forces_x[i];
            bodies[i].Force()(2) = forces_z[i];
            sysd.InsertVariables(&bodies[i]);
            expected_fn.push_back(-forces_z[i]);

            auto cn = std::make_unique<ChConstraintContactNormal>();
            auto cu = std::make_unique<ChConstraintContactTangential>();
            auto cv = std::make_unique<ChConstraintContactTangential>();

            auto make_tuple = [&](int comp) {
                auto* ta = new ChConstraintTuple_1vars<6>(&bodies[i]);
                auto* tb = new ChConstraintTuple_1vars<6>(&ground);
                ta->Cq1()(comp) = 1.0;
                return std::pair<ChConstraintTuple*, ChConstraintTuple*>{ta, tb};
            };

            auto [na, nb] = make_tuple(2);
            cn->SetTuples(na, nb);
            cn->SetFrictionCoefficient(0.5);
            cn->SetCohesion(0.0);
            cn->SetTangentialConstraintU(cu.get());
            cn->SetTangentialConstraintV(cv.get());
            cn->SetValid(true);

            auto [ua, ub] = make_tuple(0);
            cu->SetTuples(ua, ub);
            cu->SetValid(true);

            auto [va, vb] = make_tuple(1);
            cv->SetTuples(va, vb);
            cv->SetValid(true);

            sysd.InsertConstraint(cn.get());
            sysd.InsertConstraint(cu.get());
            sysd.InsertConstraint(cv.get());

            normals.push_back(std::move(cn));
            tangents_u.push_back(std::move(cu));
            tangents_v.push_back(std::move(cv));
        }

        if (add_stagnating_pinch) {
            pinch_var.GetMass()(0, 0) = 1.0;
            pinch_var.GetInvMass()(0, 0) = 1.0;
            pinch_var.Force()(0) = 0.0;
            sysd.InsertVariables(&pinch_var);
            sysd.InsertVariables(&pinch_ground);

            pinch_pos = std::make_unique<ChConstraintTwoGeneric>(&pinch_var, &pinch_ground);
            pinch_pos->SetMode(ChConstraint::Mode::UNILATERAL);
            pinch_pos->Get_Cq_a()(0) = 1.0;
            pinch_pos->Get_Cq_b()(0) = 0.0;
            pinch_pos->SetRightHandSide(-2e-4);

            pinch_neg = std::make_unique<ChConstraintTwoGeneric>(&pinch_var, &pinch_ground);
            pinch_neg->SetMode(ChConstraint::Mode::UNILATERAL);
            pinch_neg->Get_Cq_a()(0) = -1.0;
            pinch_neg->Get_Cq_b()(0) = 0.0;
            pinch_neg->SetRightHandSide(-2e-4);

            sysd.InsertConstraint(pinch_pos.get());
            sysd.InsertConstraint(pinch_neg.get());
        }

        sysd.EndInsertion();
    }
};

}  // namespace

TEST(ChIterativeSolverVIStagnation, DefaultDisabledAndFeasibleConvergence) {
    for (const auto& solver : MakeSolvers()) {
        EXPECT_EQ(solver->GetStagnationWindow(), 0);
        EXPECT_DOUBLE_EQ(solver->GetStagnationTolerance(), 1e-4);
        EXPECT_DOUBLE_EQ(solver->GetStagnationFloor(), 1e-2);

        MultiContactVIProblem prob(false);
        solver->SetMaxIterations(300);
        solver->SetTolerance(1e-10);
        solver->EnableWarmStart(false);

        const double err_default = solver->Solve(prob.sysd);
        const int iters_default = solver->GetIterations();
        EXPECT_LT(err_default, 1e-9);
        EXPECT_LT(iters_default, 300);

        for (size_t i = 0; i < 3; ++i)
            EXPECT_NEAR(prob.normals[i]->GetLagrangeMultiplier(), prob.expected_fn[i], 1e-7);

        // Enabling stagnation on a cleanly converging problem reaches the same solution
        solver->SetStagnationWindow(10);
        solver->SetStagnationTolerance(1e-4);
        const double err_enabled = solver->Solve(prob.sysd);
        EXPECT_LT(err_enabled, 1e-9);
        for (size_t i = 0; i < 3; ++i)
            EXPECT_NEAR(prob.normals[i]->GetLagrangeMultiplier(), prob.expected_fn[i], 1e-7);
    }
}

TEST(ChIterativeSolverVIStagnation, OptInEarlyExitAndFloorGuard) {
    const int max_iters = 300;
    const int stag_window = 10;

    for (const auto& solver : MakeSolvers()) {
        const std::string name = solver->GetTypeAsString();
        MultiContactVIProblem prob(true);

        solver->SetMaxIterations(max_iters);
        solver->SetTolerance(1e-12);
        solver->EnableWarmStart(false);

        // 1. Default (window = 0): unchanged behavior, hits max_iters
        ASSERT_EQ(solver->GetStagnationWindow(), 0) << name;
        const double err_off = solver->Solve(prob.sysd);
        EXPECT_EQ(solver->GetIterations(), max_iters) << name;
        EXPECT_TRUE(std::isfinite(err_off)) << name;

        // 2. Opt-in stagnation early-exit with default floor (1e-2)
        solver->SetStagnationWindow(stag_window);
        solver->SetStagnationTolerance(1e-4);
        const double err_on = solver->Solve(prob.sysd);
        const int iters_on = solver->GetIterations();

        EXPECT_GT(iters_on, stag_window) << name;
        EXPECT_LT(iters_on, max_iters / 2) << name;
        EXPECT_TRUE(std::isfinite(err_on)) << name;
        EXPECT_LE(err_on, solver->GetStagnationFloor()) << name;

        // Primary frictional contacts still satisfy exact static equilibrium
        for (size_t i = 0; i < 3; ++i)
            EXPECT_NEAR(prob.normals[i]->GetLagrangeMultiplier(), prob.expected_fn[i], 1e-5) << name << " contact " << i;

        // 3. Floor guard below the stagnation plateau suppresses early exit and matches default-off exactly
        solver->SetStagnationFloor(1e-7);
        const double err_guarded = solver->Solve(prob.sysd);
        EXPECT_EQ(solver->GetIterations(), max_iters) << name;
        EXPECT_DOUBLE_EQ(err_guarded, err_off) << name;
    }
}

TEST(ChIterativeSolverVIStagnation, ArchiveRoundtrip) {
    for (const auto& solver : MakeSolvers()) {
        solver->SetMaxIterations(120);
        solver->SetTolerance(1e-7);
        solver->SetStagnationWindow(12);
        solver->SetStagnationTolerance(5e-4);
        solver->SetStagnationFloor(2e-3);

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        {
            ChArchiveOutBinary archive_out(ss);
            solver->ArchiveOut(archive_out);
        }

        std::unique_ptr<ChIterativeSolverVI> loaded;
        if (solver->GetType() == ChSolver::Type::PSOR)
            loaded = std::make_unique<ChSolverPSOR>();
        else if (solver->GetType() == ChSolver::Type::BARZILAIBORWEIN)
            loaded = std::make_unique<ChSolverBB>();
        else
            loaded = std::make_unique<ChSolverAPGD>();

        {
            ChArchiveInBinary archive_in(ss);
            loaded->ArchiveIn(archive_in);
        }

        EXPECT_EQ(loaded->GetMaxIterations(), 120);
        EXPECT_DOUBLE_EQ(loaded->GetTolerance(), 1e-7);
        EXPECT_EQ(loaded->GetStagnationWindow(), 12);
        EXPECT_DOUBLE_EQ(loaded->GetStagnationTolerance(), 5e-4);
        EXPECT_DOUBLE_EQ(loaded->GetStagnationFloor(), 2e-3);
    }
}
