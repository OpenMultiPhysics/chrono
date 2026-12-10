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
// Test ChSolverSparseLU and ChSolverSparseQR on 0x0 empty sparse matrices and
// empty system descriptors, including 2x2 -> 0x0 -> 2x2 transitions.
//
// =============================================================================

#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSystemDescriptor.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

template <typename SolverType>
void CheckEmptyDirectSolver() {
    SolverType solver;

    solver.A().resize(0, 0);
    solver.b().resize(0);

    EXPECT_TRUE(solver.SetupCurrent(true));
    EXPECT_TRUE(solver.SetupCurrent(false));
    EXPECT_DOUBLE_EQ(solver.SolveCurrent(), 1.0);
    EXPECT_EQ(solver.x().size(), 0);
    EXPECT_EQ(solver.GetNumSetupCalls(), 2u);
    EXPECT_EQ(solver.GetNumSolveCalls(), 1u);

    ChSystemDescriptor empty_desc;
    EXPECT_TRUE(solver.Setup(empty_desc, true));
    EXPECT_DOUBLE_EQ(solver.Solve(empty_desc), 1.0);

    // Transition 2x2 -> 0x0 -> 2x2 to verify cached analysis state stays consistent
    ChSparseMatrix mat2(2, 2);
    mat2.insert(0, 0) = 4.0;
    mat2.insert(0, 1) = 1.0;
    mat2.insert(1, 0) = 1.0;
    mat2.insert(1, 1) = 3.0;
    mat2.makeCompressed();

    solver.A() = mat2;
    solver.b().resize(2);
    solver.b() << 5.0, -7.0;  // solution: [2, -3]
    ASSERT_TRUE(solver.SetupCurrent(true));
    ASSERT_DOUBLE_EQ(solver.SolveCurrent(), 1.0);
    EXPECT_NEAR(solver.x()(0), 2.0, 1e-12);
    EXPECT_NEAR(solver.x()(1), -3.0, 1e-12);

    solver.A().resize(0, 0);
    solver.b().resize(0);
    EXPECT_TRUE(solver.SetupCurrent(false));
    EXPECT_DOUBLE_EQ(solver.SolveCurrent(), 1.0);
    EXPECT_EQ(solver.x().size(), 0);

    solver.A() = mat2;
    solver.b().resize(2);
    solver.b() << 5.0, -7.0;
    ASSERT_TRUE(solver.SetupCurrent(false));
    ASSERT_DOUBLE_EQ(solver.SolveCurrent(), 1.0);
    EXPECT_NEAR(solver.x()(0), 2.0, 1e-12);
    EXPECT_NEAR(solver.x()(1), -3.0, 1e-12);
}

}  // namespace

TEST(ChDirectSolverLS, empty_matrix) {
    CheckEmptyDirectSolver<ChSolverSparseLU>();
    CheckEmptyDirectSolver<ChSolverSparseQR>();
}
