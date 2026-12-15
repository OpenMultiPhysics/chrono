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
// Unit test verifying ChSolverAPGD across backtracking line-search and gradient
// restart steps, checking exact KKT complementarity, primal-dual analytic
// solution, and equivalence of the reused gradient identity tmp = g + yNew.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/solver/ChVariablesGeneric.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChSolverAPGD, coupled_unilateral_lcp_and_projected_gradient_residual) {
    // Anisotropically weighted mass matrix so Schur complement N = Cq * M^-1 * Cq' has coupled off-diagonal terms
    // that trigger both Lipschitz backtracking and Nesterov momentum restarts in APGD.
    ChVariablesGeneric v0(1);
    ChVariablesGeneric v1(1);
    ChVariablesGeneric v2(1);
    v0.GetMass()(0, 0) = 1.0;
    v1.GetMass()(0, 0) = 0.05;
    v2.GetMass()(0, 0) = 0.05;
    v0.GetInvMass()(0, 0) = 1.0;
    v1.GetInvMass()(0, 0) = 20.0;
    v2.GetInvMass()(0, 0) = 20.0;

    ChConstraintTwoGeneric c0(&v0, &v1);
    c0.SetMode(ChConstraint::Mode::UNILATERAL);
    c0.Get_Cq_a()(0) = 1.0;
    c0.Get_Cq_b()(0) = 1.0;

    ChConstraintTwoGeneric c1(&v1, &v2);
    c1.SetMode(ChConstraint::Mode::UNILATERAL);
    c1.Get_Cq_a()(0) = 1.0;
    c1.Get_Cq_b()(0) = 1.0;

    ChConstraintTwoGeneric c2(&v2, &v0);
    c2.SetMode(ChConstraint::Mode::UNILATERAL);
    c2.Get_Cq_a()(0) = 1.0;
    c2.Get_Cq_b()(0) = 0.0;

    // Construct an exact unique KKT solution l* = [2.0, 1.0, 0.0] with gap w* = [0.0, 0.0, 5.0]:
    //   f = [1.0, 0.5, -0.5]
    //   v* = M^-1 * (f + Cq' * l*)
    //   b  = w* - Cq * v*
    ChMatrixDynamic<> Cq(3, 3);
    Cq << 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0;
    ChVectorDynamic<> Minv_diag(3);
    Minv_diag << 1.0, 20.0, 20.0;
    ChVectorDynamic<> f(3);
    f << 1.0, 0.5, -0.5;
    ChVectorDynamic<> l_exact(3);
    l_exact << 2.0, 1.0, 0.0;
    ChVectorDynamic<> w_exact(3);
    w_exact << 0.0, 0.0, 5.0;

    const ChVectorDynamic<> v_exact = Minv_diag.asDiagonal() * (f + Cq.transpose() * l_exact);
    const ChVectorDynamic<> b = w_exact - Cq * v_exact;

    v0.Force()(0) = f(0);
    v1.Force()(0) = f(1);
    v2.Force()(0) = f(2);
    c0.SetRightHandSide(b(0));
    c1.SetRightHandSide(b(1));
    c2.SetRightHandSide(b(2));

    ChSystemDescriptor sysd;
    sysd.BeginInsertion();
    sysd.InsertVariables(&v0);
    sysd.InsertVariables(&v1);
    sysd.InsertVariables(&v2);
    sysd.InsertConstraint(&c0);
    sysd.InsertConstraint(&c1);
    sysd.InsertConstraint(&c2);
    sysd.EndInsertion();

    for (bool precond : {true, false}) {
        ChSolverAPGD solver;
        solver.SetMaxIterations(500);
        solver.SetTolerance(1e-11);
        solver.EnableWarmStart(false);
        solver.EnableDiagonalPreconditioner(precond);

        const double res = solver.Solve(sysd);
        EXPECT_LT(res, 1e-10) << "precond=" << precond;

        ChVectorDynamic<> l_sol(3);
        sysd.FromConstraintsToVector(l_sol, false);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(l_sol(i), l_exact(i), 1e-9) << "l[" << i << "] precond=" << precond;

        ChVectorDynamic<> v_sol(3);
        sysd.FromVariablesToVector(v_sol, false);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(v_sol(i), v_exact(i), 1e-9) << "v[" << i << "] precond=" << precond;

        // Verify the final returned projected-gradient residual directly from N * l_sol - r
        ChVectorDynamic<> r_rhs(3);
        sysd.SchurComplementRHS(r_rhs);
        ChVectorDynamic<> g_exact(3);
        sysd.SchurComplementProduct(g_exact, l_sol);
        g_exact -= r_rhs;
        const double gdiff = 1.0 / (3.0 * 3.0);
        ChVectorDynamic<> gstep = l_sol - gdiff * g_exact;
        ChVectorDynamic<> gproj = gstep;
        sysd.ConstraintsProject(gproj);
        const double res_exact = (g_exact + (gstep - gproj) / gdiff).norm();
        EXPECT_NEAR(res, res_exact, 1e-11) << "precond=" << precond;
    }
}
