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
// Tests for ChSystemDescriptor mass-factor scaling (c_a != 1) in Schur
// complement operations and iterative VI solvers (PSOR, PJacobi, APGD, BB),
// including HHT time integration where c_a = 1 / (1 + alpha) != 1.
//
// =============================================================================

#include <cmath>
#include <memory>

#include "chrono/physics/ChShaft.h"
#include "chrono/physics/ChShaftsGear.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverPJacobi.h"
#include "chrono/solver/ChSolverPSOR.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/solver/ChVariablesGeneric.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChSchurMassFactor, descriptor_schur_complement_scaling) {
    const double c_a = 1.25;
    const double m0 = 0.5;
    const double m1 = 0.6;
    const double cq0 = 1.0;
    const double cq1 = -2.0;
    const double cfm = 0.1;
    const double f0 = 2.0;
    const double f1 = -0.5;
    const double b = 0.3;

    // Exact Schur complement quantities for KKT system:
    //   c_a * M * q - Cq' * l = f
    //   Cq * q + cfm * l + b = 0
    const double inv_ca = 1.0 / c_a;
    const double g_exact = inv_ca * (cq0 * cq0 / m0 + cq1 * cq1 / m1) + cfm;
    const double mif0_exact = inv_ca * f0 / m0;
    const double mif1_exact = inv_ca * f1 / m1;
    const double r_exact = -(cq0 * mif0_exact + cq1 * mif1_exact) - b;
    const double l_test = 1.7;
    const double Nl_exact = g_exact * l_test;
    const double q0_exact = mif0_exact + inv_ca * (cq0 / m0) * l_test;
    const double q1_exact = mif1_exact + inv_ca * (cq1 / m1) * l_test;

    for (bool use_Minv : {false, true}) {
        ChVariablesGeneric v0(1);
        ChVariablesGeneric v1(1);
        v0.GetMass()(0, 0) = m0;
        v0.GetInvMass()(0, 0) = 1.0 / m0;
        v1.GetMass()(0, 0) = m1;
        v1.GetInvMass()(0, 0) = 1.0 / m1;
        v0.Force()(0) = f0;
        v1.Force()(0) = f1;

        ChConstraintTwoGeneric constr(&v0, &v1);
        constr.SetMode(ChConstraint::Mode::LOCK);
        constr.Get_Cq_a()(0) = cq0;
        constr.Get_Cq_b()(0) = cq1;
        constr.SetComplianceTerm(cfm);
        constr.SetRightHandSide(b);
        constr.SetLagrangeMultiplier(l_test);

        ChSystemDescriptor sysd;
        sysd.BeginInsertion();
        sysd.InsertVariables(&v0);
        sysd.InsertVariables(&v1);
        sysd.InsertConstraint(&constr);
        sysd.EndInsertion();

        if (use_Minv) {
            ChMatrixDynamic<double> Minv = ChMatrixDynamic<double>::Zero(2, 2);
            Minv(0, 0) = 1.0 / m0;
            Minv(1, 1) = 1.0 / m1;
            sysd.SetMassInverse(Minv);
        }

        sysd.SetMassFactor(0.0);
        EXPECT_FALSE(sysd.SupportsSchurComplement());

        sysd.SetMassFactor(c_a);
        EXPECT_TRUE(sysd.SupportsSchurComplement());

        sysd.SchurComplementUpdateConstraints(true);
        if (!use_Minv) {
            EXPECT_NEAR(constr.GetSchurComplement(), g_exact, 1e-13);
        }

        ChVectorDynamic<> rhs(1);
        ChVectorDynamic<> Mif;
        sysd.SchurComplementRHS(rhs, &Mif);
        EXPECT_NEAR(Mif(0), mif0_exact, 1e-13);
        EXPECT_NEAR(Mif(1), mif1_exact, 1e-13);
        EXPECT_NEAR(rhs(0), r_exact, 1e-13);

        ChVectorDynamic<> lvec(1);
        lvec(0) = l_test;
        ChVectorDynamic<> prod(1);
        ChVectorDynamic<> idiag;
        sysd.SchurComplementProduct(prod, lvec, &idiag);
        EXPECT_NEAR(prod(0), Nl_exact, 1e-13);
        EXPECT_NEAR(idiag(0), 1.0 / g_exact, 1e-13);

        sysd.SchurComplementIncrementVariables(&Mif);
        EXPECT_NEAR(v0.State()(0), q0_exact, 1e-13);
        EXPECT_NEAR(v1.State()(0), q1_exact, 1e-13);
    }
}

TEST(ChSchurMassFactor, vi_solvers_direct_mass_factor) {
    const double c_a = 1.25;
    const double m0 = 0.5;
    const double m1 = 0.6;
    const double cq0 = 1.0;
    const double cq1 = -2.0;
    const double cfm = 0.1;
    const double f0 = 2.0;
    const double f1 = -0.5;
    const double b = 0.3;

    const double inv_ca = 1.0 / c_a;
    const double mif0 = inv_ca * f0 / m0;
    const double mif1 = inv_ca * f1 / m1;
    const double g = inv_ca * (cq0 * cq0 / m0 + cq1 * cq1 / m1) + cfm;
    const double l_exact = (-(cq0 * mif0 + cq1 * mif1) - b) / g;
    const double q0_exact = mif0 + inv_ca * (cq0 / m0) * l_exact;
    const double q1_exact = mif1 + inv_ca * (cq1 / m1) * l_exact;

    std::vector<std::shared_ptr<ChIterativeSolverVI>> solvers = {
        chrono_types::make_shared<ChSolverPSOR>(),
        chrono_types::make_shared<ChSolverPJacobi>(),
        chrono_types::make_shared<ChSolverAPGD>(),
        chrono_types::make_shared<ChSolverBB>(),
    };

    for (auto& solver : solvers) {
        solver->SetMaxIterations(500);
        solver->SetTolerance(1e-12);
        solver->EnableWarmStart(false);
        if (solver->GetType() == ChSolver::Type::PJACOBI)
            solver->SetOmega(1.0);

        // Unconstrained system with c_a != 1
        {
            ChVariablesGeneric v0(1);
            v0.GetMass()(0, 0) = m0;
            v0.GetInvMass()(0, 0) = 1.0 / m0;
            v0.Force()(0) = f0;

            ChSystemDescriptor sysd;
            sysd.BeginInsertion();
            sysd.InsertVariables(&v0);
            sysd.EndInsertion();
            sysd.SetMassFactor(c_a);

            solver->Solve(sysd);
            EXPECT_NEAR(v0.State()(0), mif0, 1e-12) << solver->GetTypeAsString();
        }

        // Constrained system with nonzero RHS, compliance, and c_a != 1
        {
            ChVariablesGeneric v0(1);
            ChVariablesGeneric v1(1);
            v0.GetMass()(0, 0) = m0;
            v0.GetInvMass()(0, 0) = 1.0 / m0;
            v1.GetMass()(0, 0) = m1;
            v1.GetInvMass()(0, 0) = 1.0 / m1;
            v0.Force()(0) = f0;
            v1.Force()(0) = f1;

            ChConstraintTwoGeneric constr(&v0, &v1);
            constr.SetMode(ChConstraint::Mode::LOCK);
            constr.Get_Cq_a()(0) = cq0;
            constr.Get_Cq_b()(0) = cq1;
            constr.SetComplianceTerm(cfm);
            constr.SetRightHandSide(b);

            ChSystemDescriptor sysd;
            sysd.BeginInsertion();
            sysd.InsertVariables(&v0);
            sysd.InsertVariables(&v1);
            sysd.InsertConstraint(&constr);
            sysd.EndInsertion();
            sysd.SetMassFactor(c_a);

            solver->Solve(sysd);
            EXPECT_NEAR(constr.GetLagrangeMultiplier(), l_exact, 1e-10) << solver->GetTypeAsString();
            EXPECT_NEAR(v0.State()(0), q0_exact, 1e-10) << solver->GetTypeAsString();
            EXPECT_NEAR(v1.State()(0), q1_exact, 1e-10) << solver->GetTypeAsString();
        }
    }
}

TEST(ChSchurMassFactor, hht_with_vi_solvers) {
    const double JA = 0.5;
    const double JB = 0.6;
    const double ratio = -2.0;
    const double Ta = 2.0;
    const double wA0 = 10.0;
    const double step = 1e-3;
    const int num_steps = 100;

    for (auto solver_type : {ChSolver::Type::PSOR, ChSolver::Type::PJACOBI, ChSolver::Type::APGD, ChSolver::Type::BARZILAIBORWEIN}) {
        // Unconstrained shaft with HHT (alpha = -0.2 => c_a = 1.25) and default step_control/max_iters
        {
            ChSystemNSC sys;
            sys.SetSolverType(solver_type);
            auto vi = std::dynamic_pointer_cast<ChIterativeSolverVI>(sys.GetSolver());
            ASSERT_NE(vi, nullptr);
            vi->SetMaxIterations(400);
            vi->SetTolerance(1e-12);
            if (solver_type == ChSolver::Type::PJACOBI)
                vi->SetOmega(1.0);

            sys.SetTimestepperType(ChTimestepper::Type::HHT);
            auto hht = std::static_pointer_cast<ChTimestepperHHT>(sys.GetTimestepper());
            hht->SetAlpha(-0.2);

            auto shaftA = chrono_types::make_shared<ChShaft>();
            shaftA->SetInertia(JA);
            shaftA->SetPosDt(wA0);
            shaftA->SetPosDt2(Ta / JA);
            shaftA->SetAppliedLoad(Ta);
            sys.Add(shaftA);

            for (int i = 0; i < num_steps; ++i)
                sys.DoStepDynamics(step);

            const double t = num_steps * step;
            EXPECT_NEAR(shaftA->GetPosDt(), wA0 + (Ta / JA) * t, 1e-10) << (int)solver_type;
            EXPECT_EQ(hht->GetNumIterations(), static_cast<unsigned int>(num_steps)) << (int)solver_type;
        }

        // Geared shafts with HHT (alpha = -0.2 => c_a = 1.25) and consistent initial acceleration
        {
            ChSystemNSC sys;
            sys.SetSolverType(solver_type);
            auto vi = std::dynamic_pointer_cast<ChIterativeSolverVI>(sys.GetSolver());
            ASSERT_NE(vi, nullptr);
            vi->SetMaxIterations(400);
            vi->SetTolerance(1e-12);
            if (solver_type == ChSolver::Type::PJACOBI)
                vi->SetOmega(1.0);

            sys.SetTimestepperType(ChTimestepper::Type::HHT);
            auto hht = std::static_pointer_cast<ChTimestepperHHT>(sys.GetTimestepper());
            hht->SetAlpha(-0.2);

            const double aA = Ta / (JA + ratio * ratio * JB);

            auto shaftA = chrono_types::make_shared<ChShaft>();
            shaftA->SetInertia(JA);
            shaftA->SetPosDt(wA0);
            shaftA->SetPosDt2(aA);
            shaftA->SetAppliedLoad(Ta);
            sys.Add(shaftA);

            auto shaftB = chrono_types::make_shared<ChShaft>();
            shaftB->SetInertia(JB);
            shaftB->SetPosDt(ratio * wA0);
            shaftB->SetPosDt2(ratio * aA);
            sys.Add(shaftB);

            auto gear = chrono_types::make_shared<ChShaftsGear>();
            gear->Initialize(shaftA, shaftB);
            gear->SetTransmissionRatio(ratio);
            sys.Add(gear);

            for (int i = 0; i < num_steps; ++i)
                sys.DoStepDynamics(step);

            const double t = num_steps * step;
            const double wA_exact = wA0 + aA * t;
            EXPECT_NEAR(shaftA->GetPosDt(), wA_exact, 1e-9) << (int)solver_type;
            EXPECT_NEAR(shaftB->GetPosDt(), ratio * wA_exact, 1e-9) << (int)solver_type;
        }
    }
}
