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
// Unit tests for external dynamics items (ChExternalDynamicsODE, ChExternalDynamicsDAE).
//
// 1. A stiff scalar ODE y' = -lambda * y (analytical Jacobian) integrated with the implicit Euler timestepper must
//    give the implicit Euler step y_(n+1) = y_n / (1 + h * lambda). The states have a unit mass, so the system mass
//    matrix of the item must be the identity, and the Newton iterations on this linear problem must converge after
//    at most one correction.
//
// 2. A stiff linear DAE M * y'' + Cy^T * lambda = F, with two states, F_i = -k_i * y_i - c_i * y_i' (analytical
//    Jacobians) and, in implicit form, M = diag(m1, m2) and the constraint y1 - y2 = 0. With x = y1 = y2 this is
//    one oscillator with mass m = m1 + m2, stiffness k = k1 + k2 and damping c = c1 + c2, whose implicit Euler step
//    is exactly
//       (m + h * c + h^2 * k) * v_(n+1) = m * v_n - h * k * x_n,   x_(n+1) = x_n + h * v_(n+1)
//    The system mass matrix of the item must be M (identity in explicit form, without constraint), and Newton
//    iterations on this linear problem must converge after at most two corrections.
//
// 3. The same constrained DAE with a full mass matrix M, provided only through CalculateMassTimesVector, and without
//    a constraint Jacobian (finite differences of the constraint violation). The equivalent oscillator has the mass
//    m = [1 1] * M * [1 1]^T. The default mass matrix of the item must be M.
//
// 4. Inactive items contribute nothing to the system vectors, and the generalized forces of an ODE item are added
//    to its variables scaled by the given factor (ChPhysicsItem::VariablesFbLoadForces: fb += factor * forces).
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChExternalDynamicsODE.h"
#include "chrono/physics/ChExternalDynamicsDAE.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

// -----------------------------------------------------------------------------

// Linear stiff ODE y' = -lambda * y, with analytical Jacobian.
class LinearDecay : public ChExternalDynamicsODE {
  public:
    LinearDecay(double lambda, double y0) : m_lambda(lambda), m_y0(y0) {}
    virtual LinearDecay* Clone() const override { return new LinearDecay(*this); }
    virtual unsigned int GetNumStates() const override { return 1; }
    virtual bool IsStiff() const override { return true; }

  private:
    virtual void SetInitialConditions(ChVectorDynamic<>& y0) override { y0(0) = m_y0; }
    virtual void CalculateRHS(double time, const ChVectorDynamic<>& y, ChVectorDynamic<>& rhs) override { rhs(0) = -m_lambda * y(0); }
    virtual bool CalculateJac(double time, const ChVectorDynamic<>& y, const ChVectorDynamic<>& rhs, ChMatrixDynamic<>& J) override {
        J(0, 0) = -m_lambda;
        return true;
    }

    double m_lambda;
    double m_y0;
};

static void RunLinearDecay(ChTimestepper::Type type) {
    const double lambda = 100;
    const double h = 1e-2;  // h * lambda = 1
    const double y0 = 1;
    const int num_steps = 10;

    ChSystemNSC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(type);

    auto ode = chrono_types::make_shared<LinearDecay>(lambda, y0);
    sys.Add(ode);

    double y = y0;
    for (int i = 0; i < num_steps; i++) {
        sys.DoStepDynamics(h);
        y /= 1 + h * lambda;
        EXPECT_NEAR(ode->GetStates()(0), y, 1e-12 * y0);

        if (type == ChTimestepper::Type::EULER_IMPLICIT) {
            auto integrator = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());
            EXPECT_LE(integrator->GetNumStepIterations(), 1u);
        }
    }

    // The states have a unit mass
    ChSparseMatrix M;
    sys.GetMassMatrix(M);
    ASSERT_EQ(M.rows(), 1);
    EXPECT_DOUBLE_EQ(M.coeff(0, 0), 1.0);
}

TEST(ChExternalDynamicsODE, stiff_euler_newton) {
    RunLinearDecay(ChTimestepper::Type::EULER_IMPLICIT);
}

// -----------------------------------------------------------------------------

// Two linear spring-dampers F_i = -k_i * y_i - c_i * y_i', with analytical Jacobians. In implicit form, the masses
// are m1 and m2 and the two states are tied by the constraint y1 - y2 = 0. In explicit form, the masses are 1 and
// there is no constraint.
class SpringDamperDAE : public ChExternalDynamicsDAE {
  public:
    SpringDamperDAE(bool explicit_form) : m_explicit(explicit_form) {}
    virtual SpringDamperDAE* Clone() const override { return new SpringDamperDAE(*this); }
    virtual bool InExplicitForm() const override { return m_explicit; }
    virtual bool IsStiff() const override { return true; }
    virtual unsigned int GetNumStates() const override { return 2; }
    virtual unsigned int GetNumAlgebraicConstraints() const override { return m_explicit ? 0 : 1; }

    double Mass(int i) const { return m_explicit ? 1.0 : m[i]; }

    const double m[2] = {2.0, 3.0};
    const double k[2] = {4e4, 6e4};
    const double c[2] = {100.0, 150.0};
    const double x0 = 0.1;
    const double v0 = -1.0;

  private:
    virtual void SetInitialConditions(ChVectorDynamic<>& y0, ChVectorDynamic<>& yd0) override {
        y0.setConstant(x0);
        yd0.setConstant(v0);
    }
    virtual void CalculateMassMatrix(ChMatrixDynamic<>& M) override {
        M.setZero(2, 2);
        M(0, 0) = Mass(0);
        M(1, 1) = Mass(1);
    }
    virtual void CalculateForce(double time, const ChVectorDynamic<>& y, const ChVectorDynamic<>& yd, ChVectorDynamic<>& F) override {
        for (int i = 0; i < 2; i++)
            F(i) = -k[i] * y(i) - c[i] * yd(i);
    }
    virtual bool CalculateForceJacobians(double time,
                                         const ChVectorDynamic<>& y,
                                         const ChVectorDynamic<>& yd,
                                         const ChVectorDynamic<>& F,
                                         double alpha,
                                         double beta,
                                         ChMatrixDynamic<>& J) override {
        for (int i = 0; i < 2; i++)
            J(i, i) = -alpha * k[i] - beta * c[i];
        return true;
    }
    virtual void CalculateConstraintViolation(double time, const ChVectorDynamic<>& y, ChVectorDynamic<>& cv) override {
        if (!m_explicit)
            cv(0) = y(0) - y(1);
    }
    virtual void CalculateConstraintJacobian(double time, const ChVectorDynamic<>& y, const ChVectorDynamic<>& cv, ChMatrixDynamic<>& J) override {
        if (!m_explicit) {
            J(0, 0) = 1;
            J(0, 1) = -1;
        }
    }

    bool m_explicit;
};

static void RunSpringDamperDAE(bool explicit_form, ChTimestepper::Type type) {
    const double h = 1e-2;
    const int num_steps = 20;

    ChSystemNSC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(type);

    auto dae = chrono_types::make_shared<SpringDamperDAE>(explicit_form);
    sys.Add(dae);

    // In explicit form the two states are independent oscillators; check the first one (same initial conditions)
    const double mass = explicit_form ? dae->Mass(0) : dae->Mass(0) + dae->Mass(1);
    const double stiff = explicit_form ? dae->k[0] : dae->k[0] + dae->k[1];
    const double damp = explicit_form ? dae->c[0] : dae->c[0] + dae->c[1];

    double x = dae->x0;
    double v = dae->v0;
    for (int i = 0; i < num_steps; i++) {
        sys.DoStepDynamics(h);
        v = (mass * v - h * stiff * x) / (mass + h * damp + h * h * stiff);
        x += h * v;
        EXPECT_NEAR(dae->GetStates()(0), x, 1e-10 * dae->x0);
        EXPECT_NEAR(dae->GetStateDerivatives()(0), v, 1e-10 * std::abs(dae->v0));

        if (type == ChTimestepper::Type::EULER_IMPLICIT) {
            auto integrator = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());
            EXPECT_LE(integrator->GetNumStepIterations(), 2u);
        }
    }

    // The system mass matrix of the item is its own mass matrix
    ChSparseMatrix M;
    sys.GetMassMatrix(M);
    ASSERT_EQ(M.rows(), 2);
    EXPECT_DOUBLE_EQ(M.coeff(0, 0), dae->Mass(0));
    EXPECT_DOUBLE_EQ(M.coeff(1, 1), dae->Mass(1));
    EXPECT_DOUBLE_EQ(M.coeff(0, 1), 0.0);
}

TEST(ChExternalDynamicsDAE, stiff_explicit_euler_newton) {
    RunSpringDamperDAE(true, ChTimestepper::Type::EULER_IMPLICIT);
}

TEST(ChExternalDynamicsDAE, stiff_implicit_euler_newton) {
    RunSpringDamperDAE(false, ChTimestepper::Type::EULER_IMPLICIT);
}

// -----------------------------------------------------------------------------

// Two linear spring-dampers F_i = -k_i * y_i - c_i * y_i', with analytical Jacobians, tied by the constraint
// y1 - y2 = 0, with a full mass matrix. The item provides neither CalculateMassMatrix nor CalculateConstraintJacobian.
class CoupledMassDAE : public ChExternalDynamicsDAE {
  public:
    CoupledMassDAE(double y2_0 = 0.1) : m_y2_0(y2_0) {}
    virtual CoupledMassDAE* Clone() const override { return new CoupledMassDAE(*this); }
    virtual bool IsActive() const override { return m_active; }
    virtual bool InExplicitForm() const override { return false; }
    virtual bool IsStiff() const override { return true; }
    virtual unsigned int GetNumStates() const override { return 2; }
    virtual unsigned int GetNumAlgebraicConstraints() const override { return 1; }

    void SetActive(bool active) { m_active = active; }

    const double M[2][2] = {{2.0, 0.5}, {0.5, 3.0}};
    const double k[2] = {4e4, 6e4};
    const double c[2] = {100.0, 150.0};
    const double x0 = 0.1;
    const double v0 = -1.0;

  private:
    virtual void SetInitialConditions(ChVectorDynamic<>& y0, ChVectorDynamic<>& yd0) override {
        y0(0) = x0;
        y0(1) = m_y2_0;
        yd0.setConstant(v0);
    }
    virtual bool CalculateMassTimesVector(const ChVectorDynamic<>& v, ChVectorDynamic<>& Mv) override {
        for (int i = 0; i < 2; i++)
            Mv(i) = M[i][0] * v(0) + M[i][1] * v(1);
        return true;
    }
    virtual void CalculateForce(double time, const ChVectorDynamic<>& y, const ChVectorDynamic<>& yd, ChVectorDynamic<>& F) override {
        for (int i = 0; i < 2; i++)
            F(i) = -k[i] * y(i) - c[i] * yd(i);
    }
    virtual bool CalculateForceJacobians(double time,
                                         const ChVectorDynamic<>& y,
                                         const ChVectorDynamic<>& yd,
                                         const ChVectorDynamic<>& F,
                                         double alpha,
                                         double beta,
                                         ChMatrixDynamic<>& J) override {
        for (int i = 0; i < 2; i++)
            J(i, i) = -alpha * k[i] - beta * c[i];
        return true;
    }
    virtual void CalculateConstraintViolation(double time, const ChVectorDynamic<>& y, ChVectorDynamic<>& cv) override { cv(0) = y(0) - y(1); }

    bool m_active = true;
    double m_y2_0;
};

TEST(ChExternalDynamicsDAE, default_mass_matrix_and_constraint_jacobian) {
    const double h = 1e-2;
    const int num_steps = 20;

    ChSystemNSC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);

    auto dae = chrono_types::make_shared<CoupledMassDAE>();
    sys.Add(dae);

    const double mass = dae->M[0][0] + dae->M[0][1] + dae->M[1][0] + dae->M[1][1];
    const double stiff = dae->k[0] + dae->k[1];
    const double damp = dae->c[0] + dae->c[1];

    // The finite-difference constraint Jacobian (perturbation 1e-8) is exact up to round-off for a linear constraint
    double x = dae->x0;
    double v = dae->v0;
    for (int i = 0; i < num_steps; i++) {
        sys.DoStepDynamics(h);
        v = (mass * v - h * stiff * x) / (mass + h * damp + h * h * stiff);
        x += h * v;
        EXPECT_NEAR(dae->GetStates()(0), x, 1e-6 * dae->x0);
        EXPECT_NEAR(dae->GetStates()(1), x, 1e-6 * dae->x0);
        EXPECT_NEAR(dae->GetStateDerivatives()(0), v, 1e-6 * std::abs(dae->v0));
    }

    // The default mass matrix is assembled from the mass-times-vector products
    ChSparseMatrix Msys;
    sys.GetMassMatrix(Msys);
    ASSERT_EQ(Msys.rows(), 2);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            EXPECT_DOUBLE_EQ(Msys.coeff(i, j), dae->M[i][j]);
}

// -----------------------------------------------------------------------------

// Linear ODE y' = -lambda * y that can be deactivated, with access to the generalized forces loaded in its variables.
class SwitchableDecay : public ChExternalDynamicsODE {
  public:
    SwitchableDecay(double lambda, double y0) : m_lambda(lambda), m_y0(y0) {}
    virtual SwitchableDecay* Clone() const override { return new SwitchableDecay(*this); }
    virtual bool IsActive() const override { return m_active; }
    virtual unsigned int GetNumStates() const override { return 1; }

    void SetActive(bool active) { m_active = active; }
    double GetLoadedForce() { return Variables().Force()(0); }

  private:
    virtual void SetInitialConditions(ChVectorDynamic<>& y0) override { y0(0) = m_y0; }
    virtual void CalculateRHS(double time, const ChVectorDynamic<>& y, ChVectorDynamic<>& rhs) override { rhs(0) = -m_lambda * y(0); }

    bool m_active = true;
    double m_lambda;
    double m_y0;
};

TEST(ChExternalDynamicsODE, load_forces) {
    const double lambda = 100;
    const double y0 = 0.5;

    ChSystemNSC sys;
    auto active = chrono_types::make_shared<SwitchableDecay>(lambda, y0);
    auto inactive = chrono_types::make_shared<SwitchableDecay>(lambda, y0);
    inactive->SetActive(false);
    sys.Add(active);
    sys.Add(inactive);
    sys.Setup();
    sys.Update();
    ASSERT_DOUBLE_EQ(active->GetRHS()(0), -lambda * y0);

    // fb += factor * rhs, accumulated over successive calls
    ChPhysicsItem* item = active.get();
    item->VariablesFbReset();
    item->VariablesFbLoadForces(0.25);
    EXPECT_DOUBLE_EQ(active->GetLoadedForce(), -0.25 * lambda * y0);
    item->VariablesFbLoadForces(0.5);
    EXPECT_DOUBLE_EQ(active->GetLoadedForce(), -0.75 * lambda * y0);

    // an inactive item loads nothing
    item = inactive.get();
    item->VariablesFbReset();
    item->VariablesFbLoadForces(1.0);
    EXPECT_EQ(inactive->GetLoadedForce(), 0.0);
}

TEST(ChExternalDynamicsDAE, inactive) {
    // Inactive item with a violated constraint (y1 - y2 = -0.2)
    ChSystemNSC sys;
    auto dae = chrono_types::make_shared<CoupledMassDAE>(0.3);
    dae->SetActive(false);
    sys.Add(dae);
    sys.Setup();
    sys.Update();
    ASSERT_EQ(sys.GetNumConstraints(), 0u);

    // The system vectors passed to the item are left untouched
    ChPhysicsItem* item = dae.get();
    const double sentinel = 7;

    ChVectorDynamic<> L(1);
    L.setConstant(sentinel);
    item->IntStateGatherReactions(0, L);
    EXPECT_EQ(L(0), sentinel);

    ChVectorDynamic<> Qc(1);
    Qc.setZero();
    item->IntLoadConstraint_C(0, Qc, 1.0, 1.0, false, 0.0);
    EXPECT_EQ(Qc(0), 0.0);

    ChStateDelta a(2, nullptr);
    a.setConstant(sentinel);
    item->IntStateGatherAcceleration(0, a);
    EXPECT_EQ(a(0), sentinel);
    EXPECT_EQ(a(1), sentinel);

    // ... and the item keeps its own (zero initial) accelerations and multipliers when vectors are scattered to it
    a.setConstant(5);
    item->IntStateScatterAcceleration(0, a);
    L.setConstant(5);
    item->IntStateScatterReactions(0, L);
    a.setConstant(sentinel);
    L.setConstant(sentinel);
    dae->SetActive(true);
    item->IntStateGatherAcceleration(0, a);
    item->IntStateGatherReactions(0, L);
    EXPECT_EQ(a(0), 0.0);
    EXPECT_EQ(L(0), 0.0);
}
