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
// Unit tests for stiff external dynamics (ChExternalDynamicsODE, ChExternalDynamicsDAE) and for the hydraulic
// actuator built on ChExternalDynamicsODE.
//
// 1. A stiff scalar ODE y' = -lambda * y (analytical Jacobian) integrated with the linearized implicit Euler
//    timestepper must give the implicit Euler step y_(n+1) = y_n / (1 + h * lambda). The states have a unit mass,
//    so the system mass matrix of the item must be the identity, and Newton iterations (implicit Euler) on this
//    linear problem must converge after at most one correction.
//
// 2. A stiff linear DAE M * y'' + Cy^T * lambda = F, with two states, F_i = -k_i * y_i - c_i * y_i' (analytical
//    Jacobians) and, in implicit form, M = diag(m1, m2) and the constraint y1 - y2 = 0. With x = y1 = y2 this is
//    one oscillator with mass m = m1 + m2, stiffness k = k1 + k2 and damping c = c1 + c2, whose implicit Euler step
//    is exactly
//       (m + h * c + h^2 * k) * v_(n+1) = m * v_n - h * k * x_n,   x_(n+1) = x_n + h * v_(n+1)
//    The system mass matrix of the item must be M (identity in explicit form, without constraint), and Newton
//    iterations on this linear problem must converge after at most two corrections.
//
// 3. A ChHydraulicActuator2 with a closed directional valve, connecting a fixed body and a moving body, acts on its
//    oil volumes through the actuator rate only. With chamber lengths L1, L2, areas A1, A2, hose volumes Vh1, Vh2,
//    and the actuator extending at rate sd, the pressure rates are
//       dp1/dt = -(Be1 / V1) * A1 * sd,   dp2/dt = (Be2 / V2) * A2 * sd
//    with V_i = Vh_i + A_i * L_i and 1/Be_i = 1/Bo + (A_i * L_i / V_i) / Bc + (Vh_i / V_i) / Bh.
//    The pressure rates must be evaluated at the actuator rate of the current body states (as set before the
//    update), not at the one of the previous update.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChExternalDynamicsODE.h"
#include "chrono/physics/ChExternalDynamicsDAE.h"
#include "chrono/physics/ChHydraulicActuator.h"
#include "chrono/functions/ChFunctionConst.h"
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

TEST(ChExternalDynamicsODE, stiff_euler_linearized) {
    RunLinearDecay(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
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

TEST(ChExternalDynamicsDAE, stiff_explicit_euler_linearized) {
    RunSpringDamperDAE(true, ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
}

TEST(ChExternalDynamicsDAE, stiff_explicit_euler_newton) {
    RunSpringDamperDAE(true, ChTimestepper::Type::EULER_IMPLICIT);
}

TEST(ChExternalDynamicsDAE, stiff_implicit_euler_newton) {
    RunSpringDamperDAE(false, ChTimestepper::Type::EULER_IMPLICIT);
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, pressure_rates_current_rate) {
    // Circuit and cylinder parameters
    const double Bo = 1500e6;
    const double Bh = 150e6;
    const double Bc = 31500e6;
    const double Vh1 = 3.14e-5;
    const double Vh2 = 7.85e-5;
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double L1 = 0.2;
    const double L2 = 0.25;
    const double p1 = 4e6;
    const double p2 = 3e6;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetPos(ChVector3d(0, 0, 0.5));
    sys.AddBody(body);

    auto actuator = chrono_types::make_shared<ChHydraulicActuator2>();
    actuator->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(0.0));  // closed valve
    actuator->SetBulkModuli(Bo, Bh, Bc);
    actuator->SetHoseVolumes(Vh1, Vh2);
    actuator->Cylinder().SetDimensions(pistonD, rodD);
    actuator->Cylinder().SetInitialChamberLengths(L1, L2);
    actuator->Cylinder().SetInitialChamberPressures(p1, p2);
    actuator->DirectionalValve().SetInitialSpoolPosition(0);
    actuator->Initialize(ground, body, false, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0.5));
    sys.Add(actuator);

    // Expected pressure rates per unit actuator rate (undeformed chamber lengths)
    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double Vc1 = A1 * L1;
    const double Vc2 = A2 * L2;
    const double V1 = Vh1 + Vc1;
    const double V2 = Vh2 + Vc2;
    const double Be1 = 1 / (1 / Bo + (Vc1 / V1) / Bc + (Vh1 / V1) / Bh);
    const double Be2 = 1 / (1 / Bo + (Vc2 / V2) / Bc + (Vh2 / V2) / Bh);

    // Body at rest, then extending the actuator at rate sd (the actuator points from the body to the ground)
    sys.Update();
    EXPECT_NEAR(actuator->GetRHS()(1), 0.0, 1e-6);
    EXPECT_NEAR(actuator->GetRHS()(2), 0.0, 1e-6);

    const double sd = 0.1;
    body->SetPosDt(ChVector3d(0, 0, sd));
    sys.Update();

    const double pd1 = -(Be1 / V1) * A1 * sd;
    const double pd2 = (Be2 / V2) * A2 * sd;
    EXPECT_NEAR(actuator->GetRHS()(0), 0.0, 1e-12);
    EXPECT_NEAR(actuator->GetRHS()(1), pd1, 1e-9 * std::abs(pd1));
    EXPECT_NEAR(actuator->GetRHS()(2), pd2, 1e-9 * std::abs(pd2));

    // The actuator force follows the same actuator rate (pressures unchanged, viscous friction of the cylinder)
    const double c = 1e5;
    const double force = p1 * A1 - p2 * A2 - c * sd;
    EXPECT_NEAR(actuator->GetActuatorForce(), force, 1e-9 * std::abs(force));
}
