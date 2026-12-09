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
// Test of the Newton iteration of the implicit integrators (Euler implicit, Newmark, HHT) with full and modified
// Newton on a strongly nonlinear stiff force: a lumped body cooling by radiation,
//    C * dT/dt = -k * (T^4 - Te^4),
// with the temperature T stored at the velocity level (x speed of a body of mass C), as for first-order fields. The
// load is stiff: its Jacobian dQ/dT = -4*k*T^3 is obtained by finite differences.
//
// The step size is given by the parameter p = 4*k*T0^3*dt/C (p = 1, 20, 200). With modified Newton the Jacobian of
// the first iteration changes by a factor of about (T_new/T_pred)^3 over the iteration, so that a fixed matrix
// converges slowly or diverges at large p.
//
// Each integrator must reproduce the solution of its own discrete equations, computed here with a scalar Newton
// iteration:
//    v_new = v + h*(1-gamma)*a + h*gamma*a_new,   C*a_new = (1+alpha)*f(v_new) - alpha*f(v),   f(T) = -k*(T^4 - Te^4)
// (Euler implicit: gamma = 1, alpha = 0; Newmark: alpha = 0; HHT: gamma = (1-2*alpha)/2). The accelerations at the
// beginning of the first step are zero (as gathered from the body).
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

static const double k_rad = 1;    // radiation coefficient, e*sigma*A
static const double C_th = 1;     // heat capacity
static const double T_0 = 1;      // initial temperature
static const double T_env = 0.8;  // environment temperature

static double RadiationFlux(double T) {
    return -k_rad * (T * T * T * T - T_env * T_env * T_env * T_env);
}

// Radiation load on the x speed of a body
class RadiationLoad : public ChLoadCustom {
  public:
    RadiationLoad(std::shared_ptr<ChBody> body) : ChLoadCustom(body) {}
    virtual RadiationLoad* Clone() const override { return new RadiationLoad(*this); }
    virtual void ComputeQ(ChState* state_x, ChStateDelta* state_w) override {
        double T = state_w ? (*state_w)(0) : std::dynamic_pointer_cast<ChBody>(loadable)->GetPosDt().x();
        load_Q.setZero();
        load_Q(0) = RadiationFlux(T);
    }
    virtual bool IsStiff() override { return true; }
};

// Solve one step of the discrete equations for the new temperature (and acceleration)
static double ReferenceStep(double v, double a, double h, double gamma, double alpha, double& a_new) {
    double f_old = RadiationFlux(v);
    double v_new = v;
    for (int i = 0; i < 100; i++) {
        double f = RadiationFlux(v_new);
        double df = -4 * k_rad * v_new * v_new * v_new;
        double r = v_new - v - h * (1 - gamma) * a - h * gamma * ((1 + alpha) * f - alpha * f_old) / C_th;
        v_new -= r / (1 - h * gamma * (1 + alpha) * df / C_th);
        if (std::abs(r) < 1e-15)
            break;
    }
    a_new = ((1 + alpha) * RadiationFlux(v_new) - alpha * f_old) / C_th;
    return v_new;
}

enum class Integrator { EULER, NEWMARK, NEWMARK_FULL, HHT, HHT_FULL, HHT_AUTOMATIC };

class NewtonRadiationTest : public ::testing::TestWithParam<std::tuple<Integrator, double>> {};

TEST_P(NewtonRadiationTest, lumped_cooling) {
    Integrator integrator = std::get<0>(GetParam());
    double p = std::get<1>(GetParam());
    double h = p * C_th / (4 * k_rad * T_0 * T_0 * T_0);
    int num_steps = 10;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    double gamma = 1;
    double alpha = 0;
    std::shared_ptr<ChTimestepperImplicit> stepper;
    switch (integrator) {
        case Integrator::EULER:
            stepper = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
            break;
        case Integrator::NEWMARK:
        case Integrator::NEWMARK_FULL: {
            auto newmark = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
            gamma = newmark->GetGamma();
            stepper = newmark;
            break;
        }
        default: {
            auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
            hht->SetStepControl(false);
            alpha = hht->GetAlpha();
            gamma = (1 - 2 * alpha) / 2;
            stepper = hht;
            break;
        }
    }
    if (integrator == Integrator::NEWMARK_FULL || integrator == Integrator::HHT_FULL)
        stepper->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::EVERY_ITERATION);
    if (integrator == Integrator::HHT_AUTOMATIC)
        stepper->SetJacobianUpdateMethod(ChTimestepperImplicit::JacobianUpdate::AUTOMATIC);
    stepper->SetMaxIters(8);
    stepper->SetRelTolerance(1e-10);
    stepper->SetAbsTolerances(1e-10);
    sys.SetTimestepper(stepper);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(C_th);
    body->SetPosDt(ChVector3d(T_0, 0, 0));
    sys.AddBody(body);

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<RadiationLoad>(body));

    double T_ref = T_0;
    double a_ref = 0;
    for (int n = 0; n < num_steps; n++) {
        sys.DoStepDynamics(h);
        T_ref = ReferenceStep(T_ref, a_ref, h, gamma, alpha, a_ref);
        ASSERT_NEAR(body->GetPosDt().x(), T_ref, 1e-8) << "step " << n;
    }

    // steady state, for the large step sizes
    if (p > 10)
        EXPECT_NEAR(body->GetPosDt().x(), T_env, 1e-3 * T_env);
}

INSTANTIATE_TEST_SUITE_P(
    ChTimestepperImplicit,
    NewtonRadiationTest,
    ::testing::Combine(::testing::Values(Integrator::EULER, Integrator::NEWMARK, Integrator::NEWMARK_FULL, Integrator::HHT, Integrator::HHT_FULL, Integrator::HHT_AUTOMATIC),
                       ::testing::Values(1.0, 20.0, 200.0)));

// Implicit Euler at p = 1 against the exact solution of the radiation ODE:
//    t(T) = C * (G(T0) - G(T)),   G(T) = (ln((T - Te)/(T + Te)) - 2*atan(T/Te)) / (4*k*Te^3)
TEST(NewtonRadiationTest, euler_analytic) {
    double h = 0.25;  // p = 1
    int num_steps = 10;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto stepper = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    stepper->SetAbsTolerances(1e-12);
    sys.SetTimestepper(stepper);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(C_th);
    body->SetPosDt(ChVector3d(T_0, 0, 0));
    sys.AddBody(body);
    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);
    loads->Add(chrono_types::make_shared<RadiationLoad>(body));

    for (int n = 0; n < num_steps; n++)
        sys.DoStepDynamics(h);

    auto G = [](double T) { return (std::log((T - T_env) / (T + T_env)) - 2 * std::atan(T / T_env)) / (4 * k_rad * std::pow(T_env, 3)); };
    double t_end = num_steps * h;
    double lo = T_env * (1 + 1e-12);
    double hi = T_0;
    for (int i = 0; i < 200; i++) {
        double mid = 0.5 * (lo + hi);
        if (C_th * (G(T_0) - G(mid)) > t_end)
            lo = mid;
        else
            hi = mid;
    }
    double T_exact = 0.5 * (lo + hi);

    // first-order accurate (T = 0.80257, exact 0.80085)
    EXPECT_NEAR(body->GetPosDt().x(), T_exact, 0.02 * (T_0 - T_exact));
}
