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
// Acceleration-level state of generic field data (here a temperature field),
// as used by the Newmark and HHT integrators, which carry the acceleration as
// part of the state (for a temperature field, stored at the velocity level,
// the acceleration level is the rate of change of temperature dT/dt).
//
// - Gather / scatter: the field gathers zero before any step, and afterwards
//   the value that the integrator scattered at the end of its last step.
// - Transient: a bar with both ends at T_0 and the initial temperature
//   T_0 + dT*sin(pi*x/L) decays as (Carslaw and Jaeger, Conduction of Heat in
//   Solids, 1959, sec. 3.3)
//      T(x, t) = T_0 + dT*sin(pi*x/L)*exp(-alpha*pi^2*t/L^2),  alpha = k/(rho*c)
//   The nodal values of the initial profile are an eigenvector of the discrete
//   problem of a uniform 1D mesh, so only the slowest mode is excited.
//
// =============================================================================

#include <cmath>
#include <string>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChBuilderVolume.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Bar 0.2 m long, 0.02 x 0.02 m section, k = 50 W/(m K), rho*c = 1e5 J/(m^3 K): alpha*pi^2/L^2 = 0.1234 1/s
const double L = 0.2;
const double W = 0.02;
const double k_cond = 50;
const double rho = 1000;
const double c_heat = 100;
const double T_0 = 300;
const double dT = 100;
const int nx = 20;

class SineBar {
  public:
    SineBar(const std::string& stepper) {
        field = chrono_types::make_shared<ChFieldTemperature>();
        sys.Add(field);
        auto model = chrono_types::make_shared<ChFEModelThermal>(field);
        sys.Add(model);
        auto material = chrono_types::make_shared<ChMaterial3DThermalLinear>();
        material->SetDensity(rho);
        material->SetSpecificHeatCapacity(c_heat);
        material->SetThermalConductivity(k_cond);
        model->material = material;

        builder.BuildVolume(ChFrame<>(), nx, 1, 1, L, W, W);
        builder.AddToModel(model);
        for (int i = 0; i <= nx; i++) {
            for (int j = 0; j <= 1; j++) {
                for (int l = 0; l <= 1; l++) {
                    auto& data = field->NodeData(builder.nodes.at(i, j, l));
                    data.T() = T_0 + dT * std::sin(CH_PI * i / nx);
                    data.SetFixed(i == 0 || i == nx);
                }
            }
        }

        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
        if (stepper == "NEWMARK") {
            auto t = chrono_types::make_shared<ChTimestepperNewmark>(&sys);
            sys.SetTimestepper(t);
            integrator = t;
        } else {
            auto t = chrono_types::make_shared<ChTimestepperHHT>(&sys);
            t->SetStepControl(false);
            sys.SetTimestepper(t);
            integrator = t;
        }
    }

    double T(int i) { return field->NodeData(builder.nodes.at(i, 0, 0)).T(); }

    ChSystemNSC sys;
    std::shared_ptr<ChFieldTemperature> field;
    ChBuilderVolumeBox builder;
    std::shared_ptr<ChTimestepperImplicit> integrator;
};

class FieldAccelerationTest : public ::testing::TestWithParam<std::string> {};

// The field stores the acceleration-level state: zero at the start, then the value scattered by the integrator
TEST_P(FieldAccelerationTest, gather_scatter) {
    SineBar bar(GetParam());
    bar.sys.Setup();
    ChStateDelta a(bar.sys.GetNumCoordsVelLevel(), &bar.sys);
    a.setConstant(1e9);
    bar.sys.StateGatherAcceleration(a);
    ASSERT_EQ(a.lpNorm<Eigen::Infinity>(), 0.0);

    for (int step = 0; step < 3; step++)
        bar.sys.DoStepDynamics(0.01);
    a.setConstant(1e9);
    bar.sys.StateGatherAcceleration(a);
    const auto& a_integrator = std::dynamic_pointer_cast<ChTimestepperIIorder>(bar.integrator)->GetStateAcc();
    ASSERT_EQ(a.size(), a_integrator.size());
    ASSERT_EQ((a - a_integrator).lpNorm<Eigen::Infinity>(), 0.0);

    // The free nodes cool down, so the stored rates are not zero
    ASSERT_GT(a.lpNorm<Eigen::Infinity>(), 0.0);
}

// Decay of the sine profile against the exact solution
TEST_P(FieldAccelerationTest, sine_decay) {
    const double dt = 0.01;
    const double t_end = 4;
    const double alpha = k_cond / (rho * c_heat);

    SineBar bar(GetParam());
    for (int step = 0; step < (int)std::lround(t_end / dt); step++)
        bar.sys.DoStepDynamics(dt);

    // Spatial error of the decay rate of linear elements is about (pi/nx)^2/12 = 2e-3, i.e. about 0.07 K here
    double T_exact = T_0 + dT * std::exp(-alpha * CH_PI * CH_PI * t_end / (L * L));
    ASSERT_NEAR(bar.T(nx / 2), T_exact, 0.2);
    for (int i = 0; i <= nx; i++)
        ASSERT_NEAR(bar.T(i) - T_0, (T_exact - T_0) * std::sin(CH_PI * i / nx), 0.2) << "node " << i;
}

INSTANTIATE_TEST_SUITE_P(FEA, FieldAccelerationTest, ::testing::Values("NEWMARK", "HHT"));
