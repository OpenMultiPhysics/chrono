// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Unit test for the convection and radiation heat loads with the implicit Euler
// integrator, on a bar of hexahedra with the temperature imposed at x = 0.
//
// - Convection: with a convecting end at x = L, the steady end temperature is
//      T_L = T_inf + (T_0 - T_inf) / (1 + h*L/k)
//   (exact for linear elements), independent of the step size, and the Newton
//   iteration converges in few iterations even for h*A*dt much larger than the
//   heat capacity of the end nodes, as the convection load provides its Jacobian.
// - Radiation: with a radiating end at x = L exchanging heat with an environment
//   at T_env, the steady end temperature solves
//      k*(T_L - T_0)/L = e*sigma*(T_env^4 - T_L^4)
//   here with T_env > T_0, so that the end is heated by the environment.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChBuilderVolume.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableSurface.h"
#include "chrono/fea/multiphysics/ChLoaderHeatConvection.h"
#include "chrono/fea/multiphysics/ChLoaderHeatRadiation.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Bar 0.2 m long, 0.02 x 0.02 m section, k = 50 W/(m K), rho*c = 1e5 J/(m^3 K), convection h = 500 W/(m^2 K).
// With 20 elements, the heat capacity of the end nodes is h*A*1s: dt = 50 s gives h*A*dt/C = 50.
const double L = 0.2;
const double W = 0.02;
const double k_cond = 50;
const double rho = 1000;
const double c_heat = 100;
const double h_conv = 500;
const double T_0 = 400;
const double T_inf = 300;
const int nx = 20;
const double sigma_SB = 5.670374419e-8;

enum class EndCondition { CONVECTION, RADIATION };

class ThermalBar {
  public:
    ThermalBar(EndCondition end, double T_root = T_0, double T_ext = T_inf) {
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
                    data.T() = T_root;
                    data.SetFixed(i == 0);
                }
            }
        }

        auto loads = chrono_types::make_shared<ChLoadContainer>();
        sys.Add(loads);
        for (auto& face : builder.faces_x_hi) {
            auto loadable = chrono_types::make_shared<ChFieldElementLoadableSurface>(face, field);
            if (end == EndCondition::CONVECTION) {
                auto conv = chrono_types::make_shared<ChLoaderHeatConvection>(loadable, field);
                conv->SetSurfaceConvectionCoeff(h_conv);
                conv->SetFluidTemperature(T_ext);
                conv->SetIntegrationPoints(2);
                loads->Add(conv);
            } else {
                auto rad = chrono_types::make_shared<ChLoaderHeatRadiation>(loadable, field);
                rad->SetSurfaceEmissivity(1.0);
                rad->SetEnvironmentTemperature(T_ext);
                rad->SetIntegrationPoints(2);
                loads->Add(rad);
            }
        }

        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
        integrator = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
        sys.SetTimestepper(integrator);
    }

    double T(int i) { return field->NodeData(builder.nodes.at(i, 0, 0)).T(); }

    ChSystemNSC sys;
    std::shared_ptr<ChFieldTemperature> field;
    ChBuilderVolumeBox builder;
    std::shared_ptr<ChTimestepperEulerImplicit> integrator;
};

// Steady end temperature of a bar with a convecting end, for large steps
TEST(ThermalConvectionTest, steady_end_temperature) {
    const double T_L = T_inf + (T_0 - T_inf) / (1 + h_conv * L / k_cond);  // 333.333 K
    const double dt = 50;
    const int num_steps = 30;  // 100 times the decay time of the slowest mode

    ThermalBar bar(EndCondition::CONVECTION);
    for (int step = 0; step < num_steps; step++)
        bar.sys.DoStepDynamics(dt);

    ASSERT_NEAR(bar.T(nx), T_L, 1e-8);
    ASSERT_EQ(bar.integrator->GetNumTerminated(), 0u);
    ASSERT_LE(bar.integrator->GetNumIterations(), 3u * num_steps);
}

// Steady end temperature of a bar heated by radiation from a hotter environment
TEST(ThermalRadiationTest, steady_end_temperature) {
    const double T_root = 300;
    const double T_env = 1000;
    double lo = T_root, hi = T_env;  // k*(T_L - T_root)/L - sigma*(T_env^4 - T_L^4) is increasing in T_L
    for (int it = 0; it < 200; it++) {
        double T = 0.5 * (lo + hi);
        if (k_cond * (T - T_root) / L - sigma_SB * (std::pow(T_env, 4) - std::pow(T, 4)) > 0)
            hi = T;
        else
            lo = T;
    }
    const double T_L = 0.5 * (lo + hi);  // 511.312 K

    ThermalBar bar(EndCondition::RADIATION, T_root, T_env);
    for (int step = 0; step < 30; step++)
        bar.sys.DoStepDynamics(50);

    ASSERT_NEAR(bar.T(nx), T_L, 1e-8);
    ASSERT_EQ(bar.integrator->GetNumTerminated(), 0u);
}
