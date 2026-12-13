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
// Unit tests for ChLoaderHeatMovingSource (Goldak double-ellipsoid and 3D
// Gaussian volumetric heat sources, piecewise-linear path interpolation with
// arc-loss, deformed-coordinate evaluation) and temperature-dependent thermal
// expansion on ChMaterial3DThermalStress.
//
// =============================================================================

#include <cmath>
#include <stdexcept>
#include <vector>

#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "chrono/fea/multiphysics/ChBuilderVolume.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChLoaderHeatMovingSource.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalStress.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

double IntegrateHexBoxHeatPower(ChBuilderVolumeBox& builder, std::shared_ptr<ChFieldTemperature> temp_field, ChLoaderHeatMovingSource& proto_loader) {
    double total_power = 0.0;
    for (auto& el : builder.elements.list()) {
        proto_loader.SetElement(el);
        auto loadable = std::dynamic_pointer_cast<ChFieldElementLoadableVolume>(proto_loader.GetLoadable());
        if (loadable)
            loadable->SetElement(el);
        proto_loader.ComputeQ(nullptr, nullptr);
        total_power += proto_loader.Q.sum();
    }
    (void)temp_field;
    return total_power;
}

}  // namespace

TEST(FEA_moving_heat_source, goldak_halfspace_integral_conservation) {
    const double Lx = 0.08, Ly = 0.08, Lz = 0.025;
    const int nx = 20, ny = 20, nz = 10;
    const double a_f = 0.004, a_r = 0.008, b = 0.004, c = 0.004;
    const double f_f = 0.6, f_r = 1.4;
    const double eta = 0.85, P = 2000.0;

    auto temp_field = chrono_types::make_shared<ChFieldTemperature>();
    auto model = chrono_types::make_shared<ChFEModelThermal>(temp_field);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.5 * Lx, -0.5 * Ly, -Lz)), nx, ny, nz, Lx, Ly, Lz);
    builder.AddToModel(model);
    model->InitialDataSetup();

    auto dummy_el = builder.elements.at(0, 0, 0);
    auto loadable = chrono_types::make_shared<ChFieldElementLoadableVolume>(dummy_el, temp_field);
    ChLoaderHeatMovingSource loader(loadable, dummy_el, temp_field);
    loader.SetGoldak(a_f, a_r, b, c, f_f, f_r, eta, true);
    loader.SetPose(ChVector3d(0.0, 0.0, 0.0), ChVector3d(1.0, 0.0, 0.0), ChVector3d(0.0, 0.0, 1.0));
    loader.SetPower(P);
    loader.SetIntegrationPoints(4);

    const double q_total = IntegrateHexBoxHeatPower(builder, temp_field, loader);
    const double q_expected = eta * P;
    EXPECT_NEAR(q_total, q_expected, 1e-3 * q_expected);
}

TEST(FEA_moving_heat_source, goldak_fullspace_and_rotated_frame_conservation) {
    const double L = 0.06;
    const int n = 16;
    const double a_f = 0.004, a_r = 0.007, b = 0.004, c = 0.004;
    const double eta = 0.9, P = 1500.0;

    auto temp_field = chrono_types::make_shared<ChFieldTemperature>();
    auto model = chrono_types::make_shared<ChFEModelThermal>(temp_field);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.5 * L, -0.5 * L, -0.5 * L)), n, n, n, L, L, L);
    builder.AddToModel(model);
    model->InitialDataSetup();

    auto dummy_el = builder.elements.at(0, 0, 0);
    ChLoaderHeatMovingSource loader(dummy_el, temp_field);
    loader.SetGoldakContinuous(a_f, a_r, b, c, eta, false);
    // Non-orthogonal tangent and up inputs test Gram-Schmidt orthonormalization
    loader.SetPose(ChVector3d(0.0, 0.0, 0.0), ChVector3d(1.0, 1.0, 0.0), ChVector3d(0.2, -0.3, 1.0));
    loader.SetPower(P);
    loader.SetTime(0.0);
    loader.SetIntegrationPoints(4);

    ChVector3d src_pos, e_xi, e_eta, e_zeta;
    double power = 0.0;
    loader.EvaluateSourceState(0.0, src_pos, e_xi, e_eta, e_zeta, power);
    EXPECT_NEAR(e_xi.Length(), 1.0, 1e-12);
    EXPECT_NEAR(e_eta.Length(), 1.0, 1e-12);
    EXPECT_NEAR(e_zeta.Length(), 1.0, 1e-12);
    EXPECT_NEAR(Vdot(e_xi, e_eta), 0.0, 1e-12);
    EXPECT_NEAR(Vdot(e_xi, e_zeta), 0.0, 1e-12);
    EXPECT_NEAR(Vdot(e_eta, e_zeta), 0.0, 1e-12);
    EXPECT_NEAR((Vcross(e_xi, e_eta) - e_zeta).Length(), 0.0, 1e-12);

    // Continuous Goldak should match across xi = 0 from front and rear sides
    const double q_front = loader.EvaluateHeatFlux(src_pos + 1e-12 * e_xi, 0.0);
    const double q_rear = loader.EvaluateHeatFlux(src_pos - 1e-12 * e_xi, 0.0);
    EXPECT_NEAR(q_front, q_rear, 1e-9 * q_front);

    const double q_total = IntegrateHexBoxHeatPower(builder, temp_field, loader);
    const double q_expected = eta * P;
    EXPECT_NEAR(q_total, q_expected, 1e-3 * q_expected);
}

TEST(FEA_moving_heat_source, goldak_tetrahedron_mesh_conservation) {
    const double Lx = 0.06, Ly = 0.06, Lz = 0.025;
    const int nx = 8, ny = 8, nz = 5;
    const double eta = 0.75, P = 1800.0;

    auto temp_field = chrono_types::make_shared<ChFieldTemperature>();
    auto model = chrono_types::make_shared<ChFEModelThermal>(temp_field);

    ChBuilderVolumeBoxTetra builder;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.5 * Lx, -0.5 * Ly, -Lz)), nx, ny, nz, Lx, Ly, Lz);
    builder.AddToModel(model);
    model->InitialDataSetup();

    auto first_el = builder.elements.list().front()[0];
    auto loadable = chrono_types::make_shared<ChFieldElementLoadableVolume>(first_el, temp_field);
    ChLoaderHeatMovingSource loader(loadable, first_el, temp_field);
    loader.SetGoldak(0.005, 0.009, 0.005, 0.005, 0.6, 1.4, eta, true);
    loader.SetPose(VNULL, VECT_X, VECT_Z);
    loader.SetPower(P);
    loader.SetIntegrationPoints(4);

    double total_power = 0.0;
    for (auto& cell : builder.elements.list()) {
        for (auto& tet : cell) {
            loader.SetElement(tet);
            loadable->SetElement(tet);
            loader.ComputeQ(nullptr, nullptr);
            total_power += loader.Q.sum();
        }
    }

    EXPECT_NEAR(total_power, eta * P, 1e-2 * eta * P);
}

TEST(FEA_moving_heat_source, gaussian_surface_decay_integral_conservation) {
    const double Lx = 0.06, Ly = 0.06, Lz = 0.025;
    const int nx = 24, ny = 24, nz = 16;
    const double r0 = 0.004, d0 = 0.003, eta = 0.8, P = 1000.0;

    auto temp_field = chrono_types::make_shared<ChFieldTemperature>();
    auto model = chrono_types::make_shared<ChFEModelThermal>(temp_field);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.5 * Lx, -0.5 * Ly, -Lz)), nx, ny, nz, Lx, Ly, Lz);
    builder.AddToModel(model);
    model->InitialDataSetup();

    auto dummy_el = builder.elements.at(0, 0, 0);
    ChLoaderHeatMovingSource loader(dummy_el, temp_field);
    loader.SetGaussian(r0, d0, eta, true);
    loader.SetPose(ChVector3d(0.0, 0.0, 0.0), ChVector3d(1.0, 0.0, 0.0), ChVector3d(0.0, 0.0, 1.0));
    loader.SetPower(P);
    loader.SetIntegrationPoints(4);

    // Points above the workpiece surface (zeta > 0) receive zero flux in half-space mode
    EXPECT_DOUBLE_EQ(loader.EvaluateHeatFlux(ChVector3d(0.0, 0.0, 1e-4), 0.0), 0.0);

    const double q_total = IntegrateHexBoxHeatPower(builder, temp_field, loader);
    const double q_expected = eta * P;
    EXPECT_NEAR(q_total, q_expected, 5e-3 * q_expected);
}

TEST(FEA_moving_heat_source, moving_path_interpolation_and_arc_loss) {
    const double Lx = 0.06, Ly = 0.03, Lz = 0.015;
    const int nx = 12, ny = 6, nz = 4;
    const double rho = 7800.0, c_p = 500.0, k_cond = 45.0;
    const double T_init = 300.0;
    const double eta = 0.8, P0 = 1500.0;

    ChSystemNSC sys;
    auto temp_field = chrono_types::make_shared<ChFieldTemperature>();
    sys.Add(temp_field);

    auto model = chrono_types::make_shared<ChFEModelThermal>(temp_field);
    auto material = chrono_types::make_shared<ChMaterial3DThermalLinear>();
    material->SetDensity(rho);
    material->SetSpecificHeatCapacity(c_p);
    material->SetThermalConductivity(k_cond);
    model->material = material;
    sys.Add(model);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.5 * Lx, -0.5 * Ly, -Lz)), nx, ny, nz, Lx, Ly, Lz);
    builder.AddToModel(model);
    for (auto& node : builder.nodes.list())
        temp_field->NodeData(node).T() = T_init;

    // Trajectory: move along +X from -0.01 to +0.01 during t in [0, 0.2] at constant P0,
    // then arc-loss (step to power = 0) just after t = 0.2 through t = 0.4 while continuing motion.
    std::vector<ChLoaderHeatMovingSource::Waypoint> path = {
        {0.0, ChVector3d(-0.01, 0.0, 0.0), VECT_Z, P0},
        {0.2, ChVector3d(+0.01, 0.0, 0.0), VECT_Z, P0},
        {0.2000001, ChVector3d(+0.01 + 5e-9, 0.0, 0.0), VECT_Z, 0.0},
        {0.4, ChVector3d(+0.02, 0.0, 0.0), VECT_Z, 0.0},
    };

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);

    std::shared_ptr<ChLoaderHeatMovingSource> probe_loader;
    for (auto& el : builder.elements.list()) {
        auto loader = chrono_types::make_shared<ChLoaderHeatMovingSource>(el, temp_field);
        loader->SetGoldak(0.004, 0.006, 0.004, 0.004, 0.6, 1.4, eta, true);
        loader->SetPath(path);
        loader->SetIntegrationPoints(4);
        loads->Add(loader);
        if (!probe_loader)
            probe_loader = loader;
    }

    // Check waypoint interpolation and arc-loss step directly
    {
        ChVector3d pos, e_xi, e_eta, e_zeta;
        double power = -1.0;
        probe_loader->EvaluateSourceState(0.1, pos, e_xi, e_eta, e_zeta, power);
        EXPECT_NEAR(pos.x(), 0.0, 1e-12);
        EXPECT_NEAR(pos.y(), 0.0, 1e-12);
        EXPECT_NEAR(pos.z(), 0.0, 1e-12);
        EXPECT_NEAR(e_xi.x(), 1.0, 1e-12);
        EXPECT_NEAR(power, P0, 1e-12);

        probe_loader->EvaluateSourceState(0.3, pos, e_xi, e_eta, e_zeta, power);
        EXPECT_NEAR(pos.x(), 0.015, 1e-12);
        EXPECT_DOUBLE_EQ(power, 0.0);
        EXPECT_DOUBLE_EQ(probe_loader->EvaluateHeatFlux(pos, 0.3), 0.0);
    }

    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    auto integrator = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    sys.SetTimestepper(integrator);

    auto compute_thermal_energy = [&]() {
        const double elem_vol = (Lx / nx) * (Ly / ny) * (Lz / nz);
        const double w_node = rho * c_p * elem_vol / 8.0;
        double energy = 0.0;
        for (auto& el : builder.elements.list()) {
            for (unsigned int i = 0; i < el->GetNumNodes(); ++i) {
                energy += w_node * (temp_field->NodeData(el->GetNode(i)).T() - T_init);
            }
        }
        return energy;
    };

    const double dt = 0.05;
    for (int step = 0; step < 4; ++step)
        sys.DoStepDynamics(dt);

    const double energy_after_heating = compute_thermal_energy();
    const double expected_energy = eta * P0 * 0.2;
    EXPECT_NEAR(energy_after_heating, expected_energy, 1e-2 * expected_energy);

    // Peak surface temperature should be near the heated end (+X > 0)
    int i_max = 0;
    double T_max = -1.0;
    for (int i = 0; i <= nx; ++i) {
        double T_val = temp_field->NodeData(builder.nodes.at(i, ny / 2, nz)).T();
        if (T_val > T_max) {
            T_max = T_val;
            i_max = i;
        }
    }
    const double x_peak = -0.5 * Lx + (Lx / nx) * i_max;
    EXPECT_GT(x_peak, 0.0);
    EXPECT_GT(T_max, T_init + 1.0);

    // Arc-loss phase: power is zero, so total adiabatic thermal energy is conserved while peak cools
    for (int step = 0; step < 4; ++step)
        sys.DoStepDynamics(dt);

    const double energy_after_arcloss = compute_thermal_energy();
    EXPECT_NEAR(energy_after_arcloss, energy_after_heating, 1e-9 * energy_after_heating);
    const double T_max_after_arcloss = temp_field->NodeData(builder.nodes.at(i_max, ny / 2, nz)).T();
    EXPECT_LT(T_max_after_arcloss, T_max);
}

TEST(FEA_moving_heat_source, temperature_dependent_thermal_expansion) {
    ChMaterial3DThermalStress mat;
    mat.SetRestTemperature(300.0);

    // Backward-compatible constant alpha mode
    mat.SetThermalExpansionCoefficient(12e-6);
    EXPECT_FALSE(mat.HasAlphaTable());
    EXPECT_DOUBLE_EQ(mat.GetThermalExpansionCoefficient(), 12e-6);
    EXPECT_DOUBLE_EQ(mat.GetThermalExpansionCoefficient(650.0), 12e-6);
    EXPECT_DOUBLE_EQ(mat.GetThermalStrain(500.0), 12e-6 * 200.0);
    EXPECT_DOUBLE_EQ(mat.GetThermalStretch(500.0), 1.0 + 12e-6 * 200.0);

    // Piecewise-linear tangent alpha(T) table passed unsorted to verify internal sorting:
    // knots: (300, 10e-6), (500, 14e-6), (900, 18e-6)
    // Use non-knot rest temperature T_ref = 400 K (where alpha(400) = 12e-6).
    mat.SetRestTemperature(400.0);
    mat.SetAlphaTable({900.0, 300.0, 500.0}, {18e-6, 10e-6, 14e-6});
    EXPECT_TRUE(mat.HasAlphaTable());
    EXPECT_DOUBLE_EQ(mat.GetThermalStrain(400.0), 0.0);
    EXPECT_DOUBLE_EQ(mat.GetThermalExpansionCoefficient(), 12e-6);

    // Analytic integral from T_ref = 400 K to T = 700 K:
    //   [400, 500]: 0.5 * (12e-6 + 14e-6) * 100 = 1.3e-3
    //   [500, 700]: 0.5 * (14e-6 + 16e-6) * 200 = 3.0e-3
    //   total = 4.3e-3
    const double eps_700 = mat.GetThermalStrain(700.0);
    EXPECT_NEAR(eps_700, 4.3e-3, 1e-14);
    EXPECT_NEAR(mat.GetThermalExpansionCoefficient(700.0), 16e-6, 1e-14);
    EXPECT_NEAR(mat.GetSecantThermalExpansionCoefficient(700.0), 4.3e-3 / 300.0, 1e-14);
    EXPECT_NEAR(mat.GetSecantThermalExpansionCoefficient(400.0), 12e-6, 1e-14);

    // Analytic integral above T_max (T = 1000 K, clamped at 18e-6):
    //   4.3e-3 + 0.5 * (16e-6 + 18e-6) * 200 + 18e-6 * 100 = 4.3e-3 + 3.4e-3 + 1.8e-3 = 9.5e-3
    EXPECT_NEAR(mat.GetThermalStrain(1000.0), 9.5e-3, 1e-14);
    EXPECT_NEAR(mat.GetThermalExpansionCoefficient(1000.0), 18e-6, 1e-14);

    // Analytic integral below T_min (T = 250 K, clamped at 10e-6):
    //   -(0.5 * (10e-6 + 12e-6) * 100 + 10e-6 * 50) = -(1.1e-3 + 0.5e-3) = -1.6e-3
    EXPECT_NEAR(mat.GetThermalStrain(250.0), -1.6e-3, 1e-14);
    EXPECT_NEAR(mat.GetThermalExpansionCoefficient(250.0), 10e-6, 1e-14);

    // Verify exact derivative d(eps_th)/dT = alpha(T) across all regions via central finite differences
    const double h = 1e-4;
    for (double T : {250.0, 350.0, 400.0, 500.0, 700.0, 900.0, 1000.0}) {
        double alpha_t = 0.0, dalpha_t_dT = 0.0;
        mat.ComputeThermalExpansion(T, alpha_t, dalpha_t_dT);
        EXPECT_NEAR(alpha_t, 1.0 + mat.GetThermalStrain(T), 1e-15);
        const double fd = (mat.GetThermalStrain(T + h) - mat.GetThermalStrain(T - h)) / (2.0 * h);
        EXPECT_NEAR(dalpha_t_dT, fd, 1e-12);
    }

    // Secant table mode verification
    mat.SetRestTemperature(300.0);
    mat.SetSecantAlphaTable({300.0, 600.0, 900.0}, {10e-6, 13e-6, 16e-6}, 300.0);
    EXPECT_NEAR(mat.GetThermalStrain(600.0), 13e-6 * 300.0, 1e-14);
    EXPECT_NEAR(mat.GetThermalStrain(750.0), 14.5e-6 * 450.0, 1e-14);
    {
        const double T = 750.0;
        double alpha_t = 0.0, dalpha_t_dT = 0.0;
        mat.ComputeThermalExpansion(T, alpha_t, dalpha_t_dT);
        const double fd = (mat.GetThermalStrain(T + h) - mat.GetThermalStrain(T - h)) / (2.0 * h);
        EXPECT_NEAR(dalpha_t_dT, fd, 1e-12);
    }

    // Invalid table inputs throw
    EXPECT_THROW(mat.SetAlphaTable({}, {}), std::invalid_argument);
    EXPECT_THROW(mat.SetAlphaTable({300.0, 500.0}, {1e-5}), std::invalid_argument);
    EXPECT_THROW(mat.SetAlphaTable({300.0, 300.0}, {1e-5, 2e-5}), std::invalid_argument);

    // Clearing reverts cleanly to constant CTE
    mat.ClearAlphaTable();
    EXPECT_FALSE(mat.HasAlphaTable());
    EXPECT_DOUBLE_EQ(mat.GetThermalStrain(500.0), 12e-6 * 200.0);
}
