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
// Tests for the option to omit the geometric (initial stress) stiffness in the tangent of ChFEModelDeformation and
// ChFEModelThermoDeformation (SetGeometricStiffness).
//
// - One hexahedron of ChFEModelDeformation with a St. Venant-Kirchhoff material under the uniform stretch F = s * I:
//   B(s*I) = s * B(I), so that without the geometric part K(s) = s^2 * K(1) exactly, with and without mean dilatation.
//   With the geometric part (and without mean dilatation), K(s) - s^2 * K(1) = p * (int gradN_i . gradN_j dV) * I, with
//   the stress S = p * I, p = E / (1 - 2*nu) * (s^2 - 1) / 2.
// - One hexahedron of ChFEModelThermoDeformation at its reference configuration, heated to the thermal stretch alpha_t:
//   F_m = I / alpha_t, so that without the geometric part K(T) = K(T0) / alpha_t exactly, and the geometric part is
//   alpha_t * s_m * (int gradN_i . gradN_j dV) * I with S_m = s_m * I, s_m = E / (1 - 2*nu) * (1 / alpha_t^2 - 1) / 2.
// - A bimetal strip (two layers of equal thickness and modulus, nu = 0, clamped at one end, uniform temperature change)
//   solved with ChSystem::DoStaticLinear and the geometric stiffness disabled: the tip deflection is linear in the
//   temperature change and agrees with Timoshenko's bimetal curvature, kappa = 3/2 * (alpha_1 - alpha_2) * dT / h for
//   equal layers (S. Timoshenko, "Analysis of bi-metal thermostats", J. Opt. Soc. Am. 11(3):233-255, 1925), and
//   delta = kappa * L^2 / 2. With the geometric stiffness of the thermal stress at the reference configuration, the
//   single linear solve is no longer the small-displacement solution.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Distorted hexahedron, in the node order of ChFieldElementHexahedron8
static std::vector<ChVector3d> DistortedHexahedron() {
    return {ChVector3d(0, 0, 0),   ChVector3d(0.3, 0, 0),        ChVector3d(0.35, 0.23, 0.01), ChVector3d(0, 0.2, 0),
            ChVector3d(0, 0, 0.1), ChVector3d(0.28, 0.01, 0.14), ChVector3d(0.3, 0.2, 0.1),    ChVector3d(0, 0.2, 0.1)};
}

// Integral over the reference volume of the products of the shape function gradients, gradN_i . gradN_j
static ChMatrixDynamic<> GradientProducts(std::shared_ptr<ChFieldElement> element) {
    const int n = element->GetNumNodes();
    ChMatrixDynamic<> G(n, n);
    G.setZero();
    for (int q = 0; q < element->GetNumMaterialPoints(); q++) {
        double weight;
        ChVector3d eta;
        element->GetMaterialPointWeight(element->GetQuadratureOrder(), q, weight, eta);
        ChMatrix33d J;
        const double det_J = element->ComputeJ(eta, J);
        ChMatrixDynamic<> dNdX;
        element->ComputedNdX(eta, dNdX);
        G += (weight * det_J) * (dNdX.transpose() * dNdX);
    }
    return G;
}

// Expand the n x n matrix G to the 3n x 3n matrix G (x) I
static ChMatrixDynamic<> NodalIdentityBlocks(const ChMatrixDynamic<>& G) {
    const int n = (int)G.rows();
    ChMatrixDynamic<> K(3 * n, 3 * n);
    K.setZero();
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < 3; k++)
                K(3 * i + k, 3 * j + k) = G(i, j);
    return K;
}

TEST(FEA_geometric_stiffness, deformation_uniform_stretch) {
    const double E = 2e11, nu = 0.3, s = 1.02;
    const double p = E / (1 - 2 * nu) * (s * s - 1) / 2;
    const std::vector<ChVector3d> X = DistortedHexahedron();

    for (bool mean_dilatation : {false, true}) {
        auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        auto model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
        material->SetYoungModulus(E);
        material->SetPoissonRatio(nu);
        model->material = material;
        model->SetAutomaticGravity(false);
        model->SetMeanDilatation(mean_dilatation);

        std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
        for (const auto& pos : X)
            nodes.push_back(chrono_types::make_shared<ChNodeFEAfieldXYZ>(pos));
        auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes)
            displacement->AddNode(node);
        model->InitialDataSetup();
        EXPECT_TRUE(model->UsingGeometricStiffness());

        auto stiffness = [&](double stretch, bool geometric) {
            for (size_t i = 0; i < nodes.size(); i++)
                displacement->NodeData(nodes[i]).SetPos(stretch * X[i] + ChVector3d(0.1, -0.2, 0.3));
            model->SetGeometricStiffness(geometric);
            ChMatrixDynamic<> K(24, 24);
            model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1, 0, 0);
            return K;
        };

        ChMatrixDynamic<> K_ref = stiffness(1.0, true);
        ChMatrixDynamic<> K_ref_material = stiffness(1.0, false);
        ChMatrixDynamic<> K_material = stiffness(s, false);
        ChMatrixDynamic<> K_full = stiffness(s, true);
        const double scale = K_ref.cwiseAbs().maxCoeff();

        // Stress-free state: no geometric part
        EXPECT_LT((K_ref - K_ref_material).cwiseAbs().maxCoeff(), 1e-12 * scale) << "mean dilatation " << mean_dilatation;

        // Without the geometric part: symmetric material stiffness that scales with B(F) only
        EXPECT_LT((K_material - K_material.transpose()).cwiseAbs().maxCoeff(), 1e-12 * scale);
        EXPECT_LT((K_material - s * s * K_ref).cwiseAbs().maxCoeff(), 1e-12 * scale) << "mean dilatation " << mean_dilatation;

        // With the geometric part (default)
        ChMatrixDynamic<> K_geo = K_full - K_material;
        EXPECT_GT(K_geo.cwiseAbs().maxCoeff(), 1e-3 * scale);
        if (!mean_dilatation) {
            ChMatrixDynamic<> K_geo_exact = p * NodalIdentityBlocks(GradientProducts(element));
            EXPECT_LT((K_geo - K_geo_exact).cwiseAbs().maxCoeff(), 1e-10 * K_geo_exact.cwiseAbs().maxCoeff());
        }
    }
}

TEST(FEA_geometric_stiffness, thermo_deformation_heated) {
    const double E = 2e11, nu = 0.3, alpha = 1e-3, T0 = 20, T = 120;  // alpha_t = 1.1
    const double alpha_t = 1 + alpha * (T - T0);
    const double s_m = E / (1 - 2 * nu) * (1 / (alpha_t * alpha_t) - 1) / 2;
    const std::vector<ChVector3d> X = DistortedHexahedron();

    auto temperature = chrono_types::make_shared<ChFieldTemperature>();
    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
    auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
    material->SetYoungModulus(E);
    material->SetPoissonRatio(nu);
    model->material_thermalstress->material_stress = material;
    model->material_thermalstress->SetThermalExpansionCoefficient(alpha);
    model->material_thermalstress->SetRestTemperature(T0);
    model->SetAutomaticGravity(false);
    EXPECT_TRUE(model->UsingGeometricStiffness());

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    for (const auto& pos : X)
        nodes.push_back(chrono_types::make_shared<ChNodeFEAfieldXYZ>(pos));
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    model->AddElement(element);
    for (auto& node : nodes) {
        temperature->AddNode(node);
        displacement->AddNode(node);
    }
    model->InitialDataSetup();

    // Stiffness block of the displacement coordinates (after the 8 temperature coordinates), at the reference positions
    auto stiffness = [&](double temp, bool geometric) {
        for (auto& node : nodes)
            temperature->NodeData(node).T() = temp;
        model->SetGeometricStiffness(geometric);
        ChMatrixDynamic<> H(32, 32);
        model->ElementComputeKRMmatrices(element, model->ElementData(element), H, 1, 0, 0);
        return ChMatrixDynamic<>(H.block(8, 8, 24, 24));
    };

    ChMatrixDynamic<> K_ref = stiffness(T0, true);
    ChMatrixDynamic<> K_material = stiffness(T, false);
    ChMatrixDynamic<> K_full = stiffness(T, true);
    const double scale = K_ref.cwiseAbs().maxCoeff();

    // Without the geometric part: symmetric, and K(T) = K(T0) / alpha_t since B(F_m) = B(I) / alpha_t
    EXPECT_LT((K_material - K_material.transpose()).cwiseAbs().maxCoeff(), 1e-12 * scale);
    EXPECT_LT((alpha_t * K_material - K_ref).cwiseAbs().maxCoeff(), 1e-12 * scale);

    // The geometric part of the thermal stress S_m = s_m * I
    ChMatrixDynamic<> K_geo_exact = (alpha_t * s_m) * NodalIdentityBlocks(GradientProducts(element));
    EXPECT_LT(((K_full - K_material) - K_geo_exact).cwiseAbs().maxCoeff(), 1e-10 * K_geo_exact.cwiseAbs().maxCoeff());
}

// Tip deflection of a clamped bimetal strip at a uniform temperature change dT, from one linear static solve
static double BimetalTipDeflection(double dT, bool geometric_stiffness) {
    const double L = 0.02, W = 0.002, H = 0.002;  // length, width, total thickness (two layers of H/2)
    const int nx = 80, ny = 1, nz = 8;
    const double E = 2e11, nu = 0;
    const double alpha_bottom = 18e-6, alpha_top = 6e-6, T0 = 20;

    ChSystemNSC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto temperature = chrono_types::make_shared<ChFieldTemperature>();
    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(temperature);
    sys.Add(displacement);

    // One model per layer; the two models share the fields, hence the nodes of the interface
    std::shared_ptr<ChFEModelThermoDeformation> layers[2];
    for (int m = 0; m < 2; m++) {
        layers[m] = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
        auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
        material->SetYoungModulus(E);
        material->SetPoissonRatio(nu);
        layers[m]->material_thermalstress->material_stress = material;
        layers[m]->material_thermalstress->SetThermalExpansionCoefficient(m == 0 ? alpha_bottom : alpha_top);
        layers[m]->material_thermalstress->SetRestTemperature(T0);
        layers[m]->SetAutomaticGravity(false);
        layers[m]->SetGeometricStiffness(geometric_stiffness);
        sys.Add(layers[m]);
    }

    auto index = [&](int i, int j, int k) { return (i * (ny + 1) + j) * (nz + 1) + k; };
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes((nx + 1) * (ny + 1) * (nz + 1));
    for (int i = 0; i <= nx; i++)
        for (int j = 0; j <= ny; j++)
            for (int k = 0; k <= nz; k++)
                nodes[index(i, j, k)] = chrono_types::make_shared<ChNodeFEAfieldXYZ>(ChVector3d(i * L / nx, j * W / ny, k * H / nz));

    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++)
            for (int k = 0; k < nz; k++) {
                auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
                element->SetNodes({nodes[index(i, j, k)], nodes[index(i + 1, j, k)], nodes[index(i + 1, j + 1, k)], nodes[index(i, j + 1, k)], nodes[index(i, j, k + 1)],
                                   nodes[index(i + 1, j, k + 1)], nodes[index(i + 1, j + 1, k + 1)], nodes[index(i, j + 1, k + 1)]});
                layers[k < nz / 2 ? 0 : 1]->AddElement(element);
            }

    // Imposed uniform temperature; clamped end x = 0
    for (int i = 0; i <= nx; i++)
        for (int j = 0; j <= ny; j++)
            for (int k = 0; k <= nz; k++) {
                auto& node = nodes[index(i, j, k)];
                temperature->AddNode(node);
                displacement->AddNode(node);
                temperature->NodeData(node).SetFixed(true);
                temperature->NodeData(node).T() = T0 + dT;
                if (i == 0)
                    displacement->NodeData(node).SetFixed(true);
            }

    EXPECT_TRUE(sys.DoStaticLinear());

    // Mean vertical displacement of the tip nodes on the interface
    double w = 0;
    for (int j = 0; j <= ny; j++) {
        auto& node = nodes[index(nx, j, nz / 2)];
        w += (displacement->NodeData(node).GetPos() - *node).z() / (ny + 1);
    }
    return w;
}

TEST(FEA_geometric_stiffness, bimetal_strip_linear_static) {
    const double L = 0.02, H = 0.002, d_alpha = 18e-6 - 6e-6;
    const double delta_1K = 1.5 * d_alpha * 1.0 / H * L * L / 2;  // Timoshenko, equal layers: 1.8e-6 m

    const double w_1 = BimetalTipDeflection(1, false);
    const double w_100 = BimetalTipDeflection(100, false);

    // Mesh error of the fully integrated hexahedra (about -0.6% for this mesh)
    EXPECT_NEAR(w_1, delta_1K, 0.02 * delta_1K);
    // Linear in dT, up to the O(alpha * dT) difference of the finite-strain thermal split
    EXPECT_NEAR(w_100 / w_1, 100, 0.5);

    // With the geometric stiffness of the thermal stress at the reference configuration (default), the single linear
    // solve is far from the small-displacement solution at dT = 100 K
    const double w_100_geo = BimetalTipDeflection(100, true);
    EXPECT_GT(std::abs(w_100_geo / w_100 - 1), 0.5);
}
