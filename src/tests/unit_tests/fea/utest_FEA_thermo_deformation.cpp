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
// Tests for the thermo-elastic coupling of ChFEModelThermoDeformation.
//
// The deformation gradient is split as F = F_m * F_t, with the stress-free thermal expansion F_t = alpha_t * I,
// alpha_t = 1 + alpha * (T - T0), and the strain energy per unit reference volume is J_t * psi(E_m), with J_t = alpha_t^3
// and E_m the Green-Lagrange strain of F_m. One hexahedron with a St. Venant-Kirchhoff material:
// - free thermal expansion (x = alpha_t * X, uniform T) gives zero internal forces;
// - a bar held at its length and free to expand laterally (x = (X, lambda*Y, lambda*Z), lambda = 1 + (1+nu)*alpha*dT)
//   has the axial stress -E*alpha*dT, so that the nodal forces on the end face sum to E*alpha*dT*A (small strain);
// - at a heated, deformed state with a non-uniform temperature, the stiffness block K = -dFi/dx and the coupling block
//   R = -dFi/dT (T is a velocity-level state) agree with central differences of the internal forces.
//
// =============================================================================

#include <cmath>

#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

class ThermoDeformationHexahedron {
  public:
    ThermoDeformationHexahedron(const ChVector3d X[8], double E, double nu, double alpha, double T0) {
        temperature = chrono_types::make_shared<ChFieldTemperature>();
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
        auto stress = chrono_types::make_shared<ChMaterial3DStressStVenant>();
        stress->SetYoungModulus(E);
        stress->SetPoissonRatio(nu);
        model->material_thermalstress->material_stress = stress;
        model->material_thermalstress->SetThermalExpansionCoefficient(alpha);
        model->material_thermalstress->SetRestTemperature(T0);
        model->SetAutomaticGravity(false);

        for (int i = 0; i < 8; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(X[i]);
            nodes.push_back(node);
        }
        element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes) {
            temperature->AddNode(node);
            displacement->AddNode(node);
        }
        model->InitialDataSetup();
    }

    void SetState(const ChVector3d x[8], const double T[8]) {
        for (int i = 0; i < 8; i++) {
            displacement->NodeData(nodes[i]).SetPos(x[i]);
            temperature->NodeData(nodes[i]).T() = T[i];
        }
    }

    // Internal forces: 8 temperature coordinates, then 8 x 3 position coordinates
    ChVectorDynamic<> InternalForces() {
        ChVectorDynamic<> Fi(32);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);
        return Fi;
    }

    ChMatrixDynamic<> Tangent(double Kfactor, double Rfactor) {
        ChMatrixDynamic<> H(32, 32);
        model->ElementComputeKRMmatrices(element, model->ElementData(element), H, Kfactor, Rfactor, 0);
        return H;
    }

    std::shared_ptr<ChFieldTemperature> temperature;
    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelThermoDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::shared_ptr<ChFieldElementHexahedron8> element;
};

// Corners of the box [0,a] x [0,b] x [0,c], in the node order of ChFieldElementHexahedron8
static void Box(double a, double b, double c, ChVector3d X[8]) {
    X[0] = ChVector3d(0, 0, 0);
    X[1] = ChVector3d(a, 0, 0);
    X[2] = ChVector3d(a, b, 0);
    X[3] = ChVector3d(0, b, 0);
    X[4] = ChVector3d(0, 0, c);
    X[5] = ChVector3d(a, 0, c);
    X[6] = ChVector3d(a, b, c);
    X[7] = ChVector3d(0, b, c);
}

TEST(FEA_thermo_deformation, free_expansion) {
    const double E = 2e11, nu = 0.3, alpha = 1e-3, T0 = 20, T = 120;  // alpha_t = 1.1
    ChVector3d X[8];
    Box(0.3, 0.2, 0.1, X);
    X[2] += ChVector3d(0.05, 0.03, 0.01);  // distorted hexahedron
    X[5] += ChVector3d(-0.02, 0.01, 0.04);
    ThermoDeformationHexahedron hex(X, E, nu, alpha, T0);

    double alpha_t = 1 + alpha * (T - T0);
    ChVector3d x[8];
    double Tn[8];
    for (int i = 0; i < 8; i++) {
        x[i] = alpha_t * X[i] + ChVector3d(0.1, -0.2, 0.3);
        Tn[i] = T;
    }
    hex.SetState(x, Tn);

    // Force scale of a strain alpha*(T-T0) over the element faces
    double scale = E * alpha * (T - T0) * 0.3 * 0.2;
    EXPECT_LT(hex.InternalForces().cwiseAbs().maxCoeff(), 1e-12 * scale);
}

TEST(FEA_thermo_deformation, constrained_bar) {
    const double E = 2e11, nu = 0.3, alpha = 1e-5, T0 = 20, dT = 0.1;  // alpha*dT = 1e-6
    const double a = 1.0, b = 0.2, c = 0.2;
    ChVector3d X[8];
    Box(a, b, c, X);
    ThermoDeformationHexahedron hex(X, E, nu, alpha, T0);

    // Axial length held, lateral strain (1+nu)*alpha*dT: zero lateral stress to first order in alpha*dT
    double lambda = 1 + (1 + nu) * alpha * dT;
    ChVector3d x[8];
    double Tn[8];
    for (int i = 0; i < 8; i++) {
        x[i] = ChVector3d(X[i].x(), lambda * X[i].y(), lambda * X[i].z());
        Tn[i] = T0 + dT;
    }
    hex.SetState(x, Tn);
    ChVectorDynamic<> Fi = hex.InternalForces();

    // Nodal forces on the end faces x = a and y = b
    double Fx = 0, Fy = 0;
    for (int i = 0; i < 8; i++) {
        if (X[i].x() == a)
            Fx += Fi(8 + 3 * i + 0);
        if (X[i].y() == b)
            Fy += Fi(8 + 3 * i + 1);
    }
    double F_exact = E * alpha * dT * b * c;  // the end face pushes outwards: axial stress -E*alpha*dT
    EXPECT_NEAR(Fx, F_exact, 1e-5 * F_exact);
    EXPECT_NEAR(Fy, 0, 1e-5 * F_exact);
}

TEST(FEA_thermo_deformation, tangent_finite_differences) {
    const double E = 1e7, nu = 0.3, alpha = 2e-3, T0 = 20;
    ChVector3d X[8];
    Box(0.3, 0.2, 0.1, X);
    X[2] += ChVector3d(0.05, 0.03, 0.01);
    X[5] += ChVector3d(-0.02, 0.01, 0.04);
    ThermoDeformationHexahedron hex(X, E, nu, alpha, T0);

    // Heated (alpha_t from 1.1 to 1.22) and deformed state
    const ChVector3d dx[8] = {ChVector3d(0.002, -0.003, 0.001), ChVector3d(0.004, 0.001, -0.002), ChVector3d(-0.001, 0.003, 0.002),  ChVector3d(0.003, -0.002, -0.001),
                              ChVector3d(-0.002, 0.001, 0.003), ChVector3d(0.001, 0.004, -0.003), ChVector3d(-0.003, -0.001, 0.002), ChVector3d(0.002, 0.002, -0.002)};
    double T[8] = {80, 100, 120, 90, 110, 70, 130, 95};
    ChVector3d x[8];
    for (int i = 0; i < 8; i++)
        x[i] = ChVector3d(1.15 * X[i].x(), 1.05 * X[i].y(), 1.05 * X[i].z()) + dx[i];
    hex.SetState(x, T);

    ChMatrixDynamic<> K = hex.Tangent(1, 0);
    ChMatrixDynamic<> R = hex.Tangent(0, 1);

    // Columns of -dFi/dT (temperature coordinates, compared with R) and of -dFi/dx (position coordinates, compared with K)
    ChMatrixDynamic<> H_fd(32, 32);
    const double hT = 1e-5, hx = 1e-7;
    for (int j = 0; j < 8; j++) {
        double Tp[8], Tm[8];
        for (int i = 0; i < 8; i++)
            Tp[i] = Tm[i] = T[i];
        Tp[j] += hT;
        Tm[j] -= hT;
        hex.SetState(x, Tp);
        ChVectorDynamic<> Fp = hex.InternalForces();
        hex.SetState(x, Tm);
        ChVectorDynamic<> Fm = hex.InternalForces();
        H_fd.col(j) = -(Fp - Fm) / (2 * hT);
    }
    for (int j = 0; j < 24; j++) {
        ChVector3d xp[8], xm[8];
        for (int i = 0; i < 8; i++)
            xp[i] = xm[i] = x[i];
        xp[j / 3][j % 3] += hx;
        xm[j / 3][j % 3] -= hx;
        hex.SetState(xp, T);
        ChVectorDynamic<> Fp = hex.InternalForces();
        hex.SetState(xm, T);
        ChVectorDynamic<> Fm = hex.InternalForces();
        H_fd.col(8 + j) = -(Fp - Fm) / (2 * hx);
    }

    // R also holds the conductivity block (-dFi/dT of the thermal coordinates, linear default thermal material)
    ChMatrixDynamic<> H = K + R;
    double scale = K.cwiseAbs().maxCoeff();
    EXPECT_LT((H - H_fd).cwiseAbs().maxCoeff(), 1e-6 * scale);

    // The coupling block is not zero
    EXPECT_GT(R.block(8, 0, 24, 8).cwiseAbs().maxCoeff(), 1e-6 * scale);
}
