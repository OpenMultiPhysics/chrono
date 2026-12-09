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
// Tests for the tangent stiffness of ChFEModelDeformation.
//
// The internal forces are Fi = - sum (B(F)' * S * w * |J|), so the tangent stiffness K = -dFi/dx has the material part
// B' * C * B and the geometric (initial stress) part (dN_i/dX' * S * dN_j/dX) * I for the nodes i, j.
// - At a stretched and distorted state, K agrees with central differences of the internal forces, for a hexahedron and
//   a tetrahedron, with St. Venant-Kirchhoff and Neo-Hookean materials.
// - A tetrahedron with a St. Venant-Kirchhoff material under the uniform stretch F = s * I has B(s*I) = s * B(I) and
//   the stress S = p * I, p = E / (1 - 2*nu) * (s^2 - 1) / 2, so that K(s) - s^2 * K(1) = p * V * (gradN_i . gradN_j) * I
//   exactly, with V the volume and gradN_i the constant shape function gradients of the tetrahedron.
//
// =============================================================================

#include <cmath>

#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// One element of a ChFEModelDeformation, with access to its internal forces and tangent stiffness
class DeformationElement {
  public:
    DeformationElement(const std::vector<ChVector3d>& X, std::shared_ptr<ChMaterial3DStress> material) {
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->material = material;
        model->SetAutomaticGravity(false);

        for (const auto& pos : X) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(pos);
            nodes.push_back(node);
        }
        if (X.size() == 8) {
            auto hex = chrono_types::make_shared<ChFieldElementHexahedron8>();
            hex->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
            element = hex;
        } else {
            auto tet = chrono_types::make_shared<ChFieldElementTetrahedron4>();
            tet->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
            element = tet;
        }
        model->AddElement(element);
        for (auto& node : nodes)
            displacement->AddNode(node);
        model->InitialDataSetup();
    }

    int NumCoords() const { return 3 * (int)nodes.size(); }

    void SetState(const std::vector<ChVector3d>& x) {
        for (size_t i = 0; i < nodes.size(); i++)
            displacement->NodeData(nodes[i]).SetPos(x[i]);
    }

    ChVectorDynamic<> InternalForces() {
        ChVectorDynamic<> Fi(NumCoords());
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);
        return Fi;
    }

    ChMatrixDynamic<> Stiffness() {
        ChMatrixDynamic<> K(NumCoords(), NumCoords());
        model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1, 0, 0);
        return K;
    }

    // Maximum deviation of K from central differences of the internal forces at the state x, relative to max|K|
    double TangentError(const std::vector<ChVector3d>& x) {
        SetState(x);
        ChMatrixDynamic<> K = Stiffness();
        ChMatrixDynamic<> K_fd(NumCoords(), NumCoords());
        const double h = 1e-7;
        for (int j = 0; j < NumCoords(); j++) {
            std::vector<ChVector3d> xp = x, xm = x;
            xp[j / 3][j % 3] += h;
            xm[j / 3][j % 3] -= h;
            SetState(xp);
            ChVectorDynamic<> Fp = InternalForces();
            SetState(xm);
            ChVectorDynamic<> Fm = InternalForces();
            K_fd.col(j) = -(Fp - Fm) / (2 * h);
        }
        SetState(x);
        return (K - K_fd).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff();
    }

    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::shared_ptr<ChFieldElement> element;
};

static std::shared_ptr<ChMaterial3DStress> StVenant(double E, double nu) {
    auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
    material->SetYoungModulus(E);
    material->SetPoissonRatio(nu);
    return material;
}

static std::shared_ptr<ChMaterial3DStress> NeoHookean(double E, double nu) {
    auto material = chrono_types::make_shared<ChMaterial3DStressNeoHookean>();
    material->SetYoungModulus(E);
    material->SetPoissonRatio(nu);
    return material;
}

// Distorted hexahedron, in the node order of ChFieldElementHexahedron8
static std::vector<ChVector3d> Hexahedron() {
    return {ChVector3d(0, 0, 0),   ChVector3d(0.3, 0, 0),        ChVector3d(0.35, 0.23, 0.01), ChVector3d(0, 0.2, 0),
            ChVector3d(0, 0, 0.1), ChVector3d(0.28, 0.01, 0.14), ChVector3d(0.3, 0.2, 0.1),    ChVector3d(0, 0.2, 0.1)};
}

// Tetrahedron with positive orientation (x0 - x3) . ((x1 - x3) x (x2 - x3)) > 0
static std::vector<ChVector3d> Tetrahedron() {
    return {ChVector3d(0, 0, 0), ChVector3d(0.05, 0.25, 0.02), ChVector3d(0.3, 0.02, 0.01), ChVector3d(0.04, 0.03, 0.2)};
}

// Stretched, sheared and perturbed state of the reference positions X
static std::vector<ChVector3d> DeformedState(const std::vector<ChVector3d>& X) {
    const ChVector3d dx[8] = {ChVector3d(0.002, -0.003, 0.001), ChVector3d(0.004, 0.001, -0.002), ChVector3d(-0.001, 0.003, 0.002),  ChVector3d(0.003, -0.002, -0.001),
                              ChVector3d(-0.002, 0.001, 0.003), ChVector3d(0.001, 0.004, -0.003), ChVector3d(-0.003, -0.001, 0.002), ChVector3d(0.002, 0.002, -0.002)};
    std::vector<ChVector3d> x(X.size());
    for (size_t i = 0; i < X.size(); i++)
        x[i] = ChVector3d(1.15 * X[i].x() + 0.1 * X[i].y(), 0.95 * X[i].y(), 1.05 * X[i].z()) + dx[i];
    return x;
}

TEST(FEA_deformation_tangent, hexahedron_finite_differences) {
    const double E = 1e7, nu = 0.3;
    for (auto material : {StVenant(E, nu), NeoHookean(E, nu)}) {
        auto X = Hexahedron();
        DeformationElement hex(X, material);
        EXPECT_LT(hex.TangentError(DeformedState(X)), 1e-6);
    }
}

TEST(FEA_deformation_tangent, tetrahedron_finite_differences) {
    const double E = 1e7, nu = 0.3;
    for (auto material : {StVenant(E, nu), NeoHookean(E, nu)}) {
        auto X = Tetrahedron();
        DeformationElement tet(X, material);
        EXPECT_LT(tet.TangentError(DeformedState(X)), 1e-6);
    }
}

TEST(FEA_deformation_tangent, tetrahedron_uniform_stretch) {
    const double E = 2e11, nu = 0.3, s = 1.05;
    auto X = Tetrahedron();
    DeformationElement tet(X, StVenant(E, nu));

    // Shape function gradients and volume: N_i(x) = c0_i + gradN_i . x, with [1 X Y Z] * [c0; gradN] = I
    ChMatrixNM<double, 4, 4> A;
    for (int i = 0; i < 4; i++)
        A.row(i) << 1, X[i].x(), X[i].y(), X[i].z();
    ChMatrixNM<double, 4, 4> coeffs = A.inverse();
    ChMatrixNM<double, 3, 4> gradN = coeffs.bottomRows(3);
    double V = std::abs(A.determinant()) / 6;

    // Uniform stretch F = s*I: S = p*I
    double p = E / (1 - 2 * nu) * (s * s - 1) / 2;
    ChMatrixDynamic<> K_geo(12, 12);
    K_geo.setZero();
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 3; k++)
                K_geo(3 * i + k, 3 * j + k) = p * V * gradN.col(i).dot(gradN.col(j));

    tet.SetState(X);
    ChMatrixDynamic<> K1 = tet.Stiffness();
    std::vector<ChVector3d> x(4);
    for (int i = 0; i < 4; i++)
        x[i] = s * X[i];
    tet.SetState(x);
    ChMatrixDynamic<> Ks = tet.Stiffness();

    ChMatrixDynamic<> diff = Ks - s * s * K1 - K_geo;
    EXPECT_LT(diff.cwiseAbs().maxCoeff(), 1e-9 * Ks.cwiseAbs().maxCoeff());
}
