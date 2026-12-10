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
// Tests for the J2 elastoplastic material ChMaterial3DStressPlasticJ2.
//
// - One Hex8 of a ChFEModelDeformation (unit cube, symmetry supports on three faces, free lateral faces) is stretched
//   under displacement control to three times the yield strain. With the additive split of the Green-Lagrange strain
//   E, the uniaxial 2nd Piola-Kirchhoff stress follows the 1D law exactly:
//       S11 = E * E11                                   for E11 <= eps_y = sigma_y / E
//       S11 = sigma_y + E * H / (E + H) * (E11 - eps_y)  beyond,
//   the lateral strain is E22 = -nu * S11 / E - E_p11 / 2, and unloading to zero stress leaves E_p11 = E11 - S11 / E.
//   The Newton iterations on the lateral nodes converge in at most four iterations per step (consistent tangent of
//   the material and of the element).
// - Kinematic hardening (Bauschinger effect): after loading to S_max, reverse yielding starts at S_max - 2 * sigma_y.
// - Voce hardening: at the equivalent plastic strain alpha, S11 = K(alpha) for E11 = K(alpha) / E + alpha.
// - The tangent modulus agrees with central differences of the stress in a multiaxial plastic state with combined
//   isotropic (linear + Voce) and kinematic hardening.
//
// =============================================================================

#include <cmath>
#include <limits>

#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

const double E_young = 200e9;
const double nu = 0.3;
const double sigma_y = 250e6;
const double eps_y = sigma_y / E_young;

// Unit cube of one Hex8, with x = 0, y = 0, z = 0 symmetry supports and a prescribed stretch along x
class UniaxialHex {
  public:
    UniaxialHex(std::shared_ptr<ChMaterial3DStressPlasticJ2> mat) : material(mat) {
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->material = material;
        model->SetAutomaticGravity(false);

        const double X[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        for (int i = 0; i < 8; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(ChVector3d(X[i][0], X[i][1], X[i][2]));
            nodes.push_back(node);
            x.push_back(ChVector3d(X[i][0], X[i][1], X[i][2]));
        }
        element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes)
            displacement->AddNode(node);
        model->InitialDataSetup();

        // free coordinates: y of the nodes at Y = 1, z of the nodes at Z = 1
        for (int i : {2, 3, 6, 7})
            free_dofs.push_back(3 * i + 1);
        for (int i : {4, 5, 6, 7})
            free_dofs.push_back(3 * i + 2);
    }

    void SetState() {
        for (size_t i = 0; i < nodes.size(); i++)
            displacement->NodeData(nodes[i]).SetPos(x[i]);
    }

    // Prescribe the stretch along x and solve for the lateral nodes; returns the number of Newton iterations
    int Solve(double stretch) {
        for (int i : {1, 2, 5, 6})
            x[i].x() = stretch;
        const int nf = (int)free_dofs.size();
        for (int iter = 0; iter < 20; iter++) {
            SetState();
            ChVectorDynamic<> Fi(24);
            model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);
            ChVectorDynamic<> R(nf);
            for (int a = 0; a < nf; a++)
                R(a) = Fi(free_dofs[a]);
            if (R.lpNorm<Eigen::Infinity>() < 1e-9 * sigma_y)
                return iter;
            ChMatrixDynamic<> K(24, 24);
            model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1, 0, 0);
            ChMatrixDynamic<> Kff(nf, nf);
            for (int a = 0; a < nf; a++)
                for (int b = 0; b < nf; b++)
                    Kff(a, b) = K(free_dofs[a], free_dofs[b]);
            // K = -dFi/dx, so that Fi(x + dx) = Fi - K * dx = 0
            ChVectorDynamic<> dx = Kff.lu().solve(R);
            for (int a = 0; a < nf; a++)
                x[free_dofs[a] / 3][free_dofs[a] % 3] += dx(a);
        }
        return 1000;
    }

    // Solve for the Green-Lagrange strain E11 and commit the plastic state; returns the number of Newton iterations
    int Step(double E11) {
        int iters = Solve(std::sqrt(1 + 2 * E11));
        model->IntStateOnEndStep(0);
        return iters;
    }

    // 2nd Piola-Kirchhoff stress at the first quadrature point (the state is homogeneous)
    ChStressTensor<> Stress() { return model->ElementData(element).matpoints_data_aux[0].S_pk2; }

    ChFieldDataPlasticJ2* PointData(int i) { return dynamic_cast<ChFieldDataPlasticJ2*>(model->ElementData(element).matpoints_data[i].get()); }

    // Lateral Green-Lagrange strain
    double E22() const { return 0.5 * (x[3].y() * x[3].y() - 1); }

    std::shared_ptr<ChMaterial3DStressPlasticJ2> material;
    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::vector<ChVector3d> x;
    std::shared_ptr<ChFieldElementHexahedron8> element;
    std::vector<int> free_dofs;
};

// Stretch tensor F = U = sqrt(I + 2 E) with the Green-Lagrange strain E
static ChMatrix33d StretchFromStrain(const ChMatrix33d& E) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(ChMatrix33d::Identity() + 2 * E);
    return eig.eigenvectors() * eig.eigenvalues().cwiseSqrt().asDiagonal() * eig.eigenvectors().transpose();
}

TEST(FEA_plastic_j2, uniaxial_isotropic_hardening) {
    const double H = 2e9;
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetIsotropicHardeningModulus(H);
    UniaxialHex hex(material);

    double S_max = 0, E11_max = 0;
    for (int k = 1; k <= 12; k++) {
        double E11 = 0.25 * k * eps_y;
        int iters = hex.Step(E11);
        EXPECT_LE(iters, 4);

        double S_expected = (E11 <= eps_y) ? E_young * E11 : sigma_y + E_young * H / (E_young + H) * (E11 - eps_y);
        ChStressTensor<> S = hex.Stress();
        EXPECT_NEAR(S.XX(), S_expected, 1e-8 * sigma_y);
        EXPECT_NEAR(S.YY(), 0, 1e-8 * sigma_y);
        EXPECT_NEAR(S.ZZ(), 0, 1e-8 * sigma_y);

        double Ep11 = E11 - S_expected / E_young;
        EXPECT_NEAR(hex.E22(), -nu * S_expected / E_young - 0.5 * Ep11, 1e-10);
        for (int i = 0; i < 8; i++) {
            EXPECT_NEAR(hex.PointData(i)->GetPlasticStrain()(0, 0), Ep11, 1e-11);
            EXPECT_NEAR(hex.PointData(i)->GetAccumulatedPlasticStrain(), Ep11, 1e-11);
        }
        S_max = S_expected;
        E11_max = E11;
    }
    EXPECT_NEAR(S_max, sigma_y + E_young * H / (E_young + H) * 2 * eps_y, 1e-6);

    // Elastic unloading to zero stress leaves the plastic strain E11 - S11 / E
    double Ep11 = E11_max - S_max / E_young;
    EXPECT_LE(hex.Step(Ep11), 4);
    EXPECT_NEAR(hex.Stress().XX(), 0, 1e-8 * sigma_y);
    EXPECT_NEAR(hex.PointData(0)->GetPlasticStrain()(0, 0), Ep11, 1e-11);
    EXPECT_NEAR(hex.PointData(0)->GetPlasticStrain()(1, 1), -0.5 * Ep11, 1e-11);
}

TEST(FEA_plastic_j2, kinematic_hardening_bauschinger) {
    const double H = 2e9;
    const double Et = E_young * H / (E_young + H);
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetKinematicHardeningModulus(H);
    UniaxialHex hex(material);

    for (int k = 1; k <= 12; k++)
        hex.Step(0.25 * k * eps_y);
    double E11_max = 3 * eps_y;
    double S_max = sigma_y + Et * (E11_max - eps_y);
    EXPECT_NEAR(hex.Stress().XX(), S_max, 1e-8 * sigma_y);

    // Reverse loading: elastic until S_max - 2 sigma_y, then plastic with the tangent Et
    double dE_rev = 2 * sigma_y / E_young;
    EXPECT_LE(hex.Step(E11_max - 0.9 * dE_rev), 4);
    EXPECT_NEAR(hex.Stress().XX(), S_max - 0.9 * 2 * sigma_y, 1e-8 * sigma_y);
    EXPECT_LE(hex.Step(E11_max - dE_rev - eps_y), 4);
    EXPECT_NEAR(hex.Stress().XX(), S_max - 2 * sigma_y - Et * eps_y, 1e-8 * sigma_y);

    // Back stress of linear kinematic hardening: beta = 2/3 H E_p
    auto data = hex.PointData(0);
    EXPECT_NEAR(data->GetBackStress()(0, 0), 2.0 / 3.0 * H * data->GetPlasticStrain()(0, 0), 1e-6);
}

TEST(FEA_plastic_j2, voce_hardening) {
    const double sigma_inf = 400e6, delta = 200;
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetIsotropicHardeningModulus(1e9);
    material->SetSaturationHardening(sigma_inf, delta);
    UniaxialHex hex(material);

    double E11_prev = 0;
    for (double alpha : {0.001, 0.005, 0.02}) {
        double K = material->ComputeYieldStress(alpha);
        double E11 = K / E_young + alpha;
        for (int k = 1; k <= 4; k++)
            EXPECT_LE(hex.Step(E11_prev + 0.25 * k * (E11 - E11_prev)), 4);
        E11_prev = E11;
        EXPECT_NEAR(hex.Stress().XX(), K, 1e-8 * sigma_y);
        EXPECT_NEAR(hex.PointData(0)->GetAccumulatedPlasticStrain(), alpha, 1e-11);
    }
    EXPECT_NEAR(material->ComputeYieldStress(0.02), sigma_inf + 1e9 * 0.02 - (sigma_inf - sigma_y) * std::exp(-delta * 0.02), 1e-6);
}

TEST(FEA_plastic_j2, tangent_finite_differences) {
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetIsotropicHardeningModulus(1e9);
    material->SetSaturationHardening(350e6, 100);
    material->SetKinematicHardeningModulus(3e9);
    auto data_base = material->CreateMaterialPointData();
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());
    ASSERT_TRUE(data);

    // First plastic step, committed, then a second multiaxial plastic state
    ChMatrix33d E1;
    E1 << 3e-3, 1e-3, 0, 1e-3, -1e-3, 5e-4, 0, 5e-4, -1e-3;
    ChStressTensor<> S;
    material->ComputeStress(S, StretchFromStrain(E1), nullptr, data, nullptr);
    material->ComputeUpdateEndStep(data, nullptr, 0);
    EXPECT_GT(data->GetAccumulatedPlasticStrain(), 0);

    ChMatrix33d E2;
    E2 << 5e-3, 2e-3, -1e-3, 2e-3, -2e-3, 1e-3, -1e-3, 1e-3, -1.5e-3;
    ChMatrixNM<double, 6, 6> C;
    ChMatrixNM<double, 6, 6> D;
    material->ComputeTangentModulus(C, &D, StretchFromStrain(E2), nullptr, data, nullptr);
    EXPECT_EQ(D.cwiseAbs().maxCoeff(), 0);
    EXPECT_GT(data->alpha_trial, data->GetAccumulatedPlasticStrain());

    // Central differences of S with respect to the strain in Voigt notation {E11 E22 E33 2E23 2E13 2E12}
    const int vi[6] = {0, 1, 2, 1, 0, 0};
    const int vj[6] = {0, 1, 2, 2, 2, 1};
    const double h = 1e-8;
    ChMatrixNM<double, 6, 6> C_fd;
    for (int j = 0; j < 6; j++) {
        double dE = (j < 3) ? h : 0.5 * h;
        ChMatrix33d Ep = E2, Em = E2;
        Ep(vi[j], vj[j]) += dE;
        Em(vi[j], vj[j]) -= dE;
        if (j >= 3) {
            Ep(vj[j], vi[j]) += dE;
            Em(vj[j], vi[j]) -= dE;
        }
        ChStressTensor<> Sp, Sm;
        material->ComputeStress(Sp, StretchFromStrain(Ep), nullptr, data, nullptr);
        material->ComputeStress(Sm, StretchFromStrain(Em), nullptr, data, nullptr);
        C_fd.col(j) = (Sp - Sm) / (2 * h);
    }
    double err = (C - C_fd).cwiseAbs().maxCoeff() / C.cwiseAbs().maxCoeff();
    EXPECT_LT(err, 1e-6);

    // The plastic tangent is softer than the elastic one, and symmetric (associative flow)
    EXPECT_LT((C - C.transpose()).cwiseAbs().maxCoeff(), 1e-9 * C.cwiseAbs().maxCoeff());
    EXPECT_LT(C(0, 0), material->GetLameFirstParam() + 2 * material->GetShearModulus());

    // Stress evaluations do not change the committed state
    double alpha_committed = data->GetAccumulatedPlasticStrain();
    material->ComputeStress(S, StretchFromStrain(2 * E2), nullptr, data, nullptr);
    EXPECT_EQ(data->GetAccumulatedPlasticStrain(), alpha_committed);
}

TEST(FEA_plastic_j2, extreme_and_nonfinite_trial_state) {
    auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(200e9, 0.3, 250e6);
    mat->SetSaturationHardening(500e6, 20.0);
    mat->SetKinematicHardeningModulus(1e9);
    auto mp_data = mat->CreateMaterialPointData();

    ChStressTensor<> S;
    ChMatrixNM<double, 6, 6> C;

    // Extreme and non-finite deformation gradients must stay finite and not corrupt committed data
    ChMatrix33d F_huge = ChMatrix33d::Identity();
    F_huge(0, 0) = 1e160;
    mat->ComputeTangentModulus(C, nullptr, F_huge, nullptr, mp_data.get(), nullptr);
    mat->ComputeStress(S, F_huge, nullptr, mp_data.get(), nullptr);
    EXPECT_TRUE(C.allFinite());
    EXPECT_TRUE(S.allFinite());

    ChMatrix33d F_nan = ChMatrix33d::Identity();
    F_nan(0, 0) = std::numeric_limits<double>::quiet_NaN();
    mat->ComputeTangentModulus(C, nullptr, F_nan, nullptr, mp_data.get(), nullptr);
    mat->ComputeStress(S, F_nan, nullptr, mp_data.get(), nullptr);
    EXPECT_TRUE(C.allFinite());
    EXPECT_TRUE(S.allFinite());
}
