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
// Tests for the finite-strain (Hencky, multiplicative) formulation of the J2 elastoplastic material
// ChMaterial3DStressPlasticJ2, at a material point driven by the deformation gradient F:
// - Small strains: the Hencky and the Green-Lagrange formulations agree to second order in the strain over a
//   non-proportional plastic strain cycle below 0.5 %.
// - Uniaxial tension with Voce hardening K(alpha) = sigma_inf - (sigma_inf - sigma_y) exp(-delta alpha), to 20 %
//   logarithmic strain, lateral faces free: the Kirchhoff stress is tau = K(alpha), the logarithmic strain is
//   eps = alpha + tau / E, and the nominal stress P = F/A0 = tau / lambda has its maximum where d(tau)/d(eps) = tau
//   (Considere). With s = (sigma_inf - sigma_y) exp(-delta alpha) this condition reads
//       delta s^2 + (delta (E - sigma_inf) + E) s - E sigma_inf = 0.
// - Objectivity: a rigid rotation superposed on F at every step leaves S and the plastic state unchanged and rotates
//   the Kirchhoff stress tau = F S F^T.
// - The analytic tangent dS/dE agrees with central differences in elastic and plastic states, with a non-coaxial
//   plastic history and with two equal principal stretches. At F = I it is the small-strain elastic tangent.
// - Plastic incompressibility: det(C_p^-1) = 1 over a non-proportional path with rotating principal directions.
// - Temperature and plastic work sensitivities agree with central differences.
//
// =============================================================================

#include <cmath>
#include <stdexcept>

#include "chrono/core/ChRotation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/functions/ChFunctionRamp.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

using Formulation = ChMaterial3DStressPlasticJ2::StrainFormulation;

const double E_young = 200e9;
const double nu = 0.3;
const double sigma_y = 250e6;

// Stretch tensor F = U = sqrt(I + 2 E) with the Green-Lagrange strain E
static ChMatrix33d StretchFromStrain(const ChMatrix33d& E) {
    ChMatrix33d V;
    ChVectorN<double, 3> c;
    ChMatrix33d C = ChMatrix33d::Identity() + 2 * E;
    C.SelfAdjointEigenSolve(V, c);
    return V * c.cwiseSqrt().asDiagonal() * V.transpose();
}

static ChMatrix33d StressMatrix(const ChStressTensor<>& S) {
    ChMatrix33d A;
    S.ConvertToMatrix(A);
    return A;
}

static std::shared_ptr<ChMaterial3DStressPlasticJ2> HardeningMaterial(Formulation formulation) {
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetIsotropicHardeningModulus(2e9);
    material->SetSaturationHardening(350e6, 100);
    material->SetStrainFormulation(formulation);
    return material;
}

// Central differences of S with respect to the Green-Lagrange strain E, in Voigt notation {E11 E22 E33 2E23 2E13 2E12}
static ChMatrixNM<double, 6, 6> TangentFD(ChMaterial3DStressPlasticJ2& material, const ChMatrix33d& E, ChFieldDataPlasticJ2* data) {
    const int vi[6] = {0, 1, 2, 1, 0, 0};
    const int vj[6] = {0, 1, 2, 2, 2, 1};
    const double h = 1e-7;
    ChMatrixNM<double, 6, 6> C_fd;
    for (int j = 0; j < 6; j++) {
        double dE = (j < 3) ? h : 0.5 * h;
        ChMatrix33d Ep = E, Em = E;
        Ep(vi[j], vj[j]) += dE;
        Em(vi[j], vj[j]) -= dE;
        if (j >= 3) {
            Ep(vj[j], vi[j]) += dE;
            Em(vj[j], vi[j]) -= dE;
        }
        ChStressTensor<> Sp, Sm;
        material.ComputeStress(Sp, StretchFromStrain(Ep), nullptr, data, nullptr);
        material.ComputeStress(Sm, StretchFromStrain(Em), nullptr, data, nullptr);
        C_fd.col(j) = (Sp - Sm) / (2 * h);
    }
    return C_fd;
}

static double RelativeError(const ChMatrixNM<double, 6, 6>& C, const ChMatrixNM<double, 6, 6>& C_ref) {
    return (C - C_ref).cwiseAbs().maxCoeff() / C_ref.cwiseAbs().maxCoeff();
}

TEST(FEA_plastic_j2_hencky, small_strain_agreement) {
    // Non-proportional strain cycle E(t) = a (sin(t) D1 + (1 - cos(t)) D2 / 2), plastic for both amplitudes
    ChMatrix33d D1, D2;
    D1 << 1.0, 0.3, 0.1, 0.3, -0.4, 0.2, 0.1, 0.2, -0.5;
    D2 << -0.2, 0.1, 0.4, 0.1, 0.8, -0.3, 0.4, -0.3, 0.1;

    double dS_max[2];
    for (int case_id = 0; case_id < 2; case_id++) {
        const double amp = (case_id == 0) ? 3e-3 : 1.5e-3;
        auto mat_gl = HardeningMaterial(Formulation::GreenLagrange);
        auto mat_h = HardeningMaterial(Formulation::Hencky);
        auto data_gl = mat_gl->CreateMaterialPointData();
        auto data_h = mat_h->CreateMaterialPointData();
        auto pd_gl = dynamic_cast<ChFieldDataPlasticJ2*>(data_gl.get());
        auto pd_h = dynamic_cast<ChFieldDataPlasticJ2*>(data_h.get());

        double e_max = 0, dalpha_max = 0;
        dS_max[case_id] = 0;
        const int N = 40;
        for (int k = 1; k <= N; k++) {
            double t = CH_2PI * k / N;
            ChMatrix33d E = amp * (std::sin(t) * D1 + 0.5 * (1 - std::cos(t)) * D2);
            e_max = std::max(e_max, E.norm());
            ChMatrix33d F = StretchFromStrain(E);
            ChStressTensor<> S_gl, S_h;
            mat_gl->ComputeStress(S_gl, F, nullptr, pd_gl, nullptr);
            mat_h->ComputeStress(S_h, F, nullptr, pd_h, nullptr);
            mat_gl->ComputeUpdateEndStep(pd_gl, nullptr, 0);
            mat_h->ComputeUpdateEndStep(pd_h, nullptr, 0);
            dS_max[case_id] = std::max(dS_max[case_id], (S_gl - S_h).cwiseAbs().maxCoeff());
            dalpha_max = std::max(dalpha_max, std::abs(pd_gl->GetAccumulatedPlasticStrain() - pd_h->GetAccumulatedPlasticStrain()));
        }
        EXPECT_LT(e_max, 5e-3);
        EXPECT_GT(pd_h->GetAccumulatedPlasticStrain(), 1e-3);
        EXPECT_LT(dS_max[case_id], 2 * E_young * e_max * e_max);
        EXPECT_LT(dalpha_max, e_max * e_max);
    }
    // Second order: halving the amplitude divides the difference by about 4
    EXPECT_GT(dS_max[0] / dS_max[1], 3.0);
}

TEST(FEA_plastic_j2_hencky, uniaxial_voce_considere) {
    const double sy = 300e6, sinf = 600e6, delta = 15;
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sy);
    material->SetSaturationHardening(sinf, delta);
    material->SetStrainFormulation(Formulation::Hencky);
    auto data_base = material->CreateMaterialPointData();
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());

    // Considere point, closed form
    const double qa = delta;
    const double qb = delta * (E_young - sinf) + E_young;
    const double qc = -E_young * sinf;
    const double s = (-qb + std::sqrt(qb * qb - 4 * qa * qc)) / (2 * qa);
    const double alpha_c = std::log((sinf - sy) / s) / delta;
    const double tau_c = sinf - s;
    const double eps_c = alpha_c + tau_c / E_young;
    const double P_c = tau_c * std::exp(-eps_c);

    const double d_eps = 1e-3;
    double lat = 1;  // lateral stretch
    double P_max = 0, eps_at_max = 0;
    for (int k = 1; k <= 200; k++) {
        const double eps = k * d_eps;
        const double lam = std::exp(eps);
        ChStressTensor<> S;
        ChMatrixNM<double, 6, 6> C;
        // Newton iterations on the lateral stretch for S22 = S33 = 0, with the consistent tangent
        int iter = 0;
        for (; iter < 20; iter++) {
            ChMatrix33d F = ChMatrix33d::Zero();
            F(0, 0) = lam;
            F(1, 1) = lat;
            F(2, 2) = lat;
            material->ComputeTangentModulus(C, nullptr, F, nullptr, data, nullptr);
            material->ComputeStress(S, F, nullptr, data, nullptr);
            if (std::abs(S.YY()) < 1e-12 * sy)
                break;
            lat -= S.YY() / ((C(1, 1) + C(1, 2)) * lat);
        }
        EXPECT_LE(iter, 6);
        EXPECT_NEAR(S.ZZ(), 0, 1e-12 * sy);
        material->ComputeUpdateEndStep(data, nullptr, 0);

        const double tau = lam * lam * S.XX();
        const double alpha = data->GetAccumulatedPlasticStrain();
        if (alpha > 0) {
            EXPECT_NEAR(tau, material->ComputeYieldStress(alpha), 1e-10 * sy);
            EXPECT_NEAR(data->GetPlasticStrain()(0, 0), alpha, 1e-12);
            EXPECT_NEAR(data->GetPlasticStrain()(1, 1), -0.5 * alpha, 1e-12);
        } else {
            EXPECT_NEAR(tau, E_young * eps, 1e-10 * sy);
        }
        EXPECT_NEAR(alpha, eps - tau / E_young, 1e-12);
        EXPECT_NEAR(data->GetInversePlasticRightCauchyGreen().determinant(), 1, 1e-12);

        const double P = lam * S.XX();
        if (P > P_max) {
            P_max = P;
            eps_at_max = eps;
        }
    }
    EXPECT_GT(eps_c, 0.1);
    EXPECT_LT(eps_c, 0.19);
    EXPECT_NEAR(eps_at_max, eps_c, d_eps);
    EXPECT_LE(P_max, P_c * (1 + 1e-12));
    EXPECT_NEAR(P_max, P_c, 1e-6 * P_c);
}

TEST(FEA_plastic_j2_hencky, objectivity) {
    auto material = HardeningMaterial(Formulation::Hencky);
    auto data_a_base = material->CreateMaterialPointData();
    auto data_b_base = material->CreateMaterialPointData();
    auto data_a = dynamic_cast<ChFieldDataPlasticJ2*>(data_a_base.get());
    auto data_b = dynamic_cast<ChFieldDataPlasticJ2*>(data_b_base.get());

    ChMatrix33d F = ChMatrix33d::Identity();
    for (int k = 1; k <= 6; k++) {
        // Non-proportional finite deformation (stretch and shear), and a different large rotation at each step
        ChMatrix33d dF;
        dF << 1.03, 0.02 * k, 0, 0, 0.99, 0.01, 0.015, 0, 0.985;
        F = dF * F;
        ChMatrix33d Q(QuatFromAngleAxis(0.4 * k, ChVector3d(1, 2, 3 - k).GetNormalized()));
        ChMatrix33d QF = Q * F;

        ChStressTensor<> S_a, S_b;
        ChMatrixNM<double, 6, 6> C_a, C_b;
        material->ComputeTangentModulus(C_a, nullptr, F, nullptr, data_a, nullptr);
        material->ComputeTangentModulus(C_b, nullptr, QF, nullptr, data_b, nullptr);
        material->ComputeStress(S_a, F, nullptr, data_a, nullptr);
        material->ComputeStress(S_b, QF, nullptr, data_b, nullptr);
        material->ComputeUpdateEndStep(data_a, nullptr, 0);
        material->ComputeUpdateEndStep(data_b, nullptr, 0);

        const double S_ref = S_a.cwiseAbs().maxCoeff();
        EXPECT_LT((S_a - S_b).cwiseAbs().maxCoeff(), 1e-10 * S_ref);
        EXPECT_LT(RelativeError(C_b, C_a), 1e-10);
        ChMatrix33d tau_a = F * StressMatrix(S_a) * F.transpose();
        ChMatrix33d tau_b = QF * StressMatrix(S_b) * QF.transpose();
        EXPECT_LT((tau_b - Q * tau_a * Q.transpose()).cwiseAbs().maxCoeff(), 1e-10 * S_ref);
        EXPECT_NEAR(data_a->GetAccumulatedPlasticStrain(), data_b->GetAccumulatedPlasticStrain(), 1e-13);
        EXPECT_LT((data_a->GetInversePlasticRightCauchyGreen() - data_b->GetInversePlasticRightCauchyGreen()).cwiseAbs().maxCoeff(), 1e-12);
    }
    EXPECT_GT(data_a->GetAccumulatedPlasticStrain(), 0.05);
}

TEST(FEA_plastic_j2_hencky, tangent_finite_differences) {
    auto material = HardeningMaterial(Formulation::Hencky);
    ChMatrixNM<double, 6, 6> C;

    // At F = I, the tangent is the small-strain elastic tangent
    {
        auto material_gl = HardeningMaterial(Formulation::GreenLagrange);
        auto data_gl = material_gl->CreateMaterialPointData();
        auto data = material->CreateMaterialPointData();
        ChMatrixNM<double, 6, 6> C_gl;
        material_gl->ComputeTangentModulus(C_gl, nullptr, ChMatrix33d::Identity(), nullptr, data_gl.get(), nullptr);
        material->ComputeTangentModulus(C, nullptr, ChMatrix33d::Identity(), nullptr, data.get(), nullptr);
        EXPECT_LT(RelativeError(C, C_gl), 1e-12);
    }

    // Elastic state of the virgin material
    {
        auto data_base = material->CreateMaterialPointData();
        auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());
        ChMatrix33d E;
        E << 1e-3, 2e-4, 0, 2e-4, -5e-4, 1e-4, 0, 1e-4, 3e-4;
        material->ComputeTangentModulus(C, nullptr, StretchFromStrain(E), nullptr, data, nullptr);
        EXPECT_EQ(data->alpha_trial, 0);
        EXPECT_LT(RelativeError(C, TangentFD(*material, E, data)), 1e-6);
    }

    // Plastic state after a committed finite plastic step in another direction (non-coaxial history)
    {
        auto data_base = material->CreateMaterialPointData();
        auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());
        ChMatrix33d E1, E2;
        E1 << 0.1, 0.03, 0, 0.03, -0.05, 0.01, 0, 0.01, -0.04;
        E2 << 0.15, -0.05, 0.02, -0.05, 0.05, 0.03, 0.02, 0.03, -0.1;
        ChStressTensor<> S;
        material->ComputeStress(S, StretchFromStrain(E1), nullptr, data, nullptr);
        material->ComputeUpdateEndStep(data, nullptr, 0);
        EXPECT_GT(data->GetAccumulatedPlasticStrain(), 0);
        material->ComputeTangentModulus(C, nullptr, StretchFromStrain(E2), nullptr, data, nullptr);
        EXPECT_GT(data->alpha_trial, data->GetAccumulatedPlasticStrain());
        EXPECT_LT(RelativeError(C, TangentFD(*material, E2, data)), 1e-6);
        // Symmetric (hyperelastic law, associative flow)
        EXPECT_LT((C - C.transpose()).cwiseAbs().maxCoeff(), 1e-10 * C.cwiseAbs().maxCoeff());
    }

    // Plastic state with two equal principal stretches, along the coordinate axes (exactly equal principal values) and
    // along rotated axes (equal up to round-off)
    for (double angle : {0.0, 0.7}) {
        auto data_base = material->CreateMaterialPointData();
        auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());
        ChMatrix33d F = ChMatrix33d::Zero();
        F(0, 0) = 1.2;
        F(1, 1) = 0.95;
        F(2, 2) = 0.95;
        ChMatrix33d Q(QuatFromAngleAxis(angle, ChVector3d(1, 1, 0).GetNormalized()));
        F = Q * F * Q.transpose();
        ChMatrix33d E = 0.5 * (F.transpose() * F - ChMatrix33d::Identity());
        material->ComputeTangentModulus(C, nullptr, F, nullptr, data, nullptr);
        EXPECT_GT(data->alpha_trial, 0);
        EXPECT_LT(RelativeError(C, TangentFD(*material, E, data)), 1e-6);
    }
}

TEST(FEA_plastic_j2_hencky, plastic_incompressibility) {
    auto material = HardeningMaterial(Formulation::Hencky);
    auto data_base = material->CreateMaterialPointData();
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());

    // Cyclic shear and stretch along rotating directions
    for (int k = 1; k <= 60; k++) {
        double t = 0.2 * k;
        ChMatrix33d Q(QuatFromAngleAxis(0.5 * t, ChVector3d(0, 0, 1)));
        ChMatrix33d G = ChMatrix33d::Identity();
        G(0, 0) = 1 + 0.1 * std::sin(t);
        G(0, 1) = 0.2 * std::sin(0.7 * t);
        G(1, 2) = 0.1 * std::cos(t);
        ChMatrix33d F = Q * G * Q.transpose();
        ChStressTensor<> S;
        material->ComputeStress(S, F, nullptr, data, nullptr);
        material->ComputeUpdateEndStep(data, nullptr, 0);
        const ChMatrix33d& C_p_inv = data->GetInversePlasticRightCauchyGreen();
        EXPECT_NEAR(C_p_inv.determinant(), 1, 1e-12);
        EXPECT_LT((C_p_inv - C_p_inv.transpose()).cwiseAbs().maxCoeff(), 1e-14);
        EXPECT_NEAR(data->GetPlasticStrain().trace(), 0, 1e-12);
    }
    EXPECT_GT(data->GetAccumulatedPlasticStrain(), 0.2);
}

TEST(FEA_plastic_j2_hencky, thermal_sensitivities_finite_differences) {
    auto material = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    material->SetSaturationHardening(400e6, 20.0);
    material->SetYoungModulusFunction(chrono_types::make_shared<ChFunctionRamp>(200e9 + 300.0 * 1e8, -1e8));
    material->SetYieldStressFunction(chrono_types::make_shared<ChFunctionRamp>(250e6 + 300.0 * 2e5, -2e5));
    material->SetIsotropicHardeningFunction(chrono_types::make_shared<ChFunctionRamp>(2e9 + 300.0 * 2e6, -2e6));
    material->SetSaturationStressFunction(chrono_types::make_shared<ChFunctionRamp>(400e6 + 300.0 * 3e5, -3e5));
    material->SetStrainFormulation(Formulation::Hencky);
    auto data_base = material->CreateMaterialPointData();
    auto data = dynamic_cast<ChFieldDataPlasticJ2*>(data_base.get());

    ChMatrix33d E1, E2;
    E1 << 0.05, 0.02, 0, 0.02, -0.02, 0.01, 0, 0.01, -0.02;
    E2 << 0.08, -0.03, 0.01, -0.03, 0.02, 0.02, 0.01, 0.02, -0.06;
    ChStressTensor<> S;
    material->ComputeStress(S, StretchFromStrain(E1), 350.0, data, nullptr);
    material->ComputeUpdateEndStep(data, nullptr, 1.0);
    EXPECT_GT(data->GetAccumulatedPlasticStrain(), 0);

    const double T2 = 480.0;
    const ChMatrix33d F2 = StretchFromStrain(E2);
    ChMatrixNM<double, 6, 6> C;
    ChStressTensor<> dS_dT, ddw_p_dE;
    double ddw_p_dT = 0;
    material->ComputeThermoMechanicalResponse(F2, T2, data, S, &C, &dS_dT, &ddw_p_dE, &ddw_p_dT);
    EXPECT_GT(data->alpha_trial, data->GetAccumulatedPlasticStrain());

    // Central differences with respect to E2 (Voigt notation) and to T2
    const int vi[6] = {0, 1, 2, 1, 0, 0};
    const int vj[6] = {0, 1, 2, 2, 2, 1};
    const double hE = 1e-7;
    ChMatrixNM<double, 6, 6> C_fd;
    ChStressTensor<> ddw_p_dE_fd;
    for (int j = 0; j < 6; j++) {
        double dE = (j < 3) ? hE : 0.5 * hE;
        ChMatrix33d Ep = E2, Em = E2;
        Ep(vi[j], vj[j]) += dE;
        Em(vi[j], vj[j]) -= dE;
        if (j >= 3) {
            Ep(vj[j], vi[j]) += dE;
            Em(vj[j], vi[j]) -= dE;
        }
        ChStressTensor<> Sp, Sm;
        material->ComputeStress(Sp, StretchFromStrain(Ep), T2, data, nullptr);
        double wp_p = data->GetIncrementalPlasticWork();
        material->ComputeStress(Sm, StretchFromStrain(Em), T2, data, nullptr);
        double wp_m = data->GetIncrementalPlasticWork();
        C_fd.col(j) = (Sp - Sm) / (2 * hE);
        ddw_p_dE_fd(j) = (wp_p - wp_m) / (2 * hE);
    }
    EXPECT_LT(RelativeError(C, C_fd), 1e-6);
    EXPECT_LT((ddw_p_dE - ddw_p_dE_fd).cwiseAbs().maxCoeff() / ddw_p_dE.cwiseAbs().maxCoeff(), 1e-6);

    const double hT = 1e-4;
    ChStressTensor<> STp, STm;
    material->ComputeStress(STp, F2, T2 + hT, data, nullptr);
    double wp_Tp = data->GetIncrementalPlasticWork();
    material->ComputeStress(STm, F2, T2 - hT, data, nullptr);
    double wp_Tm = data->GetIncrementalPlasticWork();
    ChStressTensor<> dS_dT_fd = (STp - STm) / (2 * hT);
    EXPECT_LT((dS_dT - dS_dT_fd).cwiseAbs().maxCoeff() / dS_dT.cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_NEAR(ddw_p_dT, (wp_Tp - wp_Tm) / (2 * hT), 1e-6 * std::abs(ddw_p_dT));
}

TEST(FEA_plastic_j2_hencky, kinematic_hardening_not_available) {
    auto material = HardeningMaterial(Formulation::Hencky);
    material->SetKinematicHardeningModulus(1e9);
    auto data = material->CreateMaterialPointData();
    ChStressTensor<> S;
    EXPECT_THROW(material->ComputeStress(S, ChMatrix33d::Identity(), nullptr, data.get(), nullptr), std::invalid_argument);
}
