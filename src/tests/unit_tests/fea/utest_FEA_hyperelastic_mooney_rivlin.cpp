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
// Tests for the Mooney-Rivlin form of ChMaterial3DStressOgden (alpha = {2, -2}, mu = {2 C10, -2 C01}).
//
// - Incompressible uniaxial tension and compression, F = diag(s, s^-1/2, s^-1/2): the pressure cancels in the
//   difference of the Cauchy stresses, so the nominal stress is P = (sigma_11 - sigma_22) / s, and the Mooney-Rivlin
//   law gives P = 2 (s - s^-2) (C10 + C01 / s).
// - Simple shear of amplitude g: the Mooney-Rivlin shear stress is sigma_12 = 2 (C10 + C01) g, exactly.
// - Pure volume change F = j^(1/3) I: S = kappa (J - 1) J C^-1, with C = j^(2/3) I.
// - Default construction: no coefficients and kappa = 0, so the stress is zero for any deformation, and a material with
//   deviatoric coefficients only gives no stress for a pure volume change.
//
// =============================================================================

#include <cmath>

#include "chrono/fea/multiphysics/ChMaterial3DStressOgden.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

const double C10 = 0.5e6;
const double C01 = 0.1e6;
const double kappa = 1e9;

// Cauchy stress sigma = F S F^T / J from the 2nd Piola-Kirchhoff stress of the material
static ChMatrix33d CauchyStress(ChMaterial3DStressOgden& material, const ChMatrix33d& F) {
    ChStressTensor<> S_voigt;
    material.ComputeStress(S_voigt, F, nullptr, nullptr, nullptr);
    ChMatrix33d S;
    S_voigt.ConvertToMatrix(S);
    return F * S * F.transpose() / F.determinant();
}

TEST(FEA_hyperelastic_mooney_rivlin, coefficients) {
    ChMaterial3DStressOgden material;
    material.SetAsMooneyRivlin(C10, C01, kappa);
    ASSERT_EQ(material.CoefficientsMu().size(), 2);
    EXPECT_DOUBLE_EQ(material.CoefficientsMu()[0], 2 * C10);
    EXPECT_DOUBLE_EQ(material.CoefficientsMu()[1], -2 * C01);
    EXPECT_DOUBLE_EQ(material.CoefficientsAlpha()[0], 2);
    EXPECT_DOUBLE_EQ(material.CoefficientsAlpha()[1], -2);
    EXPECT_DOUBLE_EQ(material.GetKappa(), kappa);
}

TEST(FEA_hyperelastic_mooney_rivlin, uniaxial_incompressible) {
    ChMaterial3DStressOgden material;
    material.SetAsMooneyRivlin(C10, C01, kappa);

    for (double s : {0.5, 0.8, 1.2, 2.0, 3.0}) {
        ChMatrix33d F = ChMatrix33d::Zero();
        F(0, 0) = s;
        F(1, 1) = F(2, 2) = 1 / std::sqrt(s);
        ChMatrix33d sigma = CauchyStress(material, F);
        double P = (sigma(0, 0) - sigma(1, 1)) / s;
        double P_expected = 2 * (s - 1 / (s * s)) * (C10 + C01 / s);
        EXPECT_NEAR(P, P_expected, 1e-9 * std::abs(P_expected)) << "stretch " << s;
        EXPECT_NEAR(sigma(1, 1), sigma(2, 2), 1e-9 * std::abs(P_expected));
    }
}

TEST(FEA_hyperelastic_mooney_rivlin, simple_shear) {
    ChMaterial3DStressOgden material;
    material.SetAsMooneyRivlin(C10, C01, kappa);

    for (double g : {0.01, 0.5, 1.0}) {
        ChMatrix33d F = ChMatrix33d::Identity();
        F(0, 1) = g;
        ChMatrix33d sigma = CauchyStress(material, F);
        EXPECT_NEAR(sigma(0, 1), 2 * (C10 + C01) * g, 1e-9 * 2 * (C10 + C01) * g) << "shear " << g;
    }
}

TEST(FEA_hyperelastic_mooney_rivlin, volumetric) {
    ChMaterial3DStressOgden material;
    material.SetAsMooneyRivlin(C10, C01, kappa);

    for (double J : {0.99, 1.01}) {
        ChMatrix33d F = std::cbrt(J) * ChMatrix33d::Identity();
        ChStressTensor<> S;
        material.ComputeStress(S, F, nullptr, nullptr, nullptr);
        double S_expected = kappa * (J - 1) * J / std::pow(J, 2.0 / 3.0);
        for (int i = 0; i < 3; i++)
            EXPECT_NEAR(S(i), S_expected, 1e-9 * std::abs(S_expected));
        for (int i = 3; i < 6; i++)
            EXPECT_NEAR(S(i), 0, 1e-9 * std::abs(S_expected));
    }
}

TEST(FEA_hyperelastic_mooney_rivlin, default_constructor) {
    ChMaterial3DStressOgden material;
    EXPECT_EQ(material.GetKappa(), 0);
    EXPECT_TRUE(material.CoefficientsMu().empty());
    EXPECT_TRUE(material.CoefficientsAlpha().empty());

    // No coefficients and no bulk modulus: zero stress for a general deformation with volume change
    ChMatrix33d F;
    F << 1.2, 0.1, 0.0,  //
        0.0, 0.9, 0.05,  //
        0.02, 0.0, 1.1;
    ChStressTensor<> S;
    material.ComputeStress(S, F, nullptr, nullptr, nullptr);
    for (int i = 0; i < 6; i++)
        EXPECT_EQ(S(i), 0) << "component " << i;

    // Deviatoric coefficients only, bulk modulus left at its default: a pure volume change is stress free
    material.CoefficientsMu() = {2 * C10, -2 * C01};
    material.CoefficientsAlpha() = {2, -2};
    for (double J : {0.9, 1.1}) {
        F = std::cbrt(J) * ChMatrix33d::Identity();
        material.ComputeStress(S, F, nullptr, nullptr, nullptr);
        for (int i = 0; i < 6; i++)
            EXPECT_NEAR(S(i), 0, 1e-9 * (C10 + C01)) << "J " << J << ", component " << i;
    }
}
