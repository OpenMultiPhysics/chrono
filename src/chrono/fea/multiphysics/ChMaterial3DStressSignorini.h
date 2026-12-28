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

#ifndef CHMATERIAL3DSTRESSSIGNORINI_H
#define CHMATERIAL3DSTRESSSIGNORINI_H

#include "chrono/fea/multiphysics/ChMaterial3DHyperelastic.h"

namespace chrono {
namespace fea {

/// @addtogroup chrono_fea
/// @{

/// Compressible three-term polynomial Signorini hyperelastic material (also covering unconstrained Mooney-Rivlin).
/// The strain energy density is written in terms of the isochoric invariants of the right Cauchy-Green tensor
/// C = F^T * F (with J = sqrt(det(C)), I1_bar = J^(-2/3) * tr(C), I2_bar = J^(-4/3) * 0.5 * (tr(C)^2 - tr(C^2))):
///     W(C) = C10 * (I1_bar - 3) + C01 * (I2_bar - 3) + C20 * (I1_bar - 3)^2 + 0.5 * kappa * (J - 1)^2.
///
/// Unlike the two-term Ogden representation (which requires mu_i * alpha_i > 0 per term), arbitrary real signs are
/// permitted for C10, C01, and C20, allowing negative-C10 Mooney-Rivlin and Signorini elastomer fits.
/// The small-strain shear modulus is G0 = 2 * (C10 + C01), and the small-strain bulk modulus is kappa.
/// Both the 2nd Piola-Kirchhoff stress S = 2 * dW/dC and the exact consistent elasticity tangent
/// C_tan = 4 * d^2W/dC^2 (for dS = C_tan * dE) are computed in closed form without eigendecomposition.
/// See G.A. Holzapfel, "Nonlinear Solid Mechanics", Wiley 2000, Section 6.6.
class ChApi ChMaterial3DStressSignorini : public ChMaterial3DHyperelastic {
  public:
    ChMaterial3DStressSignorini(double C10 = 0.0, double C01 = 0.0, double C20 = 0.0, double kappa = 0.0);

    virtual ~ChMaterial3DStressSignorini();

    /// Set all constitutive coefficients at once.
    void SetCoefficients(double C10, double C01, double C20, double kappa);

    /// Set coefficient C10 of (I1_bar - 3). Any real sign is allowed.
    void SetC10(double c10) { m_C10 = c10; }

    /// Get coefficient C10 of (I1_bar - 3).
    double GetC10() const { return m_C10; }

    /// Set coefficient C01 of (I2_bar - 3). Any real sign is allowed.
    void SetC01(double c01) { m_C01 = c01; }

    /// Get coefficient C01 of (I2_bar - 3).
    double GetC01() const { return m_C01; }

    /// Set coefficient C20 of (I1_bar - 3)^2. Any real sign is allowed.
    void SetC20(double c20) { m_C20 = c20; }

    /// Get coefficient C20 of (I1_bar - 3)^2.
    double GetC20() const { return m_C20; }

    /// Set the bulk modulus kappa of the volumetric term 0.5 * kappa * (J - 1)^2.
    void SetKappa(double kappa) { m_kappa = kappa; }

    /// Get the bulk modulus kappa.
    double GetKappa() const { return m_kappa; }

    /// Get the small-strain shear modulus G0 = 2 * (C10 + C01).
    double GetSmallStrainShearModulus() const { return 2.0 * (m_C10 + m_C01); }

    /// Compute the strain energy density W(C_def).
    double ComputeStrainEnergy(const ChMatrix33d& C_def) const;

    /// Compute the 2nd Piola-Kirchhoff stress S = 2 * dW/dC in Voigt notation.
    virtual void ComputeElasticStress(ChStressTensor<>& S_stress, const ChMatrix33d& C_def) override;

    /// Compute the exact closed-form elasticity tangent modulus C_tan = 4 * d^2W/dC^2 (dS = C_tan * dE).
    virtual void ComputeElasticTangentModulus(ChMatrixNM<double, 6, 6>& C_tangent, const ChMatrix33d& C_def) override;

  private:
    double m_C10;
    double m_C01;
    double m_C20;
    double m_kappa;
};

/// @} chrono_fea

}  // end namespace fea
}  // end namespace chrono

#endif
