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

#ifndef CHMATERIAL3DSTRESSPLASTICJ2_H
#define CHMATERIAL3DSTRESSPLASTICJ2_H

#include "chrono/fea/multiphysics/ChMaterial3DStress.h"

namespace chrono {
namespace fea {

/// @addtogroup chrono_fea
/// @{

/// Per-point state of ChMaterial3DStressPlasticJ2.
/// The committed values are those of the end of the last time step (or nonlinear static step). The trial values
/// are those of the last stress evaluation; they become the committed values in ComputeUpdateEndStep().
class ChApi ChFieldDataPlasticJ2 : public ChFieldDataStateless {
  public:
    ChFieldDataPlasticJ2();

    /// Plastic part of the Green-Lagrange strain, committed at the end of the last step.
    const ChMatrix33d& GetPlasticStrain() const { return E_p; }

    /// Equivalent (accumulated) plastic strain, committed at the end of the last step.
    double GetAccumulatedPlasticStrain() const { return alpha; }

    /// Back stress of kinematic hardening (deviatoric, 2nd Piola-Kirchhoff), committed at the end of the last step.
    const ChMatrix33d& GetBackStress() const { return beta; }

    ChMatrix33d E_p;   ///< plastic Green-Lagrange strain (committed)
    double alpha;      ///< equivalent plastic strain (committed)
    ChMatrix33d beta;  ///< back stress (committed)

    ChMatrix33d E_p_trial;   ///< plastic Green-Lagrange strain at the last stress evaluation
    double alpha_trial;      ///< equivalent plastic strain at the last stress evaluation
    ChMatrix33d beta_trial;  ///< back stress at the last stress evaluation
};

/// Elastoplastic material with von Mises (J2) yield condition, isotropic and kinematic hardening.
/// The elastic law is St. Venant-Kirchhoff, with an additive split of the Green-Lagrange strain E = E_e + E_p, so that
/// S = lambda * tr(E_e) * I + 2 * mu * E_e for the 2nd Piola-Kirchhoff stress S. The yield function is
///     f = |dev(S) - beta| - sqrt(2/3) * K(alpha),
/// with the isotropic hardening law (linear plus Voce saturation)
///     K(alpha) = sigma_y + H_iso * alpha + (sigma_inf - sigma_y) * (1 - exp(-delta * alpha))
/// and linear (Prager) kinematic hardening of the back stress beta, d(beta) = 2/3 * H_kin * d(E_p).
/// Flow is associative, alpha is the equivalent plastic strain, d(alpha) = sqrt(2/3) * |d(E_p)|, so that in a uniaxial
/// test the plastic modulus is H_iso + H_kin.
/// The stress is computed by radial return (backward Euler from the state committed at the end of the last step) and
/// the tangent modulus is the algorithmic (consistent) one, see J.C. Simo, T.J.R. Hughes, "Computational Inelasticity",
/// Springer 1998, Box 3.2. The model suits large rotations with small strains (metals).
/// The plastic state is stored per material point (ChFieldDataPlasticJ2). It is updated only in ComputeUpdateEndStep(),
/// which ChFEModel calls at the end of each time step or nonlinear static step, so ComputeStress() and
/// ComputeTangentModulus() can be called any number of times within a step.
class ChApi ChMaterial3DStressPlasticJ2 : public ChMaterial3DStress {
  public:
    ChMaterial3DStressPlasticJ2(double young = 2e11, double poisson = 0.3, double yield_stress = 2.5e8);

    virtual ~ChMaterial3DStressPlasticJ2() {}

    /// Set the Young elastic modulus, in Pa (N/m^2).
    void SetYoungModulus(double E) { m_E = E; }

    /// Get the Young elastic modulus, in Pa (N/m^2).
    double GetYoungModulus() const { return m_E; }

    /// Set the Poisson ratio.
    void SetPoissonRatio(double v) { m_poisson = v; }

    /// Get the Poisson ratio.
    double GetPoissonRatio() const { return m_poisson; }

    /// Get the shear modulus G, in Pa (N/m^2).
    double GetShearModulus() const { return m_E / (2 * (1 + m_poisson)); }

    /// Get Lame's first parameter, in Pa (N/m^2).
    double GetLameFirstParam() const { return (m_poisson * m_E) / ((1 + m_poisson) * (1 - 2 * m_poisson)); }

    /// Get the bulk modulus, in Pa (N/m^2).
    double GetBulkModulus() const { return m_E / (3 * (1 - 2 * m_poisson)); }

    /// Set the initial yield stress sigma_y (uniaxial), in Pa.
    void SetYieldStress(double sigma_y) { m_yield = sigma_y; }

    /// Get the initial yield stress sigma_y (uniaxial), in Pa.
    double GetYieldStress() const { return m_yield; }

    /// Set the linear isotropic hardening modulus H_iso, in Pa (slope of the uniaxial yield stress versus the
    /// equivalent plastic strain).
    void SetIsotropicHardeningModulus(double H) { m_H_iso = H; }

    /// Get the linear isotropic hardening modulus H_iso, in Pa.
    double GetIsotropicHardeningModulus() const { return m_H_iso; }

    /// Set the Voce saturation term of isotropic hardening: the yield stress tends to sigma_inf + H_iso * alpha with
    /// the rate delta. Set sigma_inf equal to the yield stress (the default) to disable it.
    void SetSaturationHardening(double sigma_inf, double delta) {
        m_sigma_inf = sigma_inf;
        m_delta = delta;
    }

    /// Get the saturation yield stress sigma_inf of the Voce term, in Pa.
    double GetSaturationStress() const { return m_sigma_inf; }

    /// Get the saturation rate delta of the Voce term.
    double GetSaturationRate() const { return m_delta; }

    /// Set the linear kinematic hardening modulus H_kin, in Pa.
    void SetKinematicHardeningModulus(double H) { m_H_kin = H; }

    /// Get the linear kinematic hardening modulus H_kin, in Pa.
    double GetKinematicHardeningModulus() const { return m_H_kin; }

    /// Uniaxial yield stress K(alpha) of isotropic hardening, at the equivalent plastic strain alpha.
    double ComputeYieldStress(double alpha) const;

    /// Compute the 2nd Piola-Kirchhoff stress, by radial return from the plastic state committed at the end of the last
    /// step. The resulting plastic state is stored as the trial state of the material point.
    virtual void ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, const ChMatrix33d* l, ChFieldData* data_per_point, ChElementData* data_per_element) override;

    /// Compute the algorithmic (consistent) tangent modulus C, as in dS = C * dE.
    /// D is zero, since the material is rate independent.
    virtual void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                       ChMatrixNM<double, 6, 6>* D,
                                       const ChMatrix33d& F,
                                       const ChMatrix33d* l,
                                       ChFieldData* data_per_point,
                                       ChElementData* data_per_element) override;

    /// Commit the plastic state of the last stress evaluation.
    virtual void ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) override;

    /// The material is rate independent: the spatial velocity gradient is not needed.
    virtual bool IsSpatialVelocityGradientNeeded() const override { return false; }

    /// Create the per-point plastic state, of type ChFieldDataPlasticJ2.
    virtual std::unique_ptr<ChFieldData> CreateMaterialPointData() const override;

  private:
    /// Radial return from the committed state of 'data' (virgin state if nullptr) at the deformation gradient F.
    /// Stores the trial state in 'data', if any, and computes the stress and, if C is not null, the consistent tangent.
    void ReturnMapping(const ChMatrix33d& F, ChFieldDataPlasticJ2* data, ChStressTensor<>& S_stress, ChMatrixNM<double, 6, 6>* C) const;

    double m_E;          ///< Young modulus
    double m_poisson;    ///< Poisson ratio
    double m_yield;      ///< initial yield stress
    double m_H_iso;      ///< linear isotropic hardening modulus
    double m_sigma_inf;  ///< saturation yield stress of the Voce term
    double m_delta;      ///< saturation rate of the Voce term
    double m_H_kin;      ///< linear kinematic hardening modulus
};

/// @} chrono_fea

}  // end namespace fea
}  // end namespace chrono

#endif
