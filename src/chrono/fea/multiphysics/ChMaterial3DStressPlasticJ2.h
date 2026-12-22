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

class ChFunction;

namespace fea {

/// @addtogroup chrono_fea
/// @{

/// Per-point state of ChMaterial3DStressPlasticJ2.
/// The committed values are those of the end of the last time step (or nonlinear static step). The trial values
/// are those of the last stress evaluation; they become the committed values in ComputeUpdateEndStep().
class ChApi ChFieldDataPlasticJ2 : public ChFieldDataStateless {
  public:
    ChFieldDataPlasticJ2();

    /// Plastic strain: the plastic part of the Green-Lagrange strain, or the
    /// logarithmic plastic strain ln(C_p) / 2 with the Hencky strain formulation.
    const ChMatrix33d& GetPlasticStrain() const { return E_p; }

    /// Inverse C_p^-1 of the plastic right Cauchy-Green tensor C_p = F_p^T * F_p, committed at the end of the last step.
    /// Used by the Hencky strain formulation only (identity otherwise).
    const ChMatrix33d& GetInversePlasticRightCauchyGreen() const { return C_p_inv; }

    /// Equivalent (accumulated) plastic strain, committed at the end of the last step.
    double GetAccumulatedPlasticStrain() const { return alpha; }

    /// Back stress of kinematic hardening (deviatoric, 2nd Piola-Kirchhoff), committed at the end of the last step.
    const ChMatrix33d& GetBackStress() const { return beta; }

    /// Accumulated plastic work per unit volume, committed at the end of the last step.
    double GetPlasticWork() const { return w_p; }

    /// Incremental plastic work per unit volume from the last stress evaluation.
    double GetIncrementalPlasticWork() const { return dw_p_trial; }

    ChMatrix33d E_p;   ///< plastic strain (committed)
    double alpha;      ///< equivalent plastic strain (committed)
    ChMatrix33d beta;  ///< back stress (committed)
    double w_p;        ///< accumulated plastic work per unit volume (committed)

    ChMatrix33d C_p_inv;        ///< inverse plastic right Cauchy-Green tensor, Hencky strain formulation (committed)
    ChMatrix33d C_p_inv_trial;  ///< inverse plastic right Cauchy-Green tensor at the last stress evaluation

    ChMatrix33d E_p_trial;   ///< plastic strain at the last stress evaluation
    double alpha_trial;      ///< equivalent plastic strain at the last stress evaluation
    ChMatrix33d beta_trial;  ///< back stress at the last stress evaluation
    double dw_p_trial;       ///< incremental plastic work per unit volume at the last stress evaluation
};

/// Elastoplastic material with von Mises (J2) yield condition, isotropic and kinematic hardening.
/// The elastic law is St. Venant-Kirchhoff, with an additive split of the Green-Lagrange strain E = E_e + E_p, so that
/// S = lambda * tr(E_e) * I + 2 * mu * E_e for the 2nd Piola-Kirchhoff stress S. The yield function is
///     f = |dev(S) - beta| - sqrt(2/3) * K(alpha, T),
/// with the isotropic hardening law (linear plus Voce saturation)
///     K(alpha, T) = sigma_y(T) + H_iso(T) * alpha + (sigma_inf(T) - sigma_y(T)) * (1 - exp(-delta * alpha))
/// and linear (Prager) kinematic hardening of the back stress beta, d(beta) = 2/3 * H_kin(T) * d(E_p).
/// Flow is associative, alpha is the equivalent plastic strain, d(alpha) = sqrt(2/3) * |d(E_p)|, so that in a uniaxial
/// test the plastic modulus is H_iso + H_kin.
/// Elastic and plastic parameters (E, sigma_y, H_iso, sigma_inf, H_kin) default to temperature-independent constants
/// and can optionally vary with temperature T via ChFunction objects.
/// The stress is computed by radial return (backward Euler from the state committed at the end of the last step) and
/// the tangent modulus is the algorithmic (consistent) one, see J.C. Simo, T.J.R. Hughes, "Computational Inelasticity",
/// Springer 1998, Box 3.2. The model suits large rotations with small strains (metals).
/// Optionally (SetStrainFormulation), the Hencky strain formulation extends the model to finite strains: it uses the
/// multiplicative split F = F_e * F_p, the logarithmic elastic strain eps_e = ln(b_e) / 2 of the elastic left
/// Cauchy-Green tensor b_e = F * C_p^-1 * F^T, the Hencky elastic law tau = kappa * tr(eps_e) * I + 2 * mu * dev(eps_e)
/// for the Kirchhoff stress tau, the yield function above with dev(tau) in place of dev(S), and the exponential return
/// mapping in principal logarithmic strains of J.C. Simo, "Algorithms for static and dynamic multiplicative plasticity
/// that preserve the classical return mapping schemes of the infinitesimal theory", Comput. Methods Appl. Mech. Engrg.
/// 99 (1992) 61-112. It preserves the plastic volume (det(C_p) = 1) and gives the true (Kirchhoff) flow stress K(alpha)
/// in uniaxial tension, hence the load maximum (Considere point) of a tension bar. The returned stress is
/// S = F^-1 * tau * F^-T, with the consistent tangent dS/dE. Kinematic hardening is not available with this formulation.
/// The default Green-Lagrange formulation keeps the results of existing models.
/// The plastic state is stored per material point (ChFieldDataPlasticJ2). It is updated only in ComputeUpdateEndStep(),
/// which ChFEModel calls at the end of each time step or nonlinear static step, so ComputeStress() and
/// ComputeTangentModulus() can be called any number of times within a step.
class ChApi ChMaterial3DStressPlasticJ2 : public ChMaterial3DStress {
  public:
    ChMaterial3DStressPlasticJ2(double young = 2e11, double poisson = 0.3, double yield_stress = 2.5e8);

    virtual ~ChMaterial3DStressPlasticJ2();

    /// Strain measure and kinematics of the elastoplastic split.
    enum class StrainFormulation {
        GreenLagrange,  ///< Green-Lagrange strain, additive split E = E_e + E_p (small strains, large rotations)
        Hencky          ///< logarithmic strain, multiplicative split F = F_e * F_p (finite strains)
    };

    /// Set the strain formulation. The default is StrainFormulation::GreenLagrange.
    /// With StrainFormulation::Hencky, the stress evaluation throws std::invalid_argument if the kinematic hardening
    /// modulus is not zero. Set the formulation before the first stress evaluation.
    void SetStrainFormulation(StrainFormulation formulation) { m_strain_form = formulation; }

    /// Get the strain formulation.
    StrainFormulation GetStrainFormulation() const { return m_strain_form; }

    /// Set the Young elastic modulus, in Pa (N/m^2). Clears any temperature-dependent Young modulus function.
    void SetYoungModulus(double E) {
        m_E = E;
        m_E_func.reset();
    }

    /// Get the constant Young elastic modulus, in Pa (N/m^2).
    double GetYoungModulus() const { return m_E; }

    /// Set a temperature-dependent Young elastic modulus function E(T), in Pa (N/m^2).
    /// Pass nullptr to revert to the constant scalar Young modulus.
    void SetYoungModulusFunction(std::shared_ptr<ChFunction> func) { m_E_func = func; }

    /// Get the temperature-dependent Young elastic modulus function E(T), or nullptr if constant.
    std::shared_ptr<ChFunction> GetYoungModulusFunction() const { return m_E_func; }

    /// Get the Young elastic modulus at temperature T, in Pa (N/m^2).
    double GetYoungModulus(double T) const;

    /// Set the Poisson ratio.
    void SetPoissonRatio(double v) { m_poisson = v; }

    /// Get the Poisson ratio.
    double GetPoissonRatio() const { return m_poisson; }

    /// Get the shear modulus G, in Pa (N/m^2).
    double GetShearModulus() const { return m_E / (2 * (1 + m_poisson)); }

    /// Get the shear modulus G at temperature T, in Pa (N/m^2).
    double GetShearModulus(double T) const { return GetYoungModulus(T) / (2 * (1 + m_poisson)); }

    /// Get Lame's first parameter, in Pa (N/m^2).
    double GetLameFirstParam() const { return (m_poisson * m_E) / ((1 + m_poisson) * (1 - 2 * m_poisson)); }

    /// Get Lame's first parameter at temperature T, in Pa (N/m^2).
    double GetLameFirstParam(double T) const { return (m_poisson * GetYoungModulus(T)) / ((1 + m_poisson) * (1 - 2 * m_poisson)); }

    /// Get the bulk modulus, in Pa (N/m^2).
    double GetBulkModulus() const { return m_E / (3 * (1 - 2 * m_poisson)); }

    /// Get the bulk modulus at temperature T, in Pa (N/m^2).
    double GetBulkModulus(double T) const { return GetYoungModulus(T) / (3 * (1 - 2 * m_poisson)); }

    /// Set the initial yield stress sigma_y (uniaxial), in Pa. Clears any temperature-dependent yield stress function.
    void SetYieldStress(double sigma_y) {
        m_yield = sigma_y;
        m_yield_func.reset();
    }

    /// Get the constant initial yield stress sigma_y (uniaxial), in Pa.
    double GetYieldStress() const { return m_yield; }

    /// Set a temperature-dependent initial yield stress function sigma_y(T), in Pa.
    /// Pass nullptr to revert to the constant scalar yield stress.
    void SetYieldStressFunction(std::shared_ptr<ChFunction> func) { m_yield_func = func; }

    /// Get the temperature-dependent yield stress function sigma_y(T), or nullptr if constant.
    std::shared_ptr<ChFunction> GetYieldStressFunction() const { return m_yield_func; }

    /// Get the initial yield stress sigma_y at temperature T (uniaxial), in Pa.
    double GetYieldStress(double T) const;

    /// Set the linear isotropic hardening modulus H_iso, in Pa (slope of the uniaxial yield stress versus the
    /// equivalent plastic strain). Clears any temperature-dependent isotropic hardening function.
    void SetIsotropicHardeningModulus(double H) {
        m_H_iso = H;
        m_H_iso_func.reset();
    }

    /// Get the constant linear isotropic hardening modulus H_iso, in Pa.
    double GetIsotropicHardeningModulus() const { return m_H_iso; }

    /// Set a temperature-dependent linear isotropic hardening modulus function H_iso(T), in Pa.
    /// Pass nullptr to revert to the constant scalar modulus.
    void SetIsotropicHardeningFunction(std::shared_ptr<ChFunction> func) { m_H_iso_func = func; }

    /// Get the temperature-dependent linear isotropic hardening modulus function H_iso(T), or nullptr if constant.
    std::shared_ptr<ChFunction> GetIsotropicHardeningFunction() const { return m_H_iso_func; }

    /// Get the linear isotropic hardening modulus H_iso at temperature T, in Pa.
    double GetIsotropicHardeningModulus(double T) const;

    /// Set the Voce saturation term of isotropic hardening: the yield stress tends to sigma_inf + H_iso * alpha with
    /// the rate delta. Set sigma_inf equal to the yield stress (the default) to disable it.
    /// Clears any temperature-dependent saturation stress function.
    void SetSaturationHardening(double sigma_inf, double delta) {
        m_sigma_inf = sigma_inf;
        m_delta = delta;
        m_sigma_inf_func.reset();
    }

    /// Set a temperature-dependent Voce saturation stress function sigma_inf(T), in Pa.
    /// Pass nullptr to revert to the constant scalar saturation stress.
    void SetSaturationStressFunction(std::shared_ptr<ChFunction> func) { m_sigma_inf_func = func; }

    /// Get the temperature-dependent Voce saturation stress function sigma_inf(T), or nullptr if constant.
    std::shared_ptr<ChFunction> GetSaturationStressFunction() const { return m_sigma_inf_func; }

    /// Get the constant saturation yield stress sigma_inf of the Voce term, in Pa.
    double GetSaturationStress() const { return m_sigma_inf; }

    /// Get the saturation yield stress sigma_inf at temperature T, in Pa.
    double GetSaturationStress(double T) const;

    /// Get the saturation rate delta of the Voce term.
    double GetSaturationRate() const { return m_delta; }

    /// Set the linear kinematic hardening modulus H_kin, in Pa. Clears any temperature-dependent kinematic hardening function.
    void SetKinematicHardeningModulus(double H) {
        m_H_kin = H;
        m_H_kin_func.reset();
    }

    /// Get the constant linear kinematic hardening modulus H_kin, in Pa.
    double GetKinematicHardeningModulus() const { return m_H_kin; }

    /// Set a temperature-dependent linear kinematic hardening modulus function H_kin(T), in Pa.
    /// Pass nullptr to revert to the constant scalar modulus.
    void SetKinematicHardeningFunction(std::shared_ptr<ChFunction> func) { m_H_kin_func = func; }

    /// Get the temperature-dependent linear kinematic hardening modulus function H_kin(T), or nullptr if constant.
    std::shared_ptr<ChFunction> GetKinematicHardeningFunction() const { return m_H_kin_func; }

    /// Get the linear kinematic hardening modulus H_kin at temperature T, in Pa.
    double GetKinematicHardeningModulus(double T) const;

    /// Set the reference temperature used when temperature-independent virtual interfaces are called, in K.
    void SetReferenceTemperature(double T_ref) { m_ref_temp = T_ref; }

    /// Get the reference temperature used when temperature-independent virtual interfaces are called, in K.
    double GetReferenceTemperature() const { return m_ref_temp; }

    /// Return true if any elastic or plastic property has a temperature-dependent ChFunction attached.
    bool HasTemperatureDependence() const { return m_E_func || m_yield_func || m_H_iso_func || m_sigma_inf_func || m_H_kin_func; }

    /// Uniaxial yield stress K(alpha) of isotropic hardening, at the equivalent plastic strain alpha (at reference temperature).
    double ComputeYieldStress(double alpha) const;

    /// Uniaxial yield stress K(alpha, T) of isotropic hardening, at the equivalent plastic strain alpha and temperature T.
    double ComputeYieldStress(double alpha, double T) const;

    /// Compute the 2nd Piola-Kirchhoff stress, by radial return from the plastic state committed at the end of the last
    /// step. The resulting plastic state is stored as the trial state of the material point.
    virtual void ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, const ChMatrix33d* l, ChFieldData* data_per_point, ChElementData* data_per_element) override;

    /// Compute the 2nd Piola-Kirchhoff stress at temperature T, by radial return from the committed plastic state.
    void ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, double T, ChFieldData* data_per_point, ChElementData* data_per_element);

    /// Compute the algorithmic (consistent) tangent modulus C, as in dS = C * dE.
    /// D is zero, since the material is rate independent.
    virtual void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                       ChMatrixNM<double, 6, 6>* D,
                                       const ChMatrix33d& F,
                                       const ChMatrix33d* l,
                                       ChFieldData* data_per_point,
                                       ChElementData* data_per_element) override;

    /// Compute the algorithmic (consistent) tangent modulus C at temperature T, as in dS = C * dE.
    /// D is zero, since the material is rate independent.
    void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                               ChMatrixNM<double, 6, 6>* D,
                               const ChMatrix33d& F,
                               double T,
                               ChFieldData* data_per_point,
                               ChElementData* data_per_element);

    /// Evaluate the 2nd Piola-Kirchhoff stress S_stress, consistent tangent C = dS/dE (if non-null), and optional
    /// temperature/dissipation sensitivities dS_dT = dS/dT|_F, ddw_p_dE = d(dw_p)/dE|_T, and ddw_p_dT = d(dw_p)/dT|_F.
    void ComputeThermoMechanicalResponse(const ChMatrix33d& F,
                                         double T,
                                         ChFieldData* data_per_point,
                                         ChStressTensor<>& S_stress,
                                         ChMatrixNM<double, 6, 6>* C,
                                         ChStressTensor<>* dS_dT = nullptr,
                                         ChStressTensor<>* ddw_p_dE = nullptr,
                                         double* ddw_p_dT = nullptr) const;

    /// Commit the plastic state of the last stress evaluation.
    virtual void ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) override;

    /// The material is rate independent: the spatial velocity gradient is not needed.
    virtual bool IsSpatialVelocityGradientNeeded() const override { return false; }

    /// Create the per-point plastic state, of type ChFieldDataPlasticJ2.
    virtual std::unique_ptr<ChFieldData> CreateMaterialPointData() const override;

  private:
    struct MaterialParams {
        double E;
        double dE;
        double mu;
        double dmu;
        double lambda;
        double dlambda;
        double kappa;
        double dkappa;
        double sigma_y;
        double dsigma_y;
        double H_iso;
        double dH_iso;
        double sigma_inf;
        double dsigma_inf;
        double H_kin;
        double dH_kin;
    };

    MaterialParams EvaluateParameters(double T, bool need_T_derivs) const;

    /// Radial return from the committed state of 'data' (virgin state if nullptr) at deformation gradient F and temperature T.
    /// Stores the trial state in 'data', if any, and computes stress and optional tangent/sensitivity quantities.
    void ReturnMapping(const ChMatrix33d& F,
                       double T,
                       ChFieldDataPlasticJ2* data,
                       ChStressTensor<>& S_stress,
                       ChMatrixNM<double, 6, 6>* C,
                       ChStressTensor<>* dS_dT,
                       ChStressTensor<>* ddw_p_dE,
                       double* ddw_p_dT) const;

    double m_E;          ///< Young modulus
    double m_poisson;    ///< Poisson ratio
    double m_yield;      ///< initial yield stress
    double m_H_iso;      ///< linear isotropic hardening modulus
    double m_sigma_inf;  ///< saturation yield stress of the Voce term
    double m_delta;      ///< saturation rate of the Voce term
    double m_H_kin;      ///< linear kinematic hardening modulus
    double m_ref_temp;   ///< reference temperature for temperature-independent calls

    StrainFormulation m_strain_form;  ///< strain formulation

    std::shared_ptr<ChFunction> m_E_func;
    std::shared_ptr<ChFunction> m_yield_func;
    std::shared_ptr<ChFunction> m_H_iso_func;
    std::shared_ptr<ChFunction> m_sigma_inf_func;
    std::shared_ptr<ChFunction> m_H_kin_func;
};

/// @} chrono_fea

}  // end namespace fea
}  // end namespace chrono

#endif
