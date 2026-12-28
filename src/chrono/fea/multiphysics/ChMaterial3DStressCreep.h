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

#ifndef CHMATERIAL3DSTRESSCREEP_H
#define CHMATERIAL3DSTRESSCREEP_H

#include <memory>

#include "chrono/fea/multiphysics/ChMaterial3DStress.h"

namespace chrono {
namespace fea {

/// @addtogroup chrono_fea
/// @{

/// Per-point state of ChMaterial3DStressCreep.
/// The committed values are those at the end of the last converged step. The trial values come from the last stress
/// or tangent evaluation and become the committed values in ComputeUpdateEndStep().
class ChApi ChFieldDataCreep : public ChFieldDataStateless {
  public:
    ChFieldDataCreep();

    /// Deviatoric creep strain tensor E_c (part of the Green-Lagrange strain), committed at the end of the last step.
    const ChMatrix33d& GetCreepStrain() const { return E_c; }

    /// Accumulated equivalent (von Mises) creep strain eps_c, committed at the end of the last step.
    double GetAccumulatedCreepStrain() const { return eps_c; }

    /// Creep time committed at the end of the last step.
    double GetCommittedTime() const { return t_committed; }

    /// Trial deviatoric creep strain tensor from the last stress or tangent evaluation.
    const ChMatrix33d& GetTrialCreepStrain() const { return E_c_trial; }

    /// Trial accumulated equivalent creep strain from the last stress or tangent evaluation.
    double GetTrialAccumulatedCreepStrain() const { return eps_c_trial; }

    /// Trial end-of-step time from the last stress or tangent evaluation.
    double GetTrialTime() const { return t_trial; }

    ChMatrix33d E_c;     ///< creep strain tensor (committed)
    double eps_c;        ///< accumulated equivalent creep strain (committed)
    double t_committed;  ///< committed creep time at the end of the last step

    ChMatrix33d E_c_trial;  ///< creep strain tensor at the last evaluation
    double eps_c_trial;     ///< accumulated equivalent creep strain at the last evaluation
    double t_trial;         ///< end-of-step creep time at the last evaluation
};

/// Viscoplastic power-law creep material (Norton secondary creep and Bailey-Norton primary creep).
/// Uses an additive split of the Green-Lagrange strain E = E_e + E_c with St. Venant-Kirchhoff elasticity
///     S = lambda * tr(E_e) * I + 2 * mu * E_e
/// for the 2nd Piola-Kirchhoff stress S, von Mises equivalent stress q = sqrt(3/2) * |dev(S)|, and associative
/// isochoric deviatoric creep flow
///     d(E_c)/dt = (3/2) * eps_c_dot * dev(S) / q.
///
/// Three equivalent creep rate laws are supported (selected via CreepLaw):
/// - Norton (secondary creep):
///       eps_c_dot = A * q^N
///   with backward-Euler increment d(eps_c) = dt * A * q^N.
/// - TimeHardening (Bailey-Norton primary creep, time hardening):
///       eps_c_dot = A * q^N * t^M,  M > -1
///   integrated analytically in time over [t_n, t_n + dt] at constant stress q = q_{n+1}, giving
///       dt_eff = (t_{n+1}^{M+1} - t_n^{M+1}) / (M + 1),  d(eps_c) = dt_eff * A * q^N,
///   which remains finite at t_n = 0 for all M > -1 (including negative M such as M = -0.5).
/// - StrainHardening (Bailey-Norton primary creep, strain hardening):
///       eps_c_dot = [A * (M + 1)^M * q^N * eps_c^M]^{1/(M+1)},  M > -1
///   integrated analytically over [t_n, t_n + dt] at constant stress q = q_{n+1}, giving
///       eps_{c,n+1} = [eps_{c,n}^{1/(M+1)} + (A * q^N / (M + 1))^{1/(M+1)} * dt]^{M+1},
///   which is free of any singularity at eps_{c,n} = 0 and matches the exact first-step TimeHardening integral.
///
/// For each law, the implicit radial return reduces to the monotone scalar equation
///     q + 3 * G * d(eps_c)(q) - q_trial = 0
/// solved on [0, q_trial] with safeguarded Newton-bisection, and yields the exact symmetric consistent algorithmic
/// tangent C_alg = dS/dE = kappa * (I x I) + 2 * G * theta * P_dev - 2 * G * theta_bar * (n x n).
/// See H. Kraus, "Creep Analysis", Wiley 1980, and J.C. Simo, T.J.R. Hughes, "Computational Inelasticity",
/// Springer 1998.
///
/// Because ChMaterial3DStress::ComputeStress() and ComputeTangentModulus() do not receive the step duration, configure
/// the step increment via SetTimeStep(dt) or the target step end time via SetStepEndTime(t_end) before evaluating
/// through ChFEModelDeformation, or call the explicit (t_n, dt) overloads directly.
class ChApi ChMaterial3DStressCreep : public ChMaterial3DStress {
  public:
    /// Creep rate law formulation.
    enum class CreepLaw {
        Norton,          ///< Secondary creep: eps_c_dot = A * q^N
        TimeHardening,   ///< Bailey-Norton primary creep: eps_c_dot = A * q^N * t^M
        StrainHardening  ///< Bailey-Norton primary creep: eps_c_dot = [A * (M + 1)^M * q^N * eps_c^M]^{1/(M+1)}
    };

    ChMaterial3DStressCreep(double young = 2e11, double poisson = 0.3, double A = 0.0, double N = 1.0, double M = 0.0, CreepLaw law = CreepLaw::Norton);

    virtual ~ChMaterial3DStressCreep();

    /// Set the creep rate law.
    void SetCreepLaw(CreepLaw law) { m_law = law; }

    /// Get the creep rate law.
    CreepLaw GetCreepLaw() const { return m_law; }

    /// Set the Young elastic modulus, in Pa (N/m^2).
    void SetYoungModulus(double E) { m_E = E; }

    /// Get the Young elastic modulus, in Pa (N/m^2).
    double GetYoungModulus() const { return m_E; }

    /// Set the Poisson ratio.
    void SetPoissonRatio(double v) { m_poisson = v; }

    /// Get the Poisson ratio.
    double GetPoissonRatio() const { return m_poisson; }

    /// Get the shear modulus G, in Pa (N/m^2).
    double GetShearModulus() const { return m_E / (2.0 * (1.0 + m_poisson)); }

    /// Get Lame's first parameter lambda, in Pa (N/m^2).
    double GetLameFirstParam() const { return (m_poisson * m_E) / ((1.0 + m_poisson) * (1.0 - 2.0 * m_poisson)); }

    /// Get the bulk modulus kappa, in Pa (N/m^2).
    double GetBulkModulus() const { return m_E / (3.0 * (1.0 - 2.0 * m_poisson)); }

    /// Set the creep pre-factor A (must be non-negative).
    void SetCreepCoefficient(double A);

    /// Get the creep pre-factor A.
    double GetCreepCoefficient() const { return m_A; }

    /// Set the stress exponent N (must be strictly positive).
    void SetStressExponent(double N);

    /// Get the stress exponent N.
    double GetStressExponent() const { return m_N; }

    /// Set the time-hardening exponent M (must satisfy M > -1).
    void SetTimeExponent(double M);

    /// Get the time-hardening exponent M.
    double GetTimeExponent() const { return m_M; }

    /// Set a fixed step duration dt for subsequent virtual ComputeStress/ComputeTangentModulus calls.
    /// Switches away from SetStepEndTime() mode; each evaluation integrates [t_committed, t_committed + dt].
    void SetTimeStep(double dt);

    /// Get the configured step duration dt (used when not in SetStepEndTime() mode).
    double GetTimeStep() const { return m_dt; }

    /// Set the end time t_{n+1} of the current step for subsequent virtual ComputeStress/ComputeTangentModulus calls.
    /// Each evaluation integrates [t_committed, t_end] with dt = max(0, t_end - t_committed).
    void SetStepEndTime(double t_end);

    /// Get the configured step end time.
    double GetStepEndTime() const { return m_step_end_time; }

    /// Return true if virtual evaluations derive dt from SetStepEndTime(), false if they use SetTimeStep().
    bool IsUsingStepEndTime() const { return m_use_end_time; }

    /// Compute the 2nd Piola-Kirchhoff stress using the configured step time/dt and the committed per-point state.
    virtual void ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, const ChMatrix33d* l, ChFieldData* data_per_point, ChElementData* data_per_element) override;

    /// Compute the 2nd Piola-Kirchhoff stress for an explicit step interval [t_n, t_n + dt].
    void ComputeStress(ChStressTensor<>& S_stress, const ChMatrix33d& F, double t_n, double dt, ChFieldData* data_per_point, ChElementData* data_per_element);

    /// Compute the consistent algorithmic tangent modulus C (dS = C * dE) using the configured step time/dt.
    /// D is zero if provided, since the step-discretized return mapping depends on dt rather than spatial velocity
    /// gradient.
    virtual void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                                       ChMatrixNM<double, 6, 6>* D,
                                       const ChMatrix33d& F,
                                       const ChMatrix33d* l,
                                       ChFieldData* data_per_point,
                                       ChElementData* data_per_element) override;

    /// Compute the consistent algorithmic tangent modulus C (dS = C * dE) for an explicit step interval [t_n, t_n + dt].
    /// D is zero if provided.
    void ComputeTangentModulus(ChMatrixNM<double, 6, 6>& C,
                               ChMatrixNM<double, 6, 6>* D,
                               const ChMatrix33d& F,
                               double t_n,
                               double dt,
                               ChFieldData* data_per_point,
                               ChElementData* data_per_element);

    /// Evaluate the 2nd Piola-Kirchhoff stress S_stress and optional consistent tangent C = dS/dE for [t_n, t_n + dt].
    void ComputeCreepResponse(const ChMatrix33d& F, double t_n, double dt, ChFieldData* data_per_point, ChStressTensor<>& S_stress, ChMatrixNM<double, 6, 6>* C) const;

    /// Commit the trial creep state from the last evaluation.
    virtual void ComputeUpdateEndStep(ChFieldData* data_per_point, ChElementData* data_per_element, const double time) override;

    /// The spatial velocity gradient is not needed.
    virtual bool IsSpatialVelocityGradientNeeded() const override { return false; }

    /// Create the per-point creep state, of type ChFieldDataCreep.
    virtual std::unique_ptr<ChFieldData> CreateMaterialPointData() const override;

  private:
    void ResolveStepInterval(const ChFieldDataCreep* data, double& t_n, double& dt) const;

    void ReturnMapping(const ChMatrix33d& F, double t_n, double dt, ChFieldDataCreep* data, ChStressTensor<>& S_stress, ChMatrixNM<double, 6, 6>* C) const;

    double m_E;              ///< Young modulus
    double m_poisson;        ///< Poisson ratio
    double m_A;              ///< creep coefficient
    double m_N;              ///< stress exponent
    double m_M;              ///< time/strain hardening exponent (M > -1)
    CreepLaw m_law;          ///< creep rate law
    double m_dt;             ///< configured fixed step duration
    double m_step_end_time;  ///< configured step end time
    bool m_use_end_time;     ///< true to derive dt from m_step_end_time - t_committed
};

/// @} chrono_fea

}  // end namespace fea
}  // end namespace chrono

#endif
