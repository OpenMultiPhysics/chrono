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

#ifndef CHLOADERHEATMOVINGSOURCE_H
#define CHLOADERHEATMOVINGSOURCE_H

#include <memory>
#include <vector>

#include "chrono/core/ChApiCE.h"
#include "chrono/core/ChVector3.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChFieldElement.h"
#include "chrono/physics/ChLoaderUVW.h"

namespace chrono {

class ChSystem;

namespace fea {

/// @addtogroup chrono_fea
/// @{

/// Moving 3D volumetric heat source loader for thermal and thermo-mechanical finite elements.
/// Integrates \int_V N_i q(x, t) dV over a volume element using Gauss quadrature at either
/// reference or current deformed world coordinates x(U, V, W).
///
/// Supports two analytical source distributions evaluated in an orthonormal local torch frame
/// (e_xi along travel tangent, e_eta lateral, e_zeta along torch up/normal):
/// - Goldak double-ellipsoid volumetric heat source (Goldak et al., 1984):
///     q_f(xi, eta, zeta) = (C * f_f * eta * P) / (pi * sqrt(pi) * a_f * b * c)
///                          * exp(-3*xi^2/a_f^2 - 3*eta^2/b^2 - 3*zeta^2/c^2)  for xi >= 0,
///     q_r(xi, eta, zeta) = (C * f_r * eta * P) / (pi * sqrt(pi) * a_r * b * c)
///                          * exp(-3*xi^2/a_r^2 - 3*eta^2/b^2 - 3*zeta^2/c^2)  for xi < 0,
///   where C = 6*sqrt(3) in half-space mode (source center on workpiece surface zeta = 0,
///   material occupying zeta <= 0, integrating over zeta <= 0 to eta*P when f_f + f_r = 2)
///   and C = 3*sqrt(3) in full-space mode (integrating over R^3 to eta*P).
/// - 3D Gaussian radial + exponential depth-decay volumetric heat source:
///     q(r, zeta) = (2 * eta * P) / (pi * r_0^2 * d_0) * exp(-2*r^2/r_0^2 + zeta/d_0)
///   for zeta <= 0 (0 for zeta > 0) in half-space mode (integral over zeta <= 0 equals eta*P),
///   or (eta * P) / (pi * r_0^2 * d_0) * exp(-2*r^2/r_0^2 - |zeta|/d_0) over R^3 in full-space mode.
///
/// The source trajectory and power can be prescribed either as a piecewise-linear sequence of
/// waypoints (t_k, pos_k, up_k, power_k) or updated directly per step via SetPose() and SetPower().
class ChApi ChLoaderHeatMovingSource : public ChLoaderUVWdistributed {
  public:
    /// Analytical heat source distribution model.
    enum class SourceType {
        GOLDAK,   ///< Goldak double-ellipsoid volumetric source (Goldak et al., 1984)
        GAUSSIAN  ///< 3D radial Gaussian with exponential Beer-Lambert depth decay
    };

    /// Piecewise-linear trajectory waypoint.
    struct Waypoint {
        double time = 0.0;
        ChVector3d pos = VNULL;
        ChVector3d up = VECT_Z;
        double power = 0.0;
    };

    /// Construct with an existing ChLoadableUVW wrapper (typically ChFieldElementLoadableVolume)
    /// and its associated volume element, plus optional temperature and displacement fields.
    ChLoaderHeatMovingSource(std::shared_ptr<ChLoadableUVW> mloadable,
                             std::shared_ptr<ChFieldElementVolume> element,
                             std::shared_ptr<ChFieldTemperature> temp_field = nullptr,
                             std::shared_ptr<ChFieldDisplacement3D> disp_field = nullptr);

    /// Convenience constructor wrapping element and temperature field into a ChFieldElementLoadableVolume.
    ChLoaderHeatMovingSource(std::shared_ptr<ChFieldElementVolume> element,
                             std::shared_ptr<ChFieldTemperature> temp_field,
                             std::shared_ptr<ChFieldDisplacement3D> disp_field = nullptr);

    virtual ~ChLoaderHeatMovingSource() {}

    /// Evaluate the volumetric heat source [W/m^3] at parametric element coordinates (U, V, W).
    virtual void ComputeF(double U, double V, double W, ChVectorDynamic<>& F, ChVectorDynamic<>* state_x, ChVectorDynamic<>* state_w) override;

    // -------------------------------------------------------------------------
    // Source distribution parameters
    // -------------------------------------------------------------------------

    /// Configure as a Goldak double-ellipsoid volumetric heat source (Goldak et al., 1984).
    /// Parameters a_f, a_r, b, c [m] are positive semi-axes; f_f, f_r >= 0 are front/rear energy
    /// distribution fractions (typically f_f + f_r = 2).
    void SetGoldak(double a_f, double a_r, double b, double c, double f_f = 0.6, double f_r = 1.4, double efficiency = 1.0, bool half_space = true);

    /// Configure as a Goldak double-ellipsoid source with C0 continuity across xi = 0:
    /// f_f = 2*a_f/(a_f + a_r), f_r = 2*a_r/(a_f + a_r).
    void SetGoldakContinuous(double a_f, double a_r, double b, double c, double efficiency = 1.0, bool half_space = true);

    /// Configure as a 3D Gaussian radial + exponential depth-decay heat source.
    /// r0 [m] is the 1/e^2 radial Gaussian beam radius and d0 [m] is the exponential penetration depth.
    void SetGaussian(double r0, double d0, double efficiency = 1.0, bool half_space = true);

    SourceType GetSourceType() const { return m_type; }

    void SetEfficiency(double efficiency);
    double GetEfficiency() const { return m_efficiency; }

    /// Set whether normalization assumes half-space zeta <= 0 (true) or full space R^3 (false).
    void SetHalfSpace(bool half_space) { m_half_space = half_space; }
    bool IsHalfSpace() const { return m_half_space; }

    // -------------------------------------------------------------------------
    // Path, pose, power, and time control
    // -------------------------------------------------------------------------

    /// Set a piecewise-linear 3D trajectory of waypoints (t_k, pos_k, up_k, power_k) and enable path mode.
    /// Waypoints are stable-sorted by time; duplicate timestamps represent step changes (e.g. arc-loss).
    void SetPath(const std::vector<Waypoint>& waypoints);

    /// Append a waypoint to the trajectory and enable path mode.
    void AddWaypoint(double time, const ChVector3d& pos, const ChVector3d& up, double power);

    /// Clear all trajectory waypoints and switch to explicit pose/power mode.
    void ClearPath();

    const std::vector<Waypoint>& GetWaypoints() const { return m_waypoints; }
    bool UsingPath() const { return m_use_path && !m_waypoints.empty(); }

    /// Explicitly set the instantaneous torch pose (origin, travel tangent, up/normal) and switch to
    /// explicit pose/power mode for step-by-step external coupling.
    void SetPose(const ChVector3d& pos, const ChVector3d& tangent, const ChVector3d& up = VECT_Z);

    /// Set the explicit instantaneous source power [W] (used in explicit pose mode).
    void SetPower(double power) { m_power = power; }
    double GetPower() const { return m_power; }

    /// Scale multiplier applied to the instantaneous power in both path and explicit modes (default: 1.0).
    void SetPowerScale(double scale) { m_power_scale = scale; }
    double GetPowerScale() const { return m_power_scale; }

    /// Explicitly set the evaluation time [s]. Overrides automatic field/system time until UseAutomaticTime() is called.
    void SetTime(double time);

    /// Return the active evaluation time [s] (explicit time if set, else attached temperature field or system time).
    double GetTime() const;

    /// Revert to automatic time lookup from the attached temperature field or ChSystem.
    void UseAutomaticTime() { m_use_explicit_time = false; }

    /// Optionally attach a ChSystem for automatic time lookup when no explicit time or temperature field is set.
    void SetSystem(ChSystem* system) { m_system = system; }

    /// Set/get the wrapped volume element used to interpolate Gauss-point world coordinates.
    void SetElement(std::shared_ptr<ChFieldElementVolume> element) { m_element = element; }
    std::shared_ptr<ChFieldElementVolume> GetElement() const { return m_element; }

    /// Set optional temperature field (used for automatic time) and displacement field (for deformed coordinates).
    void SetTemperatureField(std::shared_ptr<ChFieldTemperature> temp_field) { m_temp_field = temp_field; }
    void SetDisplacementField(std::shared_ptr<ChFieldDisplacement3D> disp_field) { m_disp_field = disp_field; }

    // -------------------------------------------------------------------------
    // Evaluation helpers
    // -------------------------------------------------------------------------

    /// Evaluate the source origin, orthonormal local frame (e_xi, e_eta, e_zeta), and power at a given time [s].
    void EvaluateSourceState(double time, ChVector3d& pos, ChVector3d& e_xi, ChVector3d& e_eta, ChVector3d& e_zeta, double& power) const;

    /// Evaluate the volumetric heat source [W/m^3] at an arbitrary world position and time [s].
    double EvaluateHeatFlux(const ChVector3d& world_pos, double time) const;

    /// Evaluate the volumetric heat source [W/m^3] at an arbitrary world position at GetTime().
    double EvaluateHeatFlux(const ChVector3d& world_pos) const { return EvaluateHeatFlux(world_pos, GetTime()); }

    // -------------------------------------------------------------------------
    // Quadrature settings
    // -------------------------------------------------------------------------

    void SetIntegrationPoints(int val);
    void SetIntegrationPoints(int nu, int nv, int nw);
    virtual int GetIntegrationPointsU() override { return m_int_u; }
    virtual int GetIntegrationPointsV() override { return m_int_v; }
    virtual int GetIntegrationPointsW() override { return m_int_w; }

  private:
    std::shared_ptr<ChFieldElementVolume> m_element;
    std::shared_ptr<ChFieldTemperature> m_temp_field;
    std::shared_ptr<ChFieldDisplacement3D> m_disp_field;
    ChSystem* m_system = nullptr;

    SourceType m_type = SourceType::GOLDAK;
    bool m_half_space = true;
    double m_efficiency = 1.0;

    // Goldak parameters
    double m_a_f = 0.005;
    double m_a_r = 0.010;
    double m_b = 0.005;
    double m_c = 0.005;
    double m_f_f = 0.6;
    double m_f_r = 1.4;

    // Gaussian parameters
    double m_r0 = 0.005;
    double m_d0 = 0.005;

    // Explicit pose / power / time
    ChVector3d m_pos = VNULL;
    ChVector3d m_tangent = VECT_X;
    ChVector3d m_up = VECT_Z;
    double m_power = 0.0;
    double m_power_scale = 1.0;
    double m_time = 0.0;
    bool m_use_explicit_time = false;

    // Piecewise-linear trajectory
    bool m_use_path = false;
    std::vector<Waypoint> m_waypoints;

    // Quadrature points
    int m_int_u = 3;
    int m_int_v = 3;
    int m_int_w = 3;
};

/// @} chrono_fea

}  // end namespace fea
}  // end namespace chrono

#endif
