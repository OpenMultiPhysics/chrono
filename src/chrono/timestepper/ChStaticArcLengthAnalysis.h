// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================

#ifndef CHSTATICARCLENGTHANALYSIS_H
#define CHSTATICARCLENGTHANALYSIS_H

#include <memory>

#include "chrono/timestepper/ChStaticAnalysis.h"

namespace chrono {

/// Nonlinear static analysis with arc-length continuation (Riks / Crisfield).
/// Traces the equilibrium path of a system under external loads proportional to a load factor lambda,
/// <pre>
///   F(x, lambda) + Cq' L = 0,   C(x) = 0,
/// </pre>
/// also past limit points (snap-through) where load control fails. Each step advances by an arc length ds along the
/// path, with the constraint |Dx|^2 + psi^2 Dlambda^2 |F_ref|^2 = ds^2 on the step increments (cylindrical arc length
/// for psi = 0, the default). Each Newton iteration solves the tangent system twice with one factorization, for the
/// residual and for the reference load F_ref = dF/dlambda, and finds the load factor correction from the arc-length
/// constraint (the root closest in direction to the current increment). The direction of the predictor follows the
/// previous step, so that the path continues past limit points. The arc length adapts to the number of Newton
/// iterations of the previous step, and is halved and the step repeated when a step does not converge.
///
/// The loads are set by a callback (see LoadCallback) for any load factor. The analysis starts from the equilibrium at
/// load factor 0, found by Newton iterations from the current state, and stops at the first point of the path where the
/// load factor reaches the final load factor (the point is then corrected to exactly the final load factor), or after
/// the maximum number of steps. Run it with ChSystem::DoStaticAnalysis; the system needs a direct solver.
///
/// Reference: M.A. Crisfield, "A fast incremental/iterative solution procedure that handles snap-through",
/// Computers & Structures 13 (1981) 55-62.
class ChApi ChStaticArcLengthAnalysis : public ChStaticAnalysis {
  public:
    /// Callback interface to set the external loads for a given load factor and to follow the equilibrium path.
    class ChApi LoadCallback {
      public:
        virtual ~LoadCallback() {}

        /// Set the external loads for the given load factor, for example the reference loads (those at load factor 1)
        /// multiplied by it. The loads should be linear in the load factor: the derivative dF/dlambda used by the
        /// tangent system is evaluated as F(lambda + 1) - F(lambda).
        virtual void OnLoadScaling(double load_factor) = 0;

        /// Called at every converged point of the equilibrium path (step 0 is the start, at load factor 0), with the
        /// system in that state.
        virtual void OnStepConverged(double load_factor, int step, ChStaticArcLengthAnalysis* analysis) {}
    };

    ChStaticArcLengthAnalysis();
    ~ChStaticArcLengthAnalysis() {}

    /// Set the callback that applies the loads for a given load factor (required).
    void SetLoadCallback(std::shared_ptr<LoadCallback> callback) { m_callback = callback; }

    /// Enable/disable verbose output (default: false).
    void SetVerbose(bool verbose) { m_verbose = verbose; }

    /// Set the maximum number of steps along the path (default: 100).
    void SetMaxSteps(int max_steps) { m_max_steps = max_steps; }

    /// Set the final load factor (default: 1). The analysis ends at the first point of the path where the load factor
    /// reaches this value.
    void SetFinalLoadFactor(double load_factor) { m_final_load_factor = load_factor; }

    /// Set the load factor increment of the first step (default: 0.1), which sets the initial arc length.
    void SetInitialLoadFactorIncrement(double increment) { m_initial_increment = increment; }

    /// Set the bounds of the arc length, as multiples of the initial arc length (default: 1e-4 and 10).
    void SetArcLengthBounds(double min_ratio, double max_ratio);

    /// Set the weight psi of the load factor in the arc-length constraint (default: 0, cylindrical arc length).
    /// With psi = 1, the load term has the magnitude of the external force (spherical arc length).
    void SetLoadFactorWeight(double psi) { m_psi = psi; }

    /// Set the number of Newton iterations per step that the adaptive arc length aims at (default: 4).
    void SetDesiredIterations(int iterations) { m_desired_iters = iterations; }

    /// Set the maximum number of Newton iterations per step (default: 20).
    void SetMaxIterations(int max_iters) { m_max_iters = max_iters; }

    /// Set stopping criteria based on WRMS norm of correction and the specified relative and absolute tolerances.
    /// This is the default, with reltol = 1e-4, abstol = 1e-8. The Newton iteration is stopped if the WRMS norm of the
    /// correction of the state is less than 1 and the correction of the load factor is less than
    /// reltol * |lambda| + abstol.
    void SetCorrectionTolerance(double reltol, double abstol);

    /// Set stopping criteria based on norm of residual and the specified tolerance.
    /// The Newton iteration is stopped when the infinity norm of the residual is below the tolerance.
    void SetResidualTolerance(double tol);

    /// Get the load factor at the end of the analysis (the last converged point of the path).
    double GetLoadFactor() const { return m_load_factor; }

    /// Get the number of converged steps along the path.
    int GetNumSteps() const { return m_num_steps; }

    /// Return true if the analysis reached the final load factor.
    bool IsFinalLoadFactorReached() const { return m_final_reached; }

  private:
    /// Performs the static analysis, tracing the equilibrium path.
    virtual void StaticAnalysis() override;

    /// Scatter the state, apply the loads for the load factor and evaluate R = F + Cq'L and Qc = C; if Fref is not
    /// null, also Fref = F(lambda + 1) - F(lambda). The loads are left at the given load factor.
    void EvaluateResidual(const ChState& x, double lambda, ChVectorDynamic<>& R, ChVectorDynamic<>& Qc, ChVectorDynamic<>* Fref);

    /// Newton iterations at a fixed load factor, from x and L. Returns true if converged.
    bool SolveAtLoadFactor(ChState& x, double lambda);

    /// Stopping test of the Newton iterations on the residual.
    bool Converged(const ChVectorDynamic<>& R, const ChVectorDynamic<>& Qc) const;

    /// Stopping test of the Newton iterations on the correction from x_old to x_new and on the load factor correction.
    bool Converged(const ChState& x_old, const ChState& x_new, double lambda, double dlambda) const;

    std::shared_ptr<LoadCallback> m_callback;
    bool m_verbose;
    int m_max_steps;
    double m_final_load_factor;
    double m_initial_increment;
    double m_min_ratio;
    double m_max_ratio;
    double m_psi;
    int m_desired_iters;
    int m_max_iters;
    bool m_use_correction_test;
    double m_reltol;
    double m_abstol;

    double m_load_factor;
    int m_num_steps;
    bool m_final_reached;

    double m_T;
    ChStateDelta m_V;

    friend class ChSystem;
};

}  // end namespace chrono

#endif
