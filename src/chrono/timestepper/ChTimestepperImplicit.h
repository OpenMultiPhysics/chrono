// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2025 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: Radu Serban
// =============================================================================

#ifndef CH_TIMESTEPPER_IMPLICIT_H
#define CH_TIMESTEPPER_IMPLICIT_H

#include <array>

#include "chrono/timestepper/ChTimestepper.h"

namespace chrono {

/// @addtogroup chrono_timestepper
/// @{

/// Base class for implicit integrators.
/// Such integrators require solution of a nonlinear problem, solved using an iterative Newton process which requires
/// the solution of a linear system at each iteration. A full Newton method uses a current matrix (based on the system
/// Jacobian), updated and factorized at each iteration. Modified Newton methods use possibly out-of-date Jacobian
/// information; the Jacobian can be evaluated at the beginning of the step only, kept constant for the duration of the
/// entire simulation, or a Jacobian re-evaluation can be triggered automatically and adaptively, as necessary.
class ChApi ChTimestepperImplicit : public ChTimestepper {
  public:
    /// Newton Jacobian update strategies.
    enum class JacobianUpdate {
        EVERY_ITERATION,  ///< Full Newton: Jacobian updated at every iteration
        EVERY_STEP,       ///< Jacobian updated at every step
        NEVER,            ///< Jacobian never updated
        AUTOMATIC         ///< Automatic Jacobian update
    };

    virtual ~ChTimestepperImplicit() {}

    /// Set the max number of Newton iterations.
    void SetMaxIters(int iters) { max_iters = iters; }

    /// Set the relative tolerance.
    /// This tolerance is used in the Newton convergence test. See the documentation of each derived integrator class
    /// for the quantities it is applied to.
    void SetRelTolerance(double rel_tol) { reltol = rel_tol; }

    /// Set the absolute tolerances for states and Lagrange multipliers.
    /// These tolerances are used in the Newton convergence test. See the documentation of each derived integrator
    /// class for the quantities they are applied to.
    void SetAbsTolerances(double abs_tolS, double abs_tolL) {
        abstolS = abs_tolS;
        abstolL = abs_tolL;
    }

    /// Set the same absolute tolerance for states and Lagrange multipliers.
    /// See SetAbsTolerances(double, double).
    void SetAbsTolerances(double abs_tol) {
        abstolS = abs_tol;
        abstolL = abs_tol;
    }

    /// Set the strategy for Jacobian update (default: EVERY_STEP).
    void SetJacobianUpdateMethod(JacobianUpdate method);

    /// Get the max number of iterations using the Newton Raphson procedure.
    double GetMaxIters() const { return max_iters; }

    /// Get the current Jacobian update strategy.
    JacobianUpdate GetJacobianUpdateMethod() const { return jacobian_update_method; }

    /// Return Jacobian update method as a string.
    static std::string GetJacobianUpdateMethodAsString(JacobianUpdate jacobian_update);

    /// Return the number of Newton iterations over the last step.
    unsigned int GetNumStepIterations() const { return num_step_iters; }

    /// Return the number of calls to the solver's Setup function made during the last step.
    unsigned int GetNumStepSetupCalls() const { return num_step_setups; }

    /// Return the number of calls to the solver's Solve function made over the last step.
    unsigned int GetNumStepSolveCalls() const { return num_step_solves; }

    /// Get the last estimated convergence rate for the internal Newton solver.
    /// Note that an estimate can only be calculated after the 3rd iteration. For the first 2 iterations, the
    /// convergence rate estimate is set to 1.
    double GetEstimatedConvergenceRate() const { return convergence_rate; }

    /// Return the cumulative number of Newton iterations.
    unsigned int GetNumIterations() const { return num_iters; }

    /// Return the cumulative number of calls to the solver's Setup function.
    unsigned int GetNumSetupCalls() const { return num_setups; }

    /// Return the cumulative number of calls to the solver's Solve function.
    unsigned int GetNumSolveCalls() const { return num_solves; }

    /// Accept step after a non-converged Newton solve (default: true).
    /// If 'true', the solution at the end of a step is accepted as-is, even if the Newton nonlinear solve did not converge (even with an up-to-date Jacobian).
    /// If 'false', an exception is thrown if the Newton iterations do not converge after the allowed maximum number of iterations.
    void AcceptTerminatedStep(bool accept) { accept_terminated = accept; }

    /// Return the number of terminated Newton solves.
    /// These are Newton solves that were terminated after the maximum number of iterations, without achieving
    /// convergence. The Jacobian is either up-to-date or cannot be re-evaluated (because the Jacobian update strategy
    /// is set to JacobianUpdate::NEVER) and step size cannot be reduced (because step-size control is disabled).
    /// The nonlinear system solution is accepted as-is.
    unsigned int GetNumTerminated() const { return num_terminated; }

  public:
    // Functions for adaptive step size control

    /// Turn on/off the internal step size control.
    /// Default: true.
    void SetStepControl(bool enable) { step_control = enable; }

    /// Set the minimum step size.
    /// An exception is thrown if the internal step size decreases below this limit.
    /// Default: 1e-10.
    void SetMinStepSize(double step) { h_min = step; }

    /// Set the maximum allowable number of iterations for counting a step towards a stepsize increase.
    /// Default: 3.
    void SetMaxItersSuccess(int iters) { maxiters_success = iters; }

    /// Set the minimum number of (internal) steps that use at most maxiters_success
    /// before considering a stepsize increase.
    /// Default: 5.
    void SetRequiredSuccessfulSteps(int num_steps) { req_successful_steps = num_steps; }

    /// Set the multiplicative factor for a stepsize increase (must be larger than 1).
    /// Default: 2.
    void SetStepIncreaseFactor(double factor) { step_increase_factor = factor; }

    /// Set the multiplicative factor for a stepsize decrease (must be smaller than 1).
    /// Default: 0.5.
    void SetStepDecreaseFactor(double factor) { step_decrease_factor = factor; }

  public:
    /// Perform an integration step.
    /// This base class manages the Newton iteration counters and defers the integrator implementation to OnAdvance.
    virtual void Advance(double dt) override final;

    /// Save the step size control state (internal step size and number of successive successful steps).
    virtual void SaveInternalState(ChCheckpointWriter& writer) const override;

    /// Load the step size control state.
    virtual void LoadInternalState(ChCheckpointReader& reader) override;

  public:
    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override {
        // version number
        archive.VersionWrite(2);
        // serialize all member data:
        archive << CHNVP(max_iters);
        archive << CHNVP(reltol);
        archive << CHNVP(abstolS);
        archive << CHNVP(abstolL);
        archive << CHNVP(a_vel);
    }

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override {
        // version number
        int version = archive.VersionRead();
        // stream in all member data:
        archive >> CHNVP(max_iters);
        archive >> CHNVP(reltol);
        archive >> CHNVP(abstolS);
        archive >> CHNVP(abstolL);
        if (version >= 2)
            archive >> CHNVP(a_vel);
        else
            a_vel.resize(0);
    }

  protected:
    ChTimestepperImplicit();

    /// Implementation of integrator-specific time advance.
    /// This base class implementation provides support for an adaptive time-step, error-controlled integrator.
    /// A derived class using these features, must implement the functions . Otherwise, it must override OnAdvance.
    virtual void OnAdvance(double dt);

    /// Initialize integrator at beginning of a new step.
    /// Used only if no override of OnAdvance is provided.
    virtual void InitializeStep() {}

    /// Prepare integrator for attempting a new step.
    /// Used only if no override of OnAdvance is provided.
    virtual void PrepareStep() {}

    /// Calculate new state increment for a Newton iteration.
    /// Used only if no override of OnAdvance is provided.
    virtual void Increment() {}

    /// Reset step data for re-attempting step (with new Jacobian or reduced step size).
    /// Used only if no override of OnAdvance is provided.
    virtual void ResetStep() {}

    /// Accept attempted step (if Newton converged or was terminated).
    /// Used only if no override of OnAdvance is provided.
    virtual void AcceptStep() {}

    /// Finalize step and update solution at end of step.
    /// Used only if no override of OnAdvance is provided.
    virtual void FinalizeStep() {}

    /// Check convergence of Newton process.
    /// Used only if no override of OnAdvance is provided.
    bool CheckConvergence(int iteration);

    /// Return a description of the last convergence check (norms, tolerances, and failed tests).
    std::string GetConvergenceReport() const;

    /// Return a description of the residual test at the last convergence check.
    std::string GetResidualTestReport() const;

    /// Handle a Newton solve that did not converge within the maximum number of iterations.
    /// Throws an exception with the given report if terminated steps are not accepted; otherwise, counts the
    /// terminated solve and prints the report in verbose mode.
    void ProcessTerminatedSolve(const std::string& report);

    /// Calculate error weights based on the given state and tolerances.
    void CalcErrorWeights(const ChVectorDynamic<>& x, double rtol, double atol, ChVectorDynamic<>& ewt);

    /// Predict the new velocities for the Newton iteration of a step whose new positions are x_new = x0 + hx*v_new, with
    /// one linearized step about the extrapolated guess v_guess = v + a_vel*(T - T_start), x_guess = x0 + hx*v_guess,
    /// solved for the correction Dv = v_new - v_guess:
    ///    [ ca*M + cv*dF/dv + cx*dF/dx   Cq' ] [ Dv    ] = [ R + hv*f(x_guess, v_guess) - ca*M*v_guess ]
    ///    [ Cq                            0  ] [ -hv*l ]   [ -C(x0, T)/hx - Cq*v_guess                 ]
    /// where R is the known part of the right-hand side and the matrix factors are those of the Newton iteration, with
    /// cv = -hv and cx = -hv*hx. This is exact for linear systems, including first-order fields whose unknown is stored
    /// at the velocity level (e.g. temperature). Constraints without position-level residual (e.g. gearboxes, or shafts
    /// coupled to body rotations, which allow drifting) are thus enforced at the velocity level, Cq*v_new = 0, even if
    /// the velocities at the beginning of the step violate them; the Newton corrections then keep Cq*Dv = 0 for them.
    /// The multipliers l are stored in Dl_pred for initial-residual diagnostics and are not used as a warm start for the
    /// Newton multipliers. The last matrix factorization is reused, unless a solver setup is pending.
    void PredictVelocity(ChIntegrableIIorder* integrable,
                         const ChState& x0,
                         const ChStateDelta& v,
                         double T,
                         ChVectorDynamic<>& R,
                         double hv,
                         double hx,
                         double ca,
                         double cv,
                         double cx,
                         ChStateDelta& v_new);

    JacobianUpdate jacobian_update_method;  ///< Jacobian update strategy
    bool call_setup;                        ///< should the solver's Setup function be called?
    bool call_analyze;                      ///< should the solver's Setup analyze phase be called?
    bool jacobian_is_current;               ///< was the Jacobian evaluated at current Newton iteration?

    unsigned int max_iters;  ///< maximum number of iterations
    double reltol;           ///< relative tolerance
    double abstolS;          ///< absolute tolerance (states)
    double abstolL;          ///< absolute tolerance (Lagrange multipliers)

    unsigned int num_step_iters;   ///< number of iterations during last step
    unsigned int num_step_setups;  ///< number of calls to the solver Setup() function during last step
    unsigned int num_step_solves;  ///< number of calls to the solver Solve() function during last step

    unsigned int num_iters;   ///< current cumulative number of Newton iterations
    unsigned int num_setups;  ///< current cumulative number of Setup() calls
    unsigned int num_solves;  ///< current cumulative number of Solve() calls

    unsigned int num_terminated;  ///< number of terminated NEwton iterations

    double convergence_rate;  ///< estimated Newton rate of convergence

    ChStateDelta Ds;            ///< state update
    ChVectorDynamic<> Dl;       ///< Lagrange multiplier update
    ChVectorDynamic<> R;        ///< residual of nonlinear system (dynamics portion)
    ChVectorDynamic<> Qc;       ///< residual of nonlinear system (constraints portion)
    ChVectorDynamic<> a_vel;    ///< step-averaged velocity rate (Vnew - V)/dt from last accepted step
    ChVectorDynamic<> Dl_pred;  ///< scaled constraint multipliers hv*l from velocity prediction
    double R_pred_nrm;          ///< dynamics residual norm at prediction guess (< 0 when inactive)

    double Qc_scale;  ///< factor converting the constraint residual Qc to a position-level constraint violation

    double R_nrm;   ///< norm of the dynamics residual at the last convergence check
    double C_nrm;   ///< norm of the position-level constraint violation at the last convergence check
    double Ds_nrm;  ///< WRMS norm of the state update at the last convergence check
    double Dl_nrm;  ///< WRMS norm of the Lagrange multiplier update at the last convergence check

    std::array<double, 3> Ds_nrm_hist;  ///< last 3 update norms
    std::array<double, 3> Dl_nrm_hist;  ///< last 3 update norms

    ChVectorDynamic<> ewtS;  ///< vector of error weights (states)
    ChVectorDynamic<> ewtL;  ///< vector of error weights (Lagrange multipliers)

    bool accept_terminated;  ///< accept or reject steps after a non-converged Newton solve

    bool step_control;                  ///< step size control enabled?
    unsigned int maxiters_success;      ///< maximum number of NR iterations to declare a step successful
    unsigned int req_successful_steps;  ///< required number of successive successful steps for a stepsize increase
    double step_increase_factor;        ///< factor used in increasing stepsize (>1)
    double step_decrease_factor;        ///< factor used in decreasing stepsize (<1)
    double h_min;                       ///< minimum allowable stepsize
    double h;                           ///< internal stepsize
    unsigned int num_successful_steps;  ///< number of successful steps
};

/// Euler implicit for II order systems.
///
/// The Newton iteration stops when both the dynamics residual R and the constraint violation C satisfy
/// |R| < abstolS and |C| < abstolS (infinity norms), where
/// - R is the momentum-level residual dt*f + M*(v_old - v_new) + dt*Cq'*l;
/// - C is the constraint violation, at the position level. For constraints imposed at the velocity level, C is the
///   velocity violation multiplied by dt.
///
/// The test is skipped at the starting point of the iteration (v_new = v_old, l = 0), where R = dt*f measures the
/// forces rather than an error: every step takes at least one Newton correction.
///
/// The relative tolerance and the Lagrange multiplier tolerance are not used. If Newton does not converge within the
/// maximum number of iterations, the step is accepted, or an exception is thrown if AcceptTerminatedStep(false) was
/// called; in both cases, the norms at the last iteration are reported (in the exception message or in verbose mode).
class ChApi ChTimestepperEulerImplicit : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperEulerImplicit(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::EULER_IMPLICIT; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  protected:
    ChState Xnew;
    ChStateDelta Vnew;
};

/// Euler implicit for II order systems using the Anitescu/Stewart/Trinkle single-iteration method.
/// This is similar to an implicit Euler where one performs only the first Newton corrector iteration.
/// If using an underlying CCP complementarity solver, this is the typical Anitescu stabilized timestepper for DVIs.
class ChApi ChTimestepperEulerImplicitLinearized : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperEulerImplicitLinearized(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::EULER_IMPLICIT_LINEARIZED; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  protected:
    ChStateDelta Vold;
};

/// Euler implicit for II order systems, with projection.
/// This method uses a semi-implicit Euler scheme without constraint stabilization, followed by a projection. In other
/// words, a speed problem followed by a position problem that keeps constraint drifting 'closed' by using a projection.
/// If using an underlying CCP complementarity solver, this is the typical Tasora stabilized timestepper for DVIs.
class ChApi ChTimestepperEulerImplicitProjected : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperEulerImplicitProjected(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::EULER_IMPLICIT_PROJECTED; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  protected:
    ChStateDelta Vold;
};

/// Trapezoidal implicit for II order systems.
/// NOTE: this is a modified version of the trapezoidal for DAE: the original derivation would lead to a scheme that
/// produces oscillatory reactions in constraints, so this is a modified version that is first order in constraint
/// reactions. Use damped HHT or damped Newmark for more advanced options.
///
/// The Newton iteration stops when both the dynamics residual R and the constraint violation C satisfy
/// |R| < abstolS and |C| < abstolS (infinity norms), where
/// - R is the momentum-level residual M*(v_old - v_new) + dt/2*(f_old + f_new + Cq'*l_new);
/// - C is the constraint violation, at the position level. For constraints imposed at the velocity level, C is the
///   velocity violation multiplied by dt.
///
/// The test is skipped at the starting point of the iteration (v_new = v_old, l_new = 0), where
/// R = dt/2*(f_old + f_new) measures the forces rather than an error: every step takes at least one Newton correction.
///
/// The relative tolerance and the Lagrange multiplier tolerance are not used. If Newton does not converge within the
/// maximum number of iterations, the step is accepted, or an exception is thrown if AcceptTerminatedStep(false) was
/// called; in both cases, the norms at the last iteration are reported (in the exception message or in verbose mode).
class ChApi ChTimestepperTrapezoidal : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperTrapezoidal(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::TRAPEZOIDAL; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  protected:
    ChState Xnew;
    ChStateDelta Vnew;
    ChVectorDynamic<> Rold;
};

/// Trapezoidal implicit linearized for II order systems.
class ChApi ChTimestepperTrapezoidalLinearized : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperTrapezoidalLinearized(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::TRAPEZOIDAL_LINEARIZED; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  protected:
    ChState Xnew;
    ChStateDelta Vnew;
    ChVectorDynamic<> Rold;
};

/// Newmark constrained implicit for II order DAE systems.
///
/// The Newton iteration stops when both the dynamics residual R and the constraint violation C satisfy
/// |R| < abstolS and |C| < abstolS (infinity norms), where
/// - R is the force-level residual f + Cq'*l - M*a;
/// - C is the constraint violation, at the position level. For constraints imposed at the velocity level, C is the
///   velocity violation multiplied by (beta/gamma)*dt.
///
/// The test is skipped at the starting point of the iteration (a = 0, l = 0), where R = f measures the forces rather
/// than an error: every step takes at least one Newton correction.
///
/// The Lagrange multiplier tolerance is not used. The relative tolerance is used only with modified Newton (Jacobian not
/// updated at every iteration): the Jacobian is re-evaluated if the acceleration update, measured in the WRMS norm with
/// weights 1/(reltol*|a| + abstolS) (a: accelerations at the beginning of the step), is not below 1 and does not
/// decrease fast enough to drop below 1 within the remaining iterations. If Newton does not converge within the
/// maximum number of iterations, the step is accepted, or an exception is thrown if AcceptTerminatedStep(false) was
/// called; in both cases, the norms at the last iteration are reported (in the exception message or in verbose mode).
class ChApi ChTimestepperNewmark : public ChTimestepperIIorder, public ChTimestepperImplicit {
  public:
    ChTimestepperNewmark(ChIntegrableIIorder* intgr = nullptr);

    virtual Type GetType() const override { return Type::NEWMARK; }

    /// Return the associated integrable object.
    virtual ChIntegrable* GetIntegrable() const override { return integrable; }

    /// Set the numerical damping parameter gamma and the beta parameter.
    /// - gamma: in the [1/2, 1] interval.
    ///     gamma = 1/2, no numerical damping (with constraints, errors in the reactions are not damped and can drift)
    ///     gamma > 1/2, more damping
    /// - beta: in the [0, 1] interval.
    ///     beta = 1/4, gamma = 1/2 -> constant acceleration method
    ///     beta = 1/6, gamma = 1/2 -> linear acceleration method
    /// Method is second order accurate only for gamma = 1/2.
    void SetGammaBeta(double gamma_val, double beta_val);

    double GetGamma() const { return gamma; }

    double GetBeta() const { return beta; }

    /// Perform an integration step.
    virtual void OnAdvance(double dt) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive) override;

    /// Method to allow de-serialization of transient data from archives.
    virtual void ArchiveIn(ChArchiveIn& archive) override;

  private:
    double gamma;  ///< Newmark method parameter  0.5 <= gamma <= 1.0
    double beta;   ///< Newmark method parameter  0.0 <= beta  <= 1.0

    ChState Xnew;
    ChStateDelta Vnew;
    ChStateDelta Anew;
    ChVectorDynamic<> Lnew;
    ChVectorDynamic<> Rold;
};

/// @} chrono_timestepper

}  // end namespace chrono

#endif
