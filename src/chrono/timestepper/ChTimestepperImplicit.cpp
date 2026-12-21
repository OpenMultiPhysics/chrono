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

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/input_output/ChCheckpointBlock.h"

using std::cout;
using std::cerr;
using std::endl;

namespace chrono {

// -----------------------------------------------------------------------------

// Check whether a Newton iteration with an out-of-date Jacobian (modified Newton) can pass its convergence test within
// the remaining iterations. With a fixed matrix the iteration converges linearly, with a rate that grows with the
// change of the Jacobian since its evaluation (e.g., a stiff force that varies strongly within the step, such as
// radiation ~ T^4), and diverges if the rate exceeds 1. Given the current value 'nrm' of the quantity tested for
// convergence and the rate estimated from the last two iterations, its value after 'num_iters' further iterations is
// estimated as nrm*rate^num_iters and compared with the tolerance 'tol' of the convergence test.
static bool NewtonRateSufficient(double nrm, double rate, unsigned int num_iters, double tol) {
    if (nrm < tol)
        return true;
    if (!(rate < 1))
        return false;
    return nrm * std::pow(rate, num_iters) < tol;
}

CH_UPCASTING(ChTimestepperImplicit, ChTimestepper)

ChTimestepperImplicit::ChTimestepperImplicit()
    : jacobian_update_method(JacobianUpdate::EVERY_STEP),
      call_setup(true),
      call_analyze(true),
      jacobian_is_current(false),
      max_iters(6),
      reltol(1e-4),
      abstolS(1e-10),
      abstolL(1e-10),
      convergence_rate(0),
      Qc_scale(1),
      R_nrm(0),
      C_nrm(0),
      Ds_nrm(0),
      Dl_nrm(0),
      R_pred_nrm(-1),
      accept_terminated(true),
      step_control(true),
      maxiters_success(3),
      req_successful_steps(5),
      step_increase_factor(2),
      step_decrease_factor(0.5),
      h_min(1e-10),
      h(1e6),
      num_successful_steps(0),
      num_step_iters(0),
      num_step_setups(0),
      num_step_solves(0),
      num_iters(0),
      num_setups(0),
      num_solves(0),
      num_terminated(0) {}

void ChTimestepperImplicit::SetJacobianUpdateMethod(JacobianUpdate method) {
    // If switching to JacobianUpdate::NEVER from a different strategy, force a call to Setup(),
    // including the analyze phase
    if (method == JacobianUpdate::NEVER && jacobian_update_method != JacobianUpdate::NEVER) {
        call_setup = true;
        call_analyze = true;
    }

    jacobian_update_method = method;
}

void ChTimestepperImplicit::SaveInternalState(ChCheckpointWriter& writer) const {
    ChTimestepper::SaveInternalState(writer);

    writer.Write(h);
    writer.Write(num_successful_steps);
    writer.Write(a_vel);
    writer.Write(T);
}

void ChTimestepperImplicit::LoadInternalState(ChCheckpointReader& reader) {
    ChTimestepper::LoadInternalState(reader);

    reader.Read(h);
    reader.Read(num_successful_steps);
    if (!reader.IsAtEnd())
        reader.Read(a_vel);
    else
        a_vel.resize(0);
    if (!reader.IsAtEnd())
        reader.Read(T);
}

void ChTimestepperImplicit::Advance(double dt) {
    // Initialize step counters
    num_step_iters = 0;
    num_step_setups = 0;
    num_step_solves = 0;

    // If the integrable object was modified, or if the active variable or constraint count changed
    // (for example when a link is enabled or disabled via SetDisabled), force a call to the solver's
    // Setup including the analyze phase so a cached factorization of the previous dimension is never reused.
    // Otherwise, keep any pending request for an analyze phase (e.g., at the first step). Integrators
    // clear the request after their first call to the solver's Setup.
    const auto nv_cur = static_cast<Eigen::Index>(GetIntegrable()->GetNumCoordsVelLevel());
    const auto nc_cur = static_cast<Eigen::Index>(GetIntegrable()->GetNumConstraints());
    if (GetIntegrable()->StateModified() || R.size() != nv_cur || Qc.size() != nc_cur) {
        call_setup = true;
        call_analyze = true;
        if (verbose)
            cout << "  Force full Setup" << endl;
    }

    // Call the integrator-specific advance method
    try {
        OnAdvance(dt);
    } catch (const std::exception&) {
        throw;
    }

    // Update cumulative counters
    num_iters += num_step_iters;
    num_setups += num_step_setups;
    num_solves += num_step_solves;
}

// Time advance for an implicit integrator with support for adaptive, error controlled time step.
// Monitor flags controlling whether or not the Jacobian must be updated.
// If using JacobianUpdate::EVERY_ITERATION, a matrix update occurs:
//   - at every iteration
// If using JacobianUpdate::EVERY_STEP, a matrix update occurs:
//   - at the beginning of a step
//   - on a step size decrease
//   - if the Newton iteration does not converge with an out-of-date matrix
//   - if the convergence rate with the out-of-date matrix is too slow to converge within the remaining iterations
// If using JacobianUpdate::NEVER, a matrix update occurs:
//   - only at the beginning of the very first step
// If using JacobianUpdate::AUTOMATIC, a matrix update occurs:
//   - on a convergence failure with out of date Jacobian
//   - if the convergence rate with the out-of-date matrix is too slow to converge within the remaining iterations
//
void ChTimestepperImplicit::OnAdvance(double dt) {
    // On entry, call_setup is true only:
    // - at the first iteration on the first step
    // - after a call to SetJacobianUpdateMethod(JacobianUpdate::NEVER)
    // - if the integrable object was modified (see Advance)

    // Let the concrete integrator initialize step
    InitializeStep();

    // Set time at step end
    // Solution will be advanced to tfinal, possibly taking multiple steps
    double tfinal = T + dt;

    // If we had a streak of successful steps, consider a stepsize increase.
    // Note that we never attempt a step larger than the specified dt value.
    // If step size control is disabled, always use h = dt.
    const double h_prev = h;
    if (!step_control) {
        h = dt;
        num_successful_steps = 0;
    } else if (num_successful_steps >= req_successful_steps) {
        double new_h = std::min(h * step_increase_factor, dt);
        if (new_h > h + h_min) {
            h = new_h;
            num_successful_steps = 0;
            if (verbose)
                cout << "  Increase stepsize to " << h << endl;
        } else if (dt < h) {
            h = dt;
        }
    } else {
        h = std::min(h, dt);
    }

    auto step_size_changed = [](double h1, double h2) { return std::abs(h1 - h2) > 1e-12 * std::max(std::abs(h1), std::abs(h2)); };

    // Changing the step size invalidates the cached Newton matrix (which scales dF/dv and dF/dx by powers of h).
    if (step_size_changed(h, h_prev) && jacobian_update_method != JacobianUpdate::NEVER)
        call_setup = true;

    double h_adapt = h;
    bool force_full_newton = false;
    bool solve_failed = false;
    bool solve_used_setup = false;

    // Loop until reaching final time
    while (true) {
        if (step_control) {
            const double h_rem = tfinal - T;
            const double eps_snap = std::min(h_min, 1e-6);
            double h_target = h_adapt;
            if (h_rem <= h_adapt) {
                if (h_adapt - h_rem >= eps_snap || h_adapt - h_rem > 64.0 * std::numeric_limits<double>::epsilon() * std::max(std::abs(tfinal), h_adapt))
                    h_target = h_rem;
            } else if (h_rem < 1.5 * h_adapt && 0.5 * h_rem >= h_min && h_rem - h_adapt > eps_snap) {
                h_target = 0.5 * h_rem;
            }
            if (h_target != h) {
                if (step_size_changed(h_target, h) && jacobian_update_method != JacobianUpdate::NEVER)
                    call_setup = true;
                h = h_target;
            }
        }

        // With a Jacobian update at every step (or iteration), set up the matrix already for the prediction of the new
        // state, so that no factorization of an earlier step (possibly of a different problem structure, if the system
        // was changed without being flagged as modified) is used. The first Newton iteration then reuses it.
        if (force_full_newton || jacobian_update_method == JacobianUpdate::EVERY_STEP || jacobian_update_method == JacobianUpdate::EVERY_ITERATION)
            call_setup = true;

        unsigned int num_setups_before = num_step_setups;
        PrepareStep();

        // Perform Newton iterations to solve for state at T+h
        Ds_nrm_hist.fill(0.0);
        Dl_nrm_hist.fill(0.0);
        bool converged = false;
        solve_failed = false;
        solve_used_setup = false;
        jacobian_is_current = (num_step_setups > num_setups_before) && !call_setup;  // set up for the prediction

        double R_scale = 1.0;
        double C_scale = 1.0;
        double Ds_scale = 1.0;

        unsigned int iteration;
        for (iteration = 0; iteration < max_iters; iteration++) {
            // Check if a Jacobian update is required
            if (jacobian_update_method == JacobianUpdate::EVERY_STEP && iteration == 0 && !jacobian_is_current)
                call_setup = true;
            if (force_full_newton || jacobian_update_method == JacobianUpdate::EVERY_ITERATION)
                call_setup = true;

            if (verbose && call_setup)
                cout << "  Call Setup" << endl;

            Ds_nrm = 0.0;
            Dl_nrm = 0.0;

            // Solve linear system and increment state
            Increment();

            // Increment iteration and setup counters
            solve_used_setup = call_setup;
            num_step_iters++;
            if (solve_used_setup)
                num_step_setups++;

            if (!Ds.allFinite() || !Dl.allFinite() || !std::isfinite(Ds_nrm)) {
                if (jacobian_update_method != JacobianUpdate::NEVER)
                    call_setup = true;
                solve_failed = true;
                break;
            }

            // If the Jacobian was updated at this iteration, mark it as up-to-date.
            // The sparsity pattern does not change during a step, so further Setup calls need no analyze phase.
            if (solve_used_setup) {
                jacobian_is_current = true;
                call_analyze = false;
            }

            num_step_solves++;

            // Set call_setup to 'false' (for JacobianUpdate::NEVER)
            call_setup = false;

            // Check convergence
            bool pass = CheckConvergence(iteration);
            if (pass) {
                converged = true;
                break;
            }

            if (!std::isfinite(R_nrm) || !std::isfinite(C_nrm) || !std::isfinite(Ds_nrm) || !std::isfinite(Dl_nrm)) {
                break;
            }

            if (iteration == 0) {
                R_scale = std::max(R_nrm, 1.0);
                C_scale = std::max(C_nrm, 1.0);
                Ds_scale = std::max(Ds_nrm_hist[0], 1.0);
            } else if (!force_full_newton && jacobian_update_method != JacobianUpdate::EVERY_ITERATION && jacobian_update_method != JacobianUpdate::NEVER) {
                // Abort modified Newton immediately on rapid divergence so a clean full-Newton retry can run
                // from (X, V, T) before iterates grow toward floating-point overflow.
                if (R_nrm > 100.0 * R_scale || C_nrm > 100.0 * C_scale || Ds_nrm_hist[iteration % 3] > 100.0 * Ds_scale) {
                    break;
                }
            }

            // With an out-of-date Jacobian, re-evaluate it at the next iteration if the updates do not decrease fast
            // enough to pass the update test (|Ds|_WRMS < 1) within the remaining iterations
            if (!force_full_newton && jacobian_update_method != JacobianUpdate::EVERY_ITERATION && jacobian_update_method != JacobianUpdate::NEVER && iteration > 0) {
                const double Ds_prev = Ds_nrm_hist[(iteration - 1) % 3];
                const double rate = (Ds_prev > 0.0) ? (Ds_nrm_hist[iteration % 3] / Ds_prev) : 1.0;
                const unsigned int lookahead = std::min(max_iters - 1 - iteration, 4u);
                if (!NewtonRateSufficient(Ds_nrm, rate, lookahead, 1.0))
                    call_setup = true;
            }
        }

        if (converged) {
            // ------ Newton converged

            // if the number of iterations was low enough, increase the count of successive successful steps
            // (for possible step increase)
            if (iteration < maxiters_success)
                num_successful_steps++;
            else
                num_successful_steps = 0;

            if (verbose) {
                cout << "  Newton converged in " << iteration + 1 << " iterations.";
                cout << "   Number successful steps: " << num_successful_steps;
                cout << "   T = " << T + h << "  h = " << h << endl;
            }

            // advance time (clamp to tfinal if close enough)
            T += h;
            if (std::abs(T - tfinal) < std::min(h_min, 1e-6)) {
                T = tfinal;
            }

            // accept step
            AcceptStep();
            force_full_newton = false;

        } else if (!force_full_newton && jacobian_update_method != JacobianUpdate::EVERY_ITERATION && jacobian_update_method != JacobianUpdate::NEVER &&
                   !(solve_failed && iteration == 0 && solve_used_setup)) {
            // ------ Modified Newton did not converge; re-attempt cleanly from (X, V, T) with full Newton

            // reset the count of successive successful steps
            num_successful_steps = 0;

            // re-attempt step with full Newton
            if (verbose)
                cout << "  Re-attempt step with full Newton." << endl;

            force_full_newton = true;
            call_setup = true;

        } else if (step_control) {
            // ------ Newton did not converge,
            //        but we can reduce stepsize

            // reset the count of successive successful steps
            num_successful_steps = 0;

            // decrease stepsize
            h *= step_decrease_factor;
            h_adapt = h;

            // re-attempt step with smaller step-size
            if (verbose) {
                cout << "  Last Newton iteration: " << GetConvergenceReport() << endl;
                cout << "  Reduce stepsize to " << h << endl;
            }

            // bail out if stepsize reaches minimum allowable
            if (h < h_min) {
                std::string report = GetConvergenceReport();
                cerr << "  [ERROR] Integrator at minimum stepsize. Exiting." << endl;
                cerr << "  Last Newton iteration: " << report << endl;
                throw std::runtime_error("Reached minimum allowable step size (" + report + ").");
            }

            force_full_newton = false;
            call_setup = true;

        } else {
            // ------ Newton did not converge,
            //        Jacobian is current or we are not allowed to update it, and we do not control stepsize

            if (!accept_terminated) {
                std::string report = GetConvergenceReport();
                cerr << "  [ERROR] Newton did not converge with up-to-date or non-modifiable Jacobian. Exiting."
                     << endl;
                cerr << "  Last Newton iteration: " << report << endl;
                throw std::runtime_error("Newton did not converge with up-to-date Jacobian (" + report + ").");
            }

            // reset the count of successive successful steps
            num_successful_steps = 0;

            // accept solution as-is and complete step
            if (verbose) {
                cout << "  Newton terminated; advance T = " << T + h << endl;
                cout << "  Last Newton iteration: " << GetConvergenceReport() << endl;
            }

            num_terminated++;

            // advance time (clamp to tfinal if close enough)
            T += h;
            if (std::abs(T - tfinal) < std::min(h_min, 1e-6)) {
                T = tfinal;
            }

            // accept step
            AcceptStep();
            force_full_newton = false;
        }

        // If successfully reaching end of step (this can only happen if Newton converged or was terminated),
        // break out of loop
        if (T >= tfinal)
            break;

        // Reset step and go back in the loop
        ResetStep();
    }

    FinalizeStep();

    // Reset call_setup to false, in case it is modified from outside the integrator,
    // unless a linear solver failure left a setup pending for the next step.
    if (!(solve_failed && (jacobian_update_method != JacobianUpdate::NEVER || solve_used_setup)))
        call_setup = false;

    // Restore the adaptive step size if the final substep was clamped/split to land on tfinal, and mark the Jacobian
    // stale for the next Advance() call if the step size changes back.
    if (h != h_adapt) {
        if (step_size_changed(h_adapt, h) && jacobian_update_method != JacobianUpdate::NEVER)
            call_setup = true;
        h = h_adapt;
    }
}

// Check convergence of Newton process.
bool ChTimestepperImplicit::CheckConvergence(int it) {
    bool pass = false;

    // Declare convergence when either
    // - the dynamics residual and the position-level constraint violation are below the state absolute tolerance:
    //      |R|_2 < abstolS  and  |C|_2 < abstolS
    // - or the WRMS norms of the state and multiplier updates are less than 1 (relative + absolute tolerance test):
    //      |Ds|_WRMS < 1  and  |Dl|_WRMS < 1
    R_nrm = R.norm();
    C_nrm = Qc_scale * Qc.norm();
    Ds_nrm = Ds.wrmsNorm(ewtS);
    Dl_nrm = Dl.wrmsNorm(ewtL);

    // Estimate convergence rate
    Ds_nrm_hist[it % 3] = Ds.norm();
    Dl_nrm_hist[it % 3] = Dl.norm();
    if (it < 2)
        convergence_rate = 1;
    else {
        double r21 = Ds_nrm_hist[it % 3] / Ds_nrm_hist[(it - 1) % 3];
        double r10 = Ds_nrm_hist[(it - 1) % 3] / Ds_nrm_hist[(it - 2) % 3];
        convergence_rate = std::log(r21) / std::log(r10);
    }

    if (verbose) {
        cout << "  Newton iteration: " << it;
        cout << "  |R| = " << R_nrm << "  |C| = " << C_nrm << "  |Ds| = " << Ds_nrm << "  |Dl| = " << Dl_nrm;
        if (it >= 2)
            cout << "  Conv. rate = " << convergence_rate;
        cout << endl;
    }

    if ((R_nrm < abstolS && C_nrm < abstolS) || (Ds_nrm < 1 && Dl_nrm < 1))
        pass = true;

    return pass;
}

std::string ChTimestepperImplicit::GetResidualTestReport() const {
    std::ostringstream report;
    report << "residual test: |R| = " << R_nrm << (R_nrm < abstolS ? " < " : " >= ") << abstolS;
    report << ", |C| = " << C_nrm << (C_nrm < abstolS ? " < " : " >= ") << abstolS;
    return report.str();
}

std::string ChTimestepperImplicit::GetConvergenceReport() const {
    std::ostringstream report;
    report << GetResidualTestReport();
    report << "; update test: |Ds|_WRMS = " << Ds_nrm << (Ds_nrm < 1 ? " < 1" : " >= 1");
    report << ", |Dl|_WRMS = " << Dl_nrm << (Dl_nrm < 1 ? " < 1" : " >= 1");
    return report.str();
}

void ChTimestepperImplicit::ProcessTerminatedSolve(const std::string& report) {
    if (!accept_terminated) {
        cerr << "  [ERROR] Newton did not converge. Exiting." << endl;
        cerr << "  Last Newton iteration: " << report << endl;
        throw std::runtime_error("Newton did not converge (" + report + ").");
    }

    num_terminated++;

    if (verbose)
        cout << "  Newton terminated; last Newton iteration: " << report << endl;
}

// Calculate the error weight vector corresponding to the specified solution vector x,
// using the given relative and absolute tolerances
void ChTimestepperImplicit::CalcErrorWeights(const ChVectorDynamic<>& x,
                                             double rtol,
                                             double atol,
                                             ChVectorDynamic<>& ewt) {
    ewt = (rtol * x.cwiseAbs() + atol).cwiseInverse();
}

// Linearizing ca*M*v_new - hv*f(x0 + hx*v_new, v_new) = R + hv*Cq'*l and C(x0 + hx*v_new, T) = 0 about the
// extrapolated guess v_guess = v + a_vel*(T - T_start), x_guess = x0 + hx*v_guess gives a linear system for the
// correction Dv = v_new - v_guess:
//    [ ca*M + cv*dF/dv + cx*dF/dx   Cq' ] [ Dv    ] = [ R + hv*f(x_guess, v_guess) - ca*M*v_guess ]
//    [ Cq                            0  ] [ -hv*l ]   [ -C(x0, T)/hx - Cq*v_guess                 ]
// with cv = -hv and cx = -hv*hx (all callers). Evaluating the forces and Jacobians at the same guess state (x_guess,
// v_guess) ensures elements that cache data in their force evaluation (e.g. ChElementShellANCF_3423,
// ChElementShellReissner4) build consistent matrices without an extra dummy solve, and keeps the prediction exact for
// linear systems, including first-order fields whose unknown is stored at the velocity level (e.g. temperature). Using
// the step-averaged velocity rate a_vel = (Vnew - V)/dt from the last accepted step avoids end-of-step acceleration
// overshoots (e.g. in HHT on stiff problems) while keeping (x_guess, v_guess) consistent for rotating meshes so that a
// modified Newton iteration reusing the factorization does not see spurious velocity-dependent stiffness terms. The
// predicted multipliers are stored in Dl_pred for initial-residual diagnostics and are not used as a Newton warm start,
// since the Newton matrix omits the geometric stiffness of the constraints d(Cq'*l)/dq.
void ChTimestepperImplicit::PredictVelocity(ChIntegrableIIorder* integrable,
                                            const ChState& x0,
                                            const ChStateDelta& v,
                                            double T,
                                            ChVectorDynamic<>& R,
                                            double hv,
                                            double hx,
                                            double ca,
                                            double cv,
                                            double cx,
                                            ChStateDelta& v_new) {
    // Obtain T_start (the beginning of the current step, currently held by the integrable).
    ChState x_start(x0.size(), integrable);
    ChStateDelta v_start(v.size(), integrable);
    double T_start = T;
    integrable->StateGather(x_start, v_start, T_start);

    // Evaluate position/time constraints at (x0, v, T) before moving the system to the guess state.
    const unsigned int nc = integrable->GetNumConstraints();
    ChVectorDynamic<> Qc_pred = ChVectorDynamic<>::Zero(nc);
    if (nc > 0) {
        integrable->StateScatter(x0, v, T, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        integrable->LoadConstraint_C(Qc_pred, 1.0 / hx, 0.0, Qc_do_clamp, Qc_clamping);
    }

    ChStateDelta v_guess(v);
    if (a_vel.size() == v.size())
        v_guess += a_vel * (T - T_start);
    ChState x_guess(x0.size(), integrable);
    integrable->StateIncrementX(x_guess, x0, v_guess * hx);
    integrable->StateScatter(x_guess, v_guess, T, UpdateFlags::UPDATE_ALL_NO_VISUAL);

    // LoadResidual_F evaluates forces at (x_guess, v_guess) before StateSolveCorrection loads the Jacobians.
    integrable->LoadResidual_F(R, hv);
    integrable->LoadResidual_Mv(R, v_guess, -ca);
    // LoadConstraint_Cqv loads the constraint Jacobians at the guess. Like the Jacobians loaded by a solver setup, they
    // are used for the residual term Cq'*l of the Newton iterations that follow, until the next setup.
    if (nc > 0)
        integrable->LoadConstraint_Cqv(Qc_pred, v_guess, 1.0);

    ChStateDelta Dv(v.size(), integrable);
    Dv.setZero(v.size(), integrable);
    Dl_pred = ChVectorDynamic<>::Zero(nc);
    bool success = integrable->StateSolveCorrection(  //
        Dv, Dl_pred, R, Qc_pred,                      //
        ca, cv, cx,                                   // factors for M, dF/dv, dF/dx
        x_guess, v_guess, T,                          // not used here (scatter = false)
        false,                                        // do not scatter
        UpdateFlags::UPDATE_ALL_NO_VISUAL,            // no need for full update, since no scatter
        call_setup,                                   // set up the matrix if requested
        call_analyze                                  // analyze sparsity if requested
    );
    ChStateDelta v_try = v_guess + Dv;
    const bool ok = success && Dv.allFinite() && Dl_pred.allFinite() && v_try.allFinite();
    if (call_setup) {
        if (ok) {
            call_setup = false;
            call_analyze = false;
        }
        num_step_setups++;
    }
    if (ok) {
        num_step_solves++;
        v_new = v_try;
    } else {
        v_new = v_guess;
        if (!v_new.allFinite())
            v_new = v;
    }
}

std::string ChTimestepperImplicit::GetJacobianUpdateMethodAsString(JacobianUpdate jacobian_update) {
    switch (jacobian_update) {
        case JacobianUpdate::EVERY_ITERATION:
            return "EVERY_ITERATION";
        case JacobianUpdate::EVERY_STEP:
            return "EVERY_STEP";
        case JacobianUpdate::NEVER:
            return "NEVER";
        case JacobianUpdate::AUTOMATIC:
            return "AUTOMATIC";
    }
    return "unknown";
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperEulerImplicit)
CH_UPCASTING(ChTimestepperEulerImplicit, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperEulerImplicit, ChTimestepperImplicit)

ChTimestepperEulerImplicit::ChTimestepperEulerImplicit(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {}

void ChTimestepperEulerImplicit::OnAdvance(double dt) {
    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    const unsigned int nv = integrable->GetNumCoordsVelLevel();
    const unsigned int nc = integrable->GetNumConstraints();
    Ds.setZero(nv, integrable);
    Dl.setZero(nc);
    Xnew.setZero(integrable->GetNumCoordsPosLevel(), integrable);
    Vnew.setZero(nv, integrable);
    R.setZero(nv);
    Qc.setZero(nc);
    L.setZero(nc);
    Ds_nrm = 0.0;
    Dl_nrm = 0.0;

    integrable->StateGather(X, V, T);  // state <- system

    // Anchor WRMS weights and physical residual scale at step-start (X, V, T) so an unconverged
    // iterate cannot inflate tolerances or mask large unbalanced residuals under default reltol.
    ChVectorDynamic<> L_ref = ChVectorDynamic<>::Zero(nc);
    if (nc > 0)
        integrable->StateGatherReactions(L_ref);
    CalcErrorWeights(L_ref, reltol, abstolL, ewtL);
    CalcErrorWeights(V, reltol, abstolS, ewtS);

    R.setZero();
    integrable->LoadResidual_Mv(R, V, 1.0);
    const double mv_nrm = R.lpNorm<Eigen::Infinity>();
    R.setZero();
    integrable->LoadResidual_F(R, dt);
    const double f0_nrm = R.lpNorm<Eigen::Infinity>();
    const double R_scale = std::max({mv_nrm, f0_nrm, 1.0});
    const double x_scale = std::max(1.0, X.lpNorm<Eigen::Infinity>());
    const double R_tol_eff = std::max(abstolS, 1e-10 * R_scale);
    const double C_tol_eff = std::max(abstolS, 1e-11 * x_scale);

    bool prediction_was_current = false;
    double R_prev = 0.0;
    auto run_prediction = [&](bool force_setup) {
        if (force_setup)
            integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        if (force_setup || jacobian_update_method == JacobianUpdate::EVERY_STEP || jacobian_update_method == JacobianUpdate::EVERY_ITERATION) {
            call_setup = true;
        }
        const unsigned int num_setups_before = num_step_setups;
        const unsigned int num_solves_before = num_step_solves;
        R.setZero();
        integrable->LoadResidual_Mv(R, V, 1.0);  // R = M*v_old
        PredictVelocity(integrable, X, V, T + dt, R, dt, dt, 1.0, -dt, -dt * dt, Vnew);
        R_prev = R.lpNorm<Eigen::Infinity>();
        jacobian_is_current = (num_step_setups > num_setups_before) && !call_setup;
        prediction_was_current = jacobian_is_current;
        Xnew = X + Vnew * dt;
        return (num_step_solves > num_solves_before);
    };

    if (!run_prediction(false) && !prediction_was_current && jacobian_update_method != JacobianUpdate::NEVER) {
        run_prediction(true);
    }
    if (!Vnew.allFinite() && !prediction_was_current && jacobian_update_method != JacobianUpdate::NEVER) {
        run_prediction(true);
    }

    auto evaluate_residual = [&]() {
        integrable->StateScatter(Xnew, Vnew, T + dt, UpdateFlags::UPDATE_ALL_NO_VISUAL);  // state -> system
        R.setZero();
        Qc.setZero();
        integrable->LoadResidual_F(R, dt);                // R  = dt*f
        integrable->LoadResidual_Mv(R, (V - Vnew), 1.0);  // R += M*(v_old - v_new)
        integrable->LoadResidual_CqL(R, L, dt);           // R += dt*Cq'*l
        integrable->LoadConstraint_C(Qc, 1.0 / dt, 1.0, Qc_do_clamp,
                                     Qc_clamping);  // Qc= C/dt  (sign flipped later in StateSolveCorrection), for vel constraints Qc= C

        // Convergence test on the dynamics residual and the position-level constraint violation C = dt*Qc, skipped at
        // the starting point of the iteration, where R = dt*f measures the forces rather than an error
        R_nrm = R.lpNorm<Eigen::Infinity>();
        C_nrm = dt * Qc.lpNorm<Eigen::Infinity>();
    };

    // Use Newton iteration to solve for v_new
    //
    // [ M - dt*dF/dv - dt^2*dF/dx    Cq' ] [ Ds     ] = [ M*(v_old - v_new) + dt*f + dt*Cq'*l ]
    // [ Cq                           0   ] [ -dt*Dl ] = [ -C/dt  ]
    //
    // Track the best finite iterate so failed or diverging iterations never commit NaN/Inf states.
    if (!Xnew.allFinite() || !Vnew.allFinite()) {
        Xnew = X;
        Vnew = V;
    }
    ChState X_best = Xnew;
    ChStateDelta V_best = Vnew;
    ChVectorDynamic<> L_best = ChVectorDynamic<>::Zero(nc);

    bool converged = false;
    const bool already_full_newton = (jacobian_update_method == JacobianUpdate::EVERY_ITERATION);
    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool force_full_newton = already_full_newton || (attempt > 0);
        double Ds_nrm_prev = 0.0;
        double R_nrm_prev_iter = 0.0;
        double C_nrm_prev_iter = 0.0;
        double best_res = std::numeric_limits<double>::infinity();
        bool residual_fresh = false;

        for (unsigned int iteration = 0; iteration < max_iters; iteration++) {
            if (!residual_fresh)
                evaluate_residual();
            residual_fresh = false;

            if (!std::isfinite(R_nrm) || !std::isfinite(C_nrm)) {
                Xnew = X_best;
                Vnew = V_best;
                L = L_best;
                break;
            }

            const double total_res = R_nrm + C_nrm;
            if (total_res < best_res) {
                best_res = total_res;
                X_best = Xnew;
                V_best = Vnew;
                L_best = L;
            }

            if (verbose)
                cout << " Euler iteration=" << iteration << "  |R|=" << R_nrm << "  |C|=" << C_nrm << endl;

            if (iteration > 0 && R_nrm < abstolS && C_nrm < abstolS) {
                converged = true;
                break;
            }

            // Abort modified Newton immediately on rapid divergence so attempt == 1 restarts cleanly
            // from (X, V, T) with full Newton before iterates grow toward floating-point overflow.
            if (!force_full_newton && iteration > 0 && (R_nrm > 100.0 * std::max({R_nrm_prev_iter, R_scale, 1.0}) || C_nrm > 100.0 * std::max({C_nrm_prev_iter, x_scale, 1.0}))) {
                Xnew = X_best;
                Vnew = V_best;
                L = L_best;
                break;
            }

            // Refresh modified Newton whenever a step increases residuals.
            if (iteration > 0 && jacobian_update_method != JacobianUpdate::NEVER && !force_full_newton &&
                (R_nrm > std::max(R_nrm_prev_iter, abstolS) || C_nrm > std::max(C_nrm_prev_iter, abstolS))) {
                call_setup = true;
            }

            if (force_full_newton) {
                call_setup = true;
            } else if (jacobian_update_method == JacobianUpdate::EVERY_STEP && iteration == 0 && !jacobian_is_current) {
                call_setup = true;
            }

            // With modified Newton, check on the first iteration whether the prediction increased the dynamics
            // residual (accounting for the predicted constraint impulses discarded at start).
            if (iteration == 0 && !call_setup && jacobian_update_method != JacobianUpdate::NEVER) {
                double R_chk_nrm = R_nrm;
                if (Dl_pred.size() > 0) {
                    ChVectorDynamic<> R_chk = R;
                    integrable->LoadResidual_CqL(R_chk, Dl_pred, 1.0);
                    R_chk_nrm = R_chk.lpNorm<Eigen::Infinity>();
                }
                if (!std::isfinite(R_chk_nrm) || R_chk_nrm > std::max(R_prev, abstolS)) {
                    if (!prediction_was_current) {
                        // Discard the stale-Jacobian prediction and recompute from the step-start state.
                        run_prediction(true);
                        if (!Vnew.allFinite() || !Xnew.allFinite()) {
                            Xnew = X_best;
                            Vnew = V_best;
                            L = L_best;
                            break;
                        }
                        evaluate_residual();
                        if (!std::isfinite(R_nrm) || !std::isfinite(C_nrm)) {
                            Xnew = X_best;
                            Vnew = V_best;
                            L = L_best;
                            break;
                        }
                        if (R_nrm + C_nrm < best_res) {
                            best_res = R_nrm + C_nrm;
                            X_best = Xnew;
                            V_best = Vnew;
                            L_best = L;
                        }
                        if (R_nrm < abstolS && C_nrm < abstolS) {
                            converged = true;
                            break;
                        }
                    } else {
                        call_setup = true;
                    }
                }
            }

            if (verbose && jacobian_update_method != JacobianUpdate::EVERY_ITERATION && call_setup)
                cout << " Euler call Setup." << endl;

            const double R_nrm_pre = R_nrm;
            const double C_nrm_pre = C_nrm;

            bool solved = integrable->StateSolveCorrection(  //
                Ds, Dl, R, Qc,                               //
                1.0,                                         // factor for M
                -dt,                                         // factor for dF/dv
                -dt * dt,                                    // factor for dF/dx
                Xnew, Vnew, T + dt,                          // not used here (scatter = false)
                false,                                       // do not scatter update to Xnew Vnew T+dt before computing correction
                UpdateFlags::UPDATE_ALL_NO_VISUAL,           // no need for full update, since no scatter
                call_setup,                                  // set up the matrix if requested
                call_analyze                                 // if true, call the solver's Setup analyze phase
            );

            num_step_iters++;
            if (call_setup)
                num_step_setups++;
            if (!solved || !Ds.allFinite() || !Dl.allFinite()) {
                Xnew = X_best;
                Vnew = V_best;
                L = L_best;
                break;
            }

            if (call_setup) {
                jacobian_is_current = true;
                call_analyze = false;
            }
            call_setup = false;
            num_step_solves++;

            // Note it is not -(1.0/dt) because we assume StateSolveCorrection already flips sign of Dl.
            const ChVectorDynamic<> Dl_step = Dl * (1.0 / dt);
            const ChVectorDynamic<> L_try = L + Dl_step;
            const ChStateDelta Vnew_try = Vnew + Ds;
            const ChState Xnew_try = X + Vnew_try * dt;
            if (!L_try.allFinite() || !Vnew_try.allFinite() || !Xnew_try.allFinite()) {
                Xnew = X_best;
                Vnew = V_best;
                L = L_best;
                break;
            }

            Dl = Dl_step;
            L = L_try;
            Vnew = Vnew_try;
            Xnew = Xnew_try;

            Ds_nrm = Ds.wrmsNorm(ewtS);
            Dl_nrm = Dl.wrmsNorm(ewtL);

            if (verbose)
                cout << " Euler update:  |Ds|_WRMS=" << Ds_nrm << "  |Dl|_WRMS=" << Dl_nrm << endl;

            // Verify post-update residuals at (Xnew, Vnew, L) before accepting a WRMS hit, guarding against
            // default reltol = 1e-4 accepting large unbalanced residuals when tighter abstolS is requested.
            if (Ds_nrm < 1.0 && Dl_nrm < 1.0) {
                evaluate_residual();
                residual_fresh = true;
                if (!std::isfinite(R_nrm) || !std::isfinite(C_nrm)) {
                    Xnew = X_best;
                    Vnew = V_best;
                    L = L_best;
                    break;
                }
                if (R_nrm + C_nrm < best_res) {
                    best_res = R_nrm + C_nrm;
                    X_best = Xnew;
                    V_best = Vnew;
                    L_best = L;
                }
                if ((R_nrm < abstolS && C_nrm < abstolS) || (R_nrm <= R_tol_eff && C_nrm <= C_tol_eff)) {
                    converged = true;
                    break;
                }
            }

            R_nrm_prev_iter = R_nrm_pre;
            C_nrm_prev_iter = C_nrm_pre;

            // Re-evaluate an out-of-date Jacobian if the updates do not decrease fast enough to converge within the
            // remaining iterations.
            const double Ds_nrm_iter = Ds.norm();
            const double rate = (Ds_nrm_prev > 0.0) ? (Ds_nrm_iter / Ds_nrm_prev) : 1.0;
            const unsigned int lookahead = std::min(max_iters - 1 - iteration, 4u);
            if (!force_full_newton && jacobian_update_method != JacobianUpdate::NEVER && iteration > 0 && !NewtonRateSufficient(Ds_nrm, rate, lookahead, 1.0)) {
                call_setup = true;
            }
            Ds_nrm_prev = Ds_nrm_iter;
        }

        if (converged || force_full_newton || jacobian_update_method == JacobianUpdate::NEVER)
            break;

        if (verbose)
            cout << " Euler re-attempt step with full Newton." << endl;
        L.setZero();
        X_best = X;
        V_best = V;
        L_best.setZero();
        run_prediction(true);
        if (!Vnew.allFinite() || !Xnew.allFinite()) {
            Vnew = V;
            Xnew = X;
            break;
        }
        X_best = Xnew;
        V_best = Vnew;
    }

    call_setup = false;

    if (!converged)
        ProcessTerminatedSolve(GetConvergenceReport());

    a_vel = (Vnew - V) * (1 / dt);
    integrable->StateScatterAcceleration(ChStateDelta(a_vel, integrable));  // -> system auxiliary data (i.e acceleration as measure, fits DVI/MDI)

    X = Xnew;
    V = Vnew;
    T += dt;

    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);  // state -> system
    integrable->StateScatterReactions(L);                        // -> system auxiliary data
    integrable->StateOnEndStep(T);                               // finalize step, ex. for plasticity etc.
}

void ChTimestepperEulerImplicit::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperEulerImplicit>();

    ChTimestepperImplicit::ArchiveOut(archive);
}

void ChTimestepperEulerImplicit::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperEulerImplicit>();

    ChTimestepperImplicit::ArchiveIn(archive);
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperEulerImplicitLinearized)
CH_UPCASTING(ChTimestepperEulerImplicitLinearized, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperEulerImplicitLinearized, ChTimestepperImplicit)

ChTimestepperEulerImplicitLinearized::ChTimestepperEulerImplicitLinearized(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {}

// Performs a step of Euler implicit for II order systems using the Anitescu/Stewart/Trinkle single-iteration method,
// that is a bit like an implicit Euler where one performs only the first Newton corrector iteration. If the solver in
// StateSolveCorrection is a CCP complementarity solver, this is the typical Anitescu stabilized timestepper for DVIs.
void ChTimestepperEulerImplicitLinearized::OnAdvance(double dt) {
    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    R.setZero(integrable->GetNumCoordsVelLevel());
    Qc.setZero(integrable->GetNumConstraints());
    L.setZero(integrable->GetNumConstraints());

    integrable->StateGather(X, V, T);  // state <- system

    integrable->StateGatherReactions(L);  // state <- system (may be needed for warm starting StateSolveCorrection)
    L *= dt;                              // because reactions = forces, here L = impulses

    Vold = V;

    // solve only 1st Newton step, using v_new = 0, so  Dv = v_new , therefore
    //
    // [ M - dt*dF/dv - dt^2*dF/dx    Cq' ] [ Dv     ] = [ M*(v_old - v_new) + dt*f]
    // [ Cq                           0   ] [ -dt*Dl ] = [ -C/dt - Ct ]
    //
    // becomes the Anitescu/Trinkle timestepper:
    //
    // [ M - dt*dF/dv - dt^2*dF/dx    Cq' ] [ v_new  ] = [ M*(v_old) + dt*f - dt*dF/dv*v_old ]
    // [ Cq                           0   ] [ -dt*l  ] = [ -C/dt - Ct ]
    //
    // Since f is evaluated at v_old, the term -dt*dF/dv*v_old is needed to linearize f about v_old.
    // Without it, forces that also provide a damping Jacobian (e.g. Rayleigh damping, bushings, spring-dampers)
    // would be accounted for twice, once in f and once in the left-hand side matrix.

    integrable->LoadResidual_F(R, dt);         // R  = df*f
    integrable->LoadResidual_Mv(R, V, 1.0);    // R += M*(v_old)
    integrable->LoadResidual_dFdv(R, V, -dt);  // R += -dt*dF/dv*v_old

    // The unknowns are the new velocities, so the constraints imposed at velocity level only enter with the term b of
    // their speed relation Cq*v + b = 0, which they load as Ct, and not with their residual, which they load as C.
    integrable->LoadConstraint_C(Qc, 1.0 / dt, 0.0, Qc_do_clamp,
                                 Qc_clamping);    // Qc = C/dt  (sign will be flipped later in StateSolveCorrection)
    integrable->LoadConstraint_Ct(Qc, 1.0, 1.0);  // Qc += Ct  (sign will be flipped later in StateSolveCorrection)

    const bool do_setup = (jacobian_update_method != JacobianUpdate::NEVER) || call_setup;
    bool solved = integrable->StateSolveCorrection(  //
        V, L, R, Qc,                                 //
        1.0,                                         // factor for  M
        -dt,                                         // factor for  dF/dv
        -dt * dt,                                    // factor for  dF/dx
        X, V, T + dt,                                // not needed
        false,                                       // do not scatter update to Xnew Vnew T+dt before computing correction
        UpdateFlags::UPDATE_ALL_NO_VISUAL,           // no need for full update, since no scatter
        do_setup,                                    // honor JacobianUpdate::NEVER after initial setup
        call_analyze                                 // if true, call the solver's Setup analyze phase
    );

    num_step_iters++;
    if (do_setup)
        num_step_setups++;
    if (solved) {
        if (do_setup) {
            call_setup = false;
            call_analyze = false;
        }
        num_step_solves++;
    } else {
        ProcessTerminatedSolve("linear solver setup failed");
    }

    L *= (1.0 / dt);  // Note it is not -(1.0/dt) because we assume StateSolveCorrection already flips sign of Dl

    X += V * dt;

    T += dt;

    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);   // state -> system
    integrable->StateScatterAcceleration((V - Vold) * (1 / dt));  // state -> system auxiliary data
    integrable->StateScatterReactions(L);                         // state -> system auxiliary data
    integrable->StateOnEndStep(T);                                // finalize step, ex. for plasticity etc.
}

void ChTimestepperEulerImplicitLinearized::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperEulerImplicitLinearized>();

    ChTimestepperImplicit::ArchiveOut(archive);
}

void ChTimestepperEulerImplicitLinearized::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperEulerImplicitLinearized>();

    ChTimestepperImplicit::ArchiveIn(archive);
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperEulerImplicitProjected)
CH_UPCASTING(ChTimestepperEulerImplicitProjected, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperEulerImplicitProjected, ChTimestepperImplicit)

ChTimestepperEulerImplicitProjected::ChTimestepperEulerImplicitProjected(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {}

// Performs a step of Euler implicit for II order systems using a semi implicit Euler without constr.stabilization,
// followed by a projection. That is: a speed problem followed by a position problem that keeps constraint drifting
// 'closed' by using a projection. If the solver in StateSolveCorrection is a CCP complementarity solver, this is the
// Tasora stabilized timestepper for DVIs.
void ChTimestepperEulerImplicitProjected::OnAdvance(double dt) {
    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    Dl.setZero(integrable->GetNumConstraints());
    R.setZero(integrable->GetNumCoordsVelLevel());
    Qc.setZero(integrable->GetNumConstraints());
    L.setZero(integrable->GetNumConstraints());

    integrable->StateGather(X, V, T);  // state <- system

    Vold = V;

    // 1. Anitescu/Trinkle timestepper (it could be without the C/dt correction):
    //
    // [ M - dt*dF/dv - dt^2*dF/dx    Cq' ] [ v_new  ] = [ M*(v_old) + dt*f]
    // [ Cq                           0   ] [ -dt*l  ] = [ -Ct ]

    // As in ChTimestepperEulerImplicitLinearized, the constraints imposed at velocity level only enter with their Ct
    integrable->LoadResidual_F(R, dt);                           // R  = dt*f
    integrable->LoadResidual_Mv(R, V, 1.0);                      // R += M*(v_old)
    integrable->LoadConstraint_C(Qc, 1.0 / dt, 0.0, Qc_do_clamp, 0);  // Qc = C/dt  ...may be avoided...
    integrable->LoadConstraint_Ct(Qc, 1.0, 1.0);                      // Qc += Ct    (sign will be flipped later by StateSolveCorrection)

    bool solved_vel = integrable->StateSolveCorrection(  //
        V, L, R, Qc,                                     //
        1.0,                                             // factor for M
        -dt,                                             // factor for dF/dv
        -dt * dt,                                        // factor for dF/dx
        X, V, T + dt,                                    // not needed
        false,                                           // do not scatter update to Xnew Vnew T+dt before computing correction
        UpdateFlags::UPDATE_ALL_NO_VISUAL,               // no need for full update, since no scatter
        true,                                            // always call the solver's Setup
        call_analyze                                     // if true, call the solver's Setup analyze phase
    );

    num_step_iters++;
    num_step_setups++;
    if (solved_vel) {
        call_analyze = false;
        num_step_solves++;
    } else {
        ProcessTerminatedSolve("linear solver setup failed");
    }

    L *= (1.0 / dt);  // Note it is not -(1.0/dt) because we assume StateSolveCorrection already flips sign of Dl

    X += V * dt;

    T += dt;

    // 2. Position stabilization (single Newton step on constraints, with mass matrix as metric)

    // Note: scatter accelerations here because we reuse and overwrite Vold for the stabilization step
    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);   // state -> system
    integrable->StateScatterAcceleration((V - Vold) * (1 / dt));  // state -> system auxiliary data
    integrable->StateScatterReactions(L);                         // state -> system auxiliary data

    Dl.setZero(integrable->GetNumConstraints());
    R.setZero(integrable->GetNumCoordsVelLevel());
    Qc.setZero(integrable->GetNumConstraints());
    L.setZero(integrable->GetNumConstraints());
    Vold.setZero(integrable->GetNumCoordsVelLevel(), integrable);

    //
    // [ M       Cq' ] [ dpos ] = [  0 ]
    // [ Cq       0  ] [ -l   ] = [ -C ]

    integrable->LoadConstraint_C(Qc, 1.0, 0.0, false, 0);

    bool solved_pos = integrable->StateSolveCorrection(  //
        Vold, L, R, Qc,                                  //
        1.0,                                             // factor for M
        0,                                               // factor for dF/dv
        0,                                               // factor for dF/dx
        X, V, T,                                         // not needed
        false,                                           // do not scatter update to Xnew Vnew T+dt before computing correction
        UpdateFlags::UPDATE_ALL_NO_VISUAL,               // no need for full update, since no scatter
        true,                                            // always call the solver's Setup
        call_analyze                                     // if true, call the solver's Setup analyze phase
    );

    num_step_setups++;
    if (solved_pos) {
        num_step_solves++;
    } else {
        ProcessTerminatedSolve("linear solver setup failed");
    }

    X += Vold;  // here we used 'Vold' as 'dpos' to recycle Vold and avoid allocating a new vector dpos

    // -------

    // Scatter states and state derivatives to the system
    // Note: accelerations need not be scattered as they were unchanged by the stabiliation step
    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);   // state -> system
    integrable->StateOnEndStep(T);                                // finalize step, ex. for plasticity etc.
}

void ChTimestepperEulerImplicitProjected::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperEulerImplicitProjected>();

    ChTimestepperImplicit::ArchiveOut(archive);
}

void ChTimestepperEulerImplicitProjected::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperEulerImplicitProjected>();

    ChTimestepperImplicit::ArchiveIn(archive);
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperTrapezoidal)
CH_UPCASTING(ChTimestepperTrapezoidal, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperTrapezoidal, ChTimestepperImplicit)

ChTimestepperTrapezoidal::ChTimestepperTrapezoidal(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {}

// Performs a step of trapezoidal implicit for II order systems.
// NOTE this is a modified version of the trapezoidal for DAE: the original derivation would lead to a scheme that
// produces oscillatory reactions in constraints, so this is a modified version that is first order in constraint
// reactions. Use damped HHT or damped Newmark for more advanced options.
void ChTimestepperTrapezoidal::OnAdvance(double dt) {
    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    Ds.setZero(integrable->GetNumCoordsVelLevel(), integrable);
    Dl.setZero(integrable->GetNumConstraints());
    Xnew.setZero(integrable->GetNumCoordsPosLevel(), integrable);
    Vnew.setZero(integrable->GetNumCoordsVelLevel(), integrable);
    L.setZero(integrable->GetNumConstraints());
    R.setZero(integrable->GetNumCoordsVelLevel());
    Rold.setZero(integrable->GetNumCoordsVelLevel());
    Qc.setZero(integrable->GetNumConstraints());

    integrable->StateGather(X, V, T);  // state <- system
    // integrable->StateGatherReactions(L); // <- system  assume l_old = 0;  otherwise DAE gives oscillatory reactions

    // Use Newton iteration to solve for v_new
    //
    // [M-dt/2*dF/dv-dt^2/4*dF/dx  Cq'] [Ds      ] = [M*(v_old - v_new) + dt/2(f_old + f_new  + Cq*l_old + Cq*l_new)]
    // [Cq                          0 ] [-dt/2*Dl] = [-C/dt                                                         ]
    //
    integrable->LoadResidual_F(Rold, dt * 0.5);  // dt/2*f_old
    integrable->LoadResidual_Mv(Rold, V, 1.0);   // M*v_old
    // integrable->LoadResidual_CqL(Rold, L, dt*0.5); // dt/2*l_old   assume L_old = 0

    // Predict v_new with a linearized step, x_new = X + dt/2*v_old + dt/2*v_new, as warm start. The matrix is set up in
    // every step, so that no factorization of an earlier step (possibly of a different problem structure) is used.
    R = Rold;
    call_setup = true;
    PredictVelocity(integrable, X + V * (dt * 0.5), V, T + dt, R, dt * 0.5, dt * 0.5, 1.0, -dt * 0.5, -dt * dt * 0.25, Vnew);

    Xnew = X + ((Vnew + V) * (dt * 0.5));

    bool converged = false;
    unsigned int iteration;
    for (iteration = 0; iteration < max_iters; iteration++) {
        integrable->StateScatter(Xnew, Vnew, T + dt, UpdateFlags::UPDATE_ALL_NO_VISUAL);  // state -> system
        R = Rold;
        Qc.setZero();
        integrable->LoadResidual_F(R, dt * 0.5);       // + dt/2*f_new
        integrable->LoadResidual_Mv(R, Vnew, -1.0);    // - M*v_new
        integrable->LoadResidual_CqL(R, L, dt * 0.5);  // + dt/2*Cq*l_new
        integrable->LoadConstraint_C(Qc, 1.0 / dt, 1.0, Qc_do_clamp,
                                     Qc_clamping);  // Qc= C/dt  (sign will be flipped later in StateSolveCorrection)

        // Convergence test on the dynamics residual and the position-level constraint violation C = dt*Qc, skipped at
        // the starting point of the iteration, where R = dt/2*(f_old + f_new) measures the forces rather than an error
        R_nrm = R.lpNorm<Eigen::Infinity>();
        C_nrm = dt * Qc.lpNorm<Eigen::Infinity>();

        if (verbose)
            cout << " Trapezoidal iteration=" << iteration << "  |R|=" << R_nrm << "  |C|=" << C_nrm << endl;

        if (iteration > 0 && R_nrm < abstolS && C_nrm < abstolS) {
            converged = true;
            break;
        }

        bool solved = integrable->StateSolveCorrection(  //
            Ds, Dl, R, Qc,                               //
            1.0,                                         // factor for M
            -dt * 0.5,                                   // factor for dF/dv
            -dt * dt * 0.25,                             // factor for dF/dx
            Xnew, Vnew, T + dt,                          // not used here (scatter = false)
            false,                                       // do not scatter update to Xnew Vnew T+dt before computing correction
            UpdateFlags::UPDATE_ALL_NO_VISUAL,           // no need for full update, since no scatter
            true,                                        // always call the solver's Setup
            call_analyze                                 // if true, call the solver's Setup analyze phase
        );

        num_step_iters++;
        num_step_setups++;
        if (!solved)
            break;

        call_analyze = false;
        num_step_solves++;

        Dl *= (2.0 / dt);  // Note it is not -(2.0/dt) because we assume StateSolveCorrection already flips sign of Dl
        L += Dl;

        Vnew += Ds;

        Xnew = X + ((Vnew + V) * (dt * 0.5));  // Xnew = Xold + h/2(Vnew+Vold)
    }

    if (!converged)
        ProcessTerminatedSolve(GetResidualTestReport());

    a_vel = (Vnew - V) * (1 / dt);
    integrable->StateScatterAcceleration(ChStateDelta(a_vel, integrable));  // -> system auxiliary data (i.e acceleration as measure, fits DVI/MDI)

    X = Xnew;
    V = Vnew;
    T += dt;

    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);  // state -> system
    integrable->StateScatterReactions(L *=
                                      0.5);  // -> system auxiliary data   (*=0.5 cause we used the hack of l_old = 0)
    integrable->StateOnEndStep(T);           // finalize step, ex. for plasticity etc.
}

void ChTimestepperTrapezoidal::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperTrapezoidal>();

    ChTimestepperImplicit::ArchiveOut(archive);
}

void ChTimestepperTrapezoidal::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperTrapezoidal>();

    ChTimestepperImplicit::ArchiveIn(archive);
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperTrapezoidalLinearized)
CH_UPCASTING(ChTimestepperTrapezoidalLinearized, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperTrapezoidalLinearized, ChTimestepperImplicit)

ChTimestepperTrapezoidalLinearized::ChTimestepperTrapezoidalLinearized(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {}

void ChTimestepperTrapezoidalLinearized::OnAdvance(double dt) {
    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    Ds.setZero(integrable->GetNumCoordsVelLevel(), integrable);
    Dl.setZero(integrable->GetNumConstraints());
    Xnew.setZero(integrable->GetNumCoordsPosLevel(), integrable);
    Vnew.setZero(integrable->GetNumCoordsVelLevel(), integrable);
    L.setZero(integrable->GetNumConstraints());
    R.setZero(integrable->GetNumCoordsVelLevel());
    Rold.setZero(integrable->GetNumCoordsVelLevel());
    Qc.setZero(integrable->GetNumConstraints());

    integrable->StateGather(X, V, T);  // state <- system
    // integrable->StateGatherReactions(L); // <- system  assume l_old = 0;

    // extrapolate a prediction as a warm start

    Xnew = X + V * dt;
    Vnew = V;

    // Use Newton to solve for v_new
    //
    // [M-dt/2*dF/dv-dt^2/4*dF/dx  Cq'] [Ds      ] = [M*(v_old - v_new) + dt/2(f_old + f_new  + Cq*l_old + Cq*l_new)]
    // [Cq                          0 ] [-dt/2*Dl] = [-C/dt                                                         ]

    integrable->LoadResidual_F(Rold, dt * 0.5);  // dt/2*f_old
    integrable->LoadResidual_Mv(Rold, V, 1.0);   // M*v_old
    // integrable->LoadResidual_CqL(Rold, L, dt*0.5); // dt/2*l_old  assume l_old = 0;

    integrable->StateScatter(Xnew, Vnew, T + dt, UpdateFlags::UPDATE_ALL_NO_VISUAL);  // state -> system
    R = Rold;
    Qc.setZero();
    integrable->LoadResidual_F(R, dt * 0.5);     // + dt/2*f_new
    integrable->LoadResidual_Mv(R, Vnew, -1.0);  // - M*v_new
    // integrable->LoadResidual_CqL(R, L, dt*0.5); // + dt/2*Cq*l_new  assume l_old = 0;
    integrable->LoadConstraint_C(Qc, 1.0 / dt, 1.0, Qc_do_clamp,
                                 Qc_clamping);  // Qc= C/dt  (sign will be flipped later in StateSolveCorrection)

    bool solved = integrable->StateSolveCorrection(  //
        Ds, Dl, R, Qc,                               //
        1.0,                                         // factor for M
        -dt * 0.5,                                   // factor for dF/dv
        -dt * dt * 0.25,                             // factor for dF/dx
        Xnew, Vnew, T + dt,                          // not used here (scatter = false)
        false,                                       // do not scatter update to Xnew Vnew T+dt before computing correction
        UpdateFlags::UPDATE_ALL_NO_VISUAL,           // no need for full update, since no scatter
        true,                                        // always call the solver's Setup
        call_analyze                                 // if true, call the solver's Setup analyze phase
    );

    num_step_iters = 1;
    num_step_setups = 1;
    if (solved) {
        call_analyze = false;
        num_step_solves = 1;
    } else {
        num_step_solves = 0;
        ProcessTerminatedSolve("linear solver setup failed");
    }

    Dl *= (2 / dt);  // not -(2/dt) because StateSolveCorrection already flips sign of Dl

    Vnew += Ds;
    L += Dl;

    Ds *= (1 / dt);
    L *= 0.5;  // because L_old = 0

    Xnew = X + (Vnew + V) * (dt * 0.5);

    X = Xnew;
    V = Vnew;
    T += dt;

    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);  // state -> system
    integrable->StateScatterAcceleration(Ds);                    // -> system auxiliary data (accelerations)
    integrable->StateScatterReactions(L);                        // -> system auxiliary data (Lagrange multipliers)
    integrable->StateOnEndStep(T);             // finalize step, ex. for plasticity etc.
}

void ChTimestepperTrapezoidalLinearized::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperTrapezoidalLinearized>();

    ChTimestepperImplicit::ArchiveOut(archive);
}

void ChTimestepperTrapezoidalLinearized::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperTrapezoidalLinearized>();

    ChTimestepperImplicit::ArchiveIn(archive);
}

// -----------------------------------------------------------------------------

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChTimestepperNewmark)
CH_UPCASTING(ChTimestepperNewmark, ChTimestepperIIorder)
CH_UPCASTING(ChTimestepperNewmark, ChTimestepperImplicit)

ChTimestepperNewmark::ChTimestepperNewmark(ChIntegrableIIorder* intgr)
    : ChTimestepperIIorder(intgr), ChTimestepperImplicit() {
    // Default method parameters with numerical damping (beta > (gamma + 0.5)^2 / 4 > gamma / 2) for DAE constraints
    SetGammaBeta(0.6, 0.32);
}

void ChTimestepperNewmark::SetGammaBeta(double gamma_val, double beta_val) {
    gamma = gamma_val;
    if (gamma < 0.5)
        gamma = 0.5;
    if (gamma > 1)
        gamma = 1;
    beta = beta_val;
    if (beta < 0)
        beta = 0;
    if (beta > 1)
        beta = 1;
}

void ChTimestepperNewmark::OnAdvance(double dt) {
    const unsigned int np = integrable->GetNumCoordsPosLevel();
    const unsigned int nv = integrable->GetNumCoordsVelLevel();
    const unsigned int nc = integrable->GetNumConstraints();
    const bool have_prior_step = (Xnew.size() == static_cast<Eigen::Index>(np) && Anew.size() == static_cast<Eigen::Index>(nv));
    const double T_prev = T;

    // setup main vectors
    integrable->StateSetup(X, V, A);

    // setup auxiliary vectors
    Ds.setZero(nv, GetIntegrable());
    Dl.setZero(nc);
    Xnew.setZero(np, integrable);
    Vnew.setZero(nv, integrable);
    Anew.setZero(nv, integrable);
    R.setZero(nv);
    Rold.setZero(nv);
    Qc.setZero(nc);
    L.setZero(nc);

    integrable->StateGather(X, V, T);  // state <- system
    integrable->StateGatherAcceleration(A);

    // Reset step-averaged velocity history on DOF-count change or external time reset (preserving checkpoint/archive restarts).
    const bool have_acc_history = (a_vel.size() == static_cast<Eigen::Index>(nv)) && (!have_prior_step || T == T_prev);
    if (!have_acc_history)
        a_vel.resize(0);

    // Predict v_new with a linearized step as warm start. With v0 = v_old + dt*(1-gamma)*a_old, the new state is
    // v_new = v0 + dt*gamma*a_new and x_new = x0 + dt*beta/gamma*v_new, x0 = x_old + dt*v_old + dt^2*(0.5-beta)*a_old -
    // dt*beta/gamma*v0.
    ChStateDelta v0 = V + A * (dt * (1.0 - gamma));
    ChStateDelta dx0 = V * dt + A * (dt * dt * (0.5 - beta)) - v0 * (dt * beta / gamma);
    // The matrix is set up for the prediction in every step (so that no factorization of an earlier step, possibly of a
    // different problem structure, is used) and reused by the first Newton iteration.
    R.setZero();
    integrable->LoadResidual_Mv(R, v0, 1.0);  // R = M*v0
    call_setup = true;
    PredictVelocity(integrable, X + dx0, V, T + dt, R, dt * gamma, dt * beta / gamma, 1.0, -dt * gamma, -dt * dt * beta, Vnew);
    double R_prev = R.lpNorm<Eigen::Infinity>() / (dt * gamma);

    Anew = (Vnew - v0) * (1.0 / (dt * gamma));
    Xnew = X + V * dt + A * (dt * dt * (0.5 - beta)) + Anew * (dt * dt * beta);

    // Use Newton to solve for a_new
    //
    // [ M - dt*gamma*dF/dv - dt^2*beta*dF/dx    Cq' ] [ Ds   ] = [ -M*(a_new) + f_new + Cq*l_new ]
    // [ Cq                                      0   ] [ -Dl  ] = [ -1/(beta*dt^2)*C              ]
    //
    call_setup = call_setup || (jacobian_update_method == JacobianUpdate::EVERY_ITERATION);

    // Error weights for the acceleration updates (used to decide on Jacobian re-evaluations with modified Newton)
    CalcErrorWeights(A, reltol, abstolS, ewtS);

    bool converged = false;
    double Ds_nrm_prev = 0;
    unsigned int iteration;
    for (iteration = 0; iteration < max_iters; ++iteration) {
        integrable->StateScatter(Xnew, Vnew, T + dt, UpdateFlags::UPDATE_ALL_NO_VISUAL);  // state -> system

        R.setZero(integrable->GetNumCoordsVelLevel());
        Qc.setZero(integrable->GetNumConstraints());
        integrable->LoadResidual_F(R, 1.0);          //  f_new
        integrable->LoadResidual_CqL(R, L, 1.0);     //   Cq'*l_new
        integrable->LoadResidual_Mv(R, Anew, -1.0);  //  - M*a_new
        integrable->LoadConstraint_C(
            Qc, 
            (1.0 / (beta * dt * dt)),   // for position constraints (almost all)
            (1.0 / (gamma * dt)),       // for speed constraints, if any
            Qc_do_clamp,
            Qc_clamping);  //  Qc = 1/(beta*dt^2)*C  (sign will be flipped later in StateSolveCorrection)

        // Convergence test on the dynamics residual and the position-level constraint violation C = beta*dt^2*Qc,
        // skipped at the starting point of the iteration, where R = f measures the forces rather than an error
        R_nrm = R.lpNorm<Eigen::Infinity>();
        C_nrm = beta * dt * dt * Qc.lpNorm<Eigen::Infinity>();

        if (verbose)
            cout << " Newmark iteration=" << iteration << "  |R|=" << R_nrm << "  |C|=" << C_nrm << endl;

        if (iteration > 0 && R_nrm < abstolS && C_nrm < abstolS) {
            if (verbose) {
                cout << " Newmark NR converged (" << iteration << ")."
                     << "  T = " << T + dt << "  h = " << dt << endl;
            }
            converged = true;
            break;
        }

        // With modified Newton, refresh an out-of-date Jacobian already on the first iteration if the prediction
        // increased the dynamics residual (accounting for the predicted constraint reactions discarded at start).
        if (iteration == 0 && !call_setup && jacobian_update_method != JacobianUpdate::NEVER) {
            double R_chk_nrm = R_nrm;
            if (Dl_pred.size() > 0) {
                ChVectorDynamic<> R_chk = R;
                integrable->LoadResidual_CqL(R_chk, Dl_pred, 1.0 / (dt * gamma));
                R_chk_nrm = R_chk.lpNorm<Eigen::Infinity>();
            }
            if (R_chk_nrm > std::max(R_prev, abstolS))
                call_setup = true;
        }

        if (verbose && jacobian_update_method != JacobianUpdate::EVERY_ITERATION && call_setup)
            cout << " Newmark call Setup." << endl;

        bool solved = integrable->StateSolveCorrection(  //
            Ds, Dl, R, Qc,                               //
            1.0,                                         // factor for M
            -dt * gamma,                                 // factor for dF/dv
            -dt * dt * beta,                             // factor for dF/dx
            Xnew, Vnew, T + dt,                          // not used here (scatter = false)
            false,                                       // do not scatter update to Xnew Vnew T+dt before computing correction
            UpdateFlags::UPDATE_ALL_NO_VISUAL,           // no need for full update, since no scatter
            call_setup,                                  // if true, call the solver's Setup function
            call_analyze                                 // if true, call the solver's Setup analyze phase
        );

        num_step_iters++;
        if (call_setup)
            num_step_setups++;
        if (!solved)
            break;

        num_step_solves++;
        if (call_setup)
            call_analyze = false;

        // If using modified Newton, do not call Setup again, unless the acceleration updates are still significant
        // (|Ds|_WRMS >= 1) and do not decrease fast enough to become negligible within the remaining iterations
        double Ds_nrm_iter = Ds.norm();
        bool refresh =
            jacobian_update_method != JacobianUpdate::NEVER && iteration > 0 && !NewtonRateSufficient(Ds.wrmsNorm(ewtS), Ds_nrm_iter / Ds_nrm_prev, max_iters - 1 - iteration, 1.0);
        call_setup = (jacobian_update_method == JacobianUpdate::EVERY_ITERATION) || refresh;
        Ds_nrm_prev = Ds_nrm_iter;

        L += Dl;  // Note it is not -= Dl because we assume StateSolveCorrection flips sign of Dl
        Anew += Ds;

        Xnew = X + V * dt + A * (dt * dt * (0.5 - beta)) + Anew * (dt * dt * beta);

        Vnew = V + A * (dt * (1.0 - gamma)) + Anew * (dt * gamma);
    }

    if (!converged)
        ProcessTerminatedSolve(GetResidualTestReport());

    a_vel = (Vnew - V) * (1 / dt);

    X = Xnew;
    V = Vnew;
    A = Anew;
    T += dt;

    integrable->StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);  // state -> system
    integrable->StateScatterAcceleration(A);                     // -> system auxiliary data
    integrable->StateScatterReactions(L);                        // -> system auxiliary data
    integrable->StateOnEndStep(T);                               // finalize step, ex. for plasticity etc.
}

void ChTimestepperNewmark::ArchiveOut(ChArchiveOut& archive) {
    // version number
    archive.VersionWrite<ChTimestepperNewmark>();

    ChTimestepperImplicit::ArchiveOut(archive);

    // serialize all member data:
    archive << CHNVP(beta);
    archive << CHNVP(gamma);
}

void ChTimestepperNewmark::ArchiveIn(ChArchiveIn& archive) {
    // version number
    /*int version =*/archive.VersionRead<ChTimestepperNewmark>();

    ChTimestepperImplicit::ArchiveIn(archive);

    // stream in all member data:
    archive >> CHNVP(beta);
    archive >> CHNVP(gamma);
}

}  // end namespace chrono
