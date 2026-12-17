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
// Authors: Radu Serban
// =============================================================================

#include <algorithm>
#include <cmath>

#include "chrono/solver/ChIterativeSolverVI.h"

namespace chrono {

CH_UPCASTING(ChIterativeSolverVI, ChIterativeSolver)
CH_UPCASTING(ChIterativeSolverVI, ChSolverVI)
CH_UPCASTING(ChSolverVI, ChSolver)  // placed here since ChSolver is missing the .cpp

ChIterativeSolverVI::ChIterativeSolverVI()
    : ChIterativeSolver(50, 0.0, true, false),
      m_iterations(0),
      m_omega(1.0),
      m_shlambda(1.0),
      m_stagnation_window(0),
      m_stagnation_tolerance(1e-4),
      m_stagnation_floor(1e-2),
      record_violation_history(false) {}

void ChIterativeSolverVI::SetOmega(double mval) {
    if (mval > 0.)
        m_omega = mval;
}

void ChIterativeSolverVI::SetSharpnessLambda(double mval) {
    if (mval > 0.)
        m_shlambda = mval;
}

void ChIterativeSolverVI::SetStagnationWindow(int window) {
    m_stagnation_window = std::max(0, window);
}

void ChIterativeSolverVI::SetStagnationTolerance(double tol) {
    if (tol >= 0.0)
        m_stagnation_tolerance = tol;
}

void ChIterativeSolverVI::SetStagnationFloor(double floor) {
    if (floor >= 0.0)
        m_stagnation_floor = floor;
}

void ChIterativeSolverVI::SetMaxIterations(int max_iterations) {
    m_max_iterations = max_iterations;
    violation_history.resize(m_max_iterations);
    dlambda_history.resize(m_max_iterations);
}

void ChIterativeSolverVI::SetRecordViolation(bool mval) {
    record_violation_history = mval;
    SetMaxIterations(m_max_iterations);
}

void ChIterativeSolverVI::AtIterationEnd(double mmaxviolation, double mdeltalambda, unsigned int iternum) {
    if (!record_violation_history)
        return;

    if (iternum >= violation_history.size()){
        assert(false && "Try to access out-of-bound.");
        return;
    }

    violation_history[iternum] = mmaxviolation;
    dlambda_history[iternum] = mdeltalambda;
}

bool ChIterativeSolverVI::CheckStagnation(StagnationState& state, double residual) const {
    if (m_stagnation_window <= 0)
        return false;

    if (!std::isfinite(residual) || residual > m_stagnation_floor) {
        state.initialized = false;
        state.count = 0;
        return false;
    }

    if (!state.initialized) {
        state.anchor = residual;
        state.count = 0;
        state.initialized = true;
        return false;
    }

    const double scale = std::max(std::abs(residual), std::abs(state.anchor));
    const bool within_band = (scale == 0.0) || (std::abs(residual - state.anchor) <= m_stagnation_tolerance * scale);
    if (within_band) {
        ++state.count;
        return state.count >= m_stagnation_window;
    }

    state.anchor = residual;
    state.count = 0;
    return false;
}

void ChIterativeSolverVI::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChIterativeSolverVI>();
    // serialize parent class
    ChSolver::ArchiveOut(archive_out);
    // serialize all member data:
    archive_out << CHNVP(m_max_iterations);
    archive_out << CHNVP(m_warm_start);
    archive_out << CHNVP(m_tolerance);
    archive_out << CHNVP(m_omega);
    archive_out << CHNVP(m_shlambda);
    archive_out << CHNVP(m_stagnation_window);
    archive_out << CHNVP(m_stagnation_tolerance);
    archive_out << CHNVP(m_stagnation_floor);
}

void ChIterativeSolverVI::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    int version = archive_in.VersionRead<ChIterativeSolverVI>();
    // deserialize parent class
    ChSolver::ArchiveIn(archive_in);
    // stream in all member data:
    archive_in >> CHNVP(m_max_iterations);
    archive_in >> CHNVP(m_warm_start);
    archive_in >> CHNVP(m_tolerance);
    archive_in >> CHNVP(m_omega);
    archive_in >> CHNVP(m_shlambda);
    if (version >= 1) {
        archive_in >> CHNVP(m_stagnation_window);
        archive_in >> CHNVP(m_stagnation_tolerance);
        archive_in >> CHNVP(m_stagnation_floor);
    } else {
        m_stagnation_window = 0;
        m_stagnation_tolerance = 1e-4;
        m_stagnation_floor = 1e-2;
    }
}

}  // end namespace chrono
