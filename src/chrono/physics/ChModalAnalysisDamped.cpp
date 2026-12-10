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
// Authors: Alessandro Tasora
// =============================================================================

#include <cmath>
#include <iomanip>
#include <numeric>

#include "chrono/physics/ChModalAnalysisDamped.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChDirectSolverLScomplex.h"
#include "chrono/utils/ChConstants.h"
#include "chrono/core/ChMatrix.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/core/ChSparsityPatternLearner.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

using namespace Eigen;

namespace chrono {

namespace {

/// Partially build the damped eigenvalue problem matrices A and B from a given ChAssembly.
/// WARNING: Cq and Cq' signs are not flipped here: the user is expected to flip it during scaling (if any)
/// The final shape of the matrices is:
///
/// A  =  [  0     I     0 ]
///       [ -K    -R  -Cq' ]
///       [ -Cq    0     0 ]
///
/// B  =  [  I     0     0 ]
///       [  0     M     0 ]
///       [  0     0     0 ]
///
void BuildDampedEigenProblemMatrices(ChAssembly& assembly,
                                     ChSystemDescriptor& temp_descriptor,
                                     ChSparseMatrix& A,
                                     ChSparseMatrix& B,
                                     int n_vars) {
    // Stiffness matrix
    assembly.LoadKRMMatrices(-1.0, 0.0, 0.0);
    temp_descriptor.SetMassFactor(0.0);
    temp_descriptor.PasteMassKRMMatrixInto(A, n_vars, 0);

    // Damping matrix
    assembly.LoadKRMMatrices(0.0, -1.0, 0.0);
    temp_descriptor.SetMassFactor(0.0);
    temp_descriptor.PasteMassKRMMatrixInto(A, n_vars, n_vars);

    // Mass matrix
    assembly.LoadKRMMatrices(0.0, 0.0, 1.0);
    temp_descriptor.SetMassFactor(1.0);
    temp_descriptor.PasteMassKRMMatrixInto(B, n_vars, n_vars);

    // Constraint Jacobian
    assembly.LoadConstraintJacobians();
    temp_descriptor.PasteConstraintsJacobianMatrixInto(A, 2 * n_vars, 0);
    temp_descriptor.PasteConstraintsJacobianMatrixTransposedInto(A, n_vars, 2 * n_vars);

    // Identity matrix
    for (auto id_sel = 0; id_sel < n_vars; ++id_sel) {
        A.SetElement(id_sel, id_sel + n_vars, 1.0);
        B.SetElement(id_sel, id_sel, 1.0);
    }
}

struct StateScales {
    double mass = 1.0;       ///< mass scale s_M = mean(diag(M))
    double frequency = 1.0;  ///< frequency scale omega_s = sqrt(mean(|diag(K)|) / s_M)
};

StateScales ComputeStateScales(double sum_diag_M, double sum_abs_diag_K, int n_vars) {
    StateScales scales;
    if (n_vars <= 0)
        return scales;

    double mean_M = sum_diag_M / n_vars;
    double mean_abs_K = sum_abs_diag_K / n_vars;
    if (mean_M > 0.0 && std::isfinite(mean_M))
        scales.mass = mean_M;
    if (mean_abs_K > 0.0 && mean_M > 0.0 && std::isfinite(mean_abs_K)) {
        double omega_s = std::sqrt(mean_abs_K) / std::sqrt(mean_M);
        if (omega_s > 0.0 && std::isfinite(omega_s))
            scales.frequency = omega_s;
    }
    return scales;
}

int SolveScaledDampedEigenProblem(ChGeneralizedEigenSolver& solver,
                                  ChSparseMatrix& A,
                                  ChSparseMatrix& B,
                                  const std::list<std::pair<int, std::complex<double>>>& eig_requests,
                                  int n_vars,
                                  int n_constr,
                                  double omega_s,
                                  double cq_scaling,
                                  bool clip_position_coords,
                                  ChTimer& timer_eigen_solver,
                                  ChTimer& timer_postproc,
                                  ChMatrixDynamic<std::complex<double>>& eigvects,
                                  ChVectorDynamic<std::complex<double>>& eigvals,
                                  ChVectorDynamic<double>& freq,
                                  ChVectorDynamic<double>& damp_ratios) {
    timer_eigen_solver.start();
    int found_eigs = SolveEigenProblem(solver, A, B, eigvects, eigvals, eig_requests, true, clip_position_coords ? n_vars : 0);

    eigvals *= omega_s;

    // Rescale velocity and constraint components back to physical coordinates
    if (!clip_position_coords && found_eigs > 0) {
        eigvects.middleRows(n_vars, n_vars) *= omega_s;
        eigvects.bottomRows(n_constr) *= cq_scaling * omega_s * omega_s;
    }

    timer_eigen_solver.stop();

    timer_postproc.start();
    solver.GetNaturalFrequencies(eigvals, freq);
    solver.GetDampingRatios(eigvals, damp_ratios);
    timer_postproc.stop();

    return found_eigs;
}

}  // namespace

int ChModalAnalysisDamped::Solve(const ChAssembly& assembly,
                                 ChMatrixDynamic<std::complex<double>>& eigvects,
                                 ChVectorDynamic<std::complex<double>>& eigvals,
                                 ChVectorDynamic<double>& freq,
                                 ChVectorDynamic<double>& damp_ratios) const {
    // Building the matrices loads the KRM blocks and constraint Jacobians of the assembly's items, and the separate
    // descriptor sets the offsets of their variables and constraints. The system recomputes all of these at its next
    // solve; nothing else in the assembly changes.
    ChAssembly* assembly_nonconst = const_cast<ChAssembly*>(&assembly);

    m_timer_matrix_assembly.start();

    // Extract matrices from the system descriptor
    ChSystemDescriptor temp_descriptor;

    temp_descriptor.BeginInsertion();
    assembly_nonconst->InjectVariables(temp_descriptor);
    assembly_nonconst->InjectKRMMatrices(temp_descriptor);
    assembly_nonconst->InjectConstraints(temp_descriptor);
    temp_descriptor.EndInsertion();

    // Generate the A and B in state space
    int n_vars = temp_descriptor.CountActiveVariables();
    int n_constr = temp_descriptor.CountActiveConstraints();
    if (n_vars == 0) {
        m_timer_matrix_assembly.stop();
        eigvects.resize(0, 0);
        eigvals.resize(0);
        freq.resize(0);
        damp_ratios.resize(0);
        return 0;
    }

    // Leverage the sparsity pattern learner to allocate the proper size
    ChSparsityPatternLearner A_spl(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    ChSparsityPatternLearner B_spl(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    BuildDampedEigenProblemMatrices(*assembly_nonconst, temp_descriptor, A_spl, B_spl, n_vars);

    // Build the actual matrices
    ChSparseMatrix A(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    ChSparseMatrix B(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    A_spl.Apply(A);
    B_spl.Apply(B);
    BuildDampedEigenProblemMatrices(*assembly_nonconst, temp_descriptor, A, B, n_vars);

    // Frequency-balanced state scaling: lambda_tilde = lambda / omega_s, v_tilde = v / omega_s,
    // with A_tilde_12 = s_M * I, B_tilde_11 = s_M * I, A_tilde_21 = -K / omega_s^2, A_tilde_22 = -R / omega_s,
    // B_tilde_22 = M. Keeping all state-space blocks near s_M avoids multi-decade cancellation in Rayleigh quotients.
    double sum_diag_M = 0.0;
    for (int row = n_vars; row < 2 * n_vars; ++row) {
        for (ChSparseMatrix::InnerIterator it(B, row); it; ++it) {
            if (it.col() == row) {
                sum_diag_M += it.value();
            }
        }
    }

    double sum_abs_diag_K = 0.0;
    double sum_diag_K = 0.0;
    for (int row = n_vars; row < 2 * n_vars; ++row) {
        for (ChSparseMatrix::InnerIterator it(A, row); it; ++it) {
            if (it.col() == row - n_vars) {
                sum_abs_diag_K += std::abs(it.value());
                sum_diag_K -= it.value();
            }
        }
    }

    StateScales scales = ComputeStateScales(sum_diag_M, sum_abs_diag_K, n_vars);
    const double inv_omega_s = 1.0 / scales.frequency;
    const double inv_omega_s2 = inv_omega_s * inv_omega_s;

    // Scale constraints matrix against the scaled stiffness block
    double scaling = 1.0;
    if (m_scale_Cq) {
        scaling = (sum_diag_K * inv_omega_s2) / n_vars;
        if (!(scaling > 0.0) || !std::isfinite(scaling))
            scaling = 1.0;
    }

    for (int row = 0; row < n_vars; ++row) {
        A.coeffRef(row, row + n_vars) = scales.mass;
        B.coeffRef(row, row) = scales.mass;
    }

    for (int row = n_vars; row < 2 * n_vars; ++row) {
        for (ChSparseMatrix::InnerIterator it(A, row); it; ++it) {
            if (it.col() < n_vars) {
                it.valueRef() *= inv_omega_s2;
            } else if (it.col() < 2 * n_vars) {
                it.valueRef() *= inv_omega_s;
            } else {
                it.valueRef() *= -scaling;
            }
        }
    }

    for (int row = 2 * n_vars; row < 2 * n_vars + n_constr; ++row) {
        for (ChSparseMatrix::InnerIterator it(A, row); it; ++it) {
            it.valueRef() *= -scaling;
        }
    }

    A.makeCompressed();
    B.makeCompressed();

    std::list<std::pair<int, std::complex<double>>> eig_requests;
    for (const auto& span : m_freq_spans) {
        eig_requests.emplace_back(span.num_modes, GetShift(span.freq) * inv_omega_s);
    }

    m_timer_matrix_assembly.stop();

    return SolveScaledDampedEigenProblem(*m_solver, A, B, eig_requests, n_vars, n_constr, scales.frequency, scaling, m_clip_position_coords, m_timer_eigen_solver,
                                         m_timer_solution_postprocessing, eigvects, eigvals, freq, damp_ratios);
}

int ChModalAnalysisDamped::Solve(const ChSparseMatrix& K,
                                 const ChSparseMatrix& R,
                                 const ChSparseMatrix& M,
                                 const ChSparseMatrix& Cq,
                                 ChMatrixDynamic<std::complex<double>>& eigvects,
                                 ChVectorDynamic<std::complex<double>>& eigvals,
                                 ChVectorDynamic<double>& freq,
                                 ChVectorDynamic<double>& damp_ratios) const {
    m_timer_matrix_assembly.start();

    // Generate the A and B in state space
    int n_vars = K.rows();
    int n_constr = Cq.rows();
    if (n_vars == 0) {
        m_timer_matrix_assembly.stop();
        eigvects.resize(0, 0);
        eigvals.resize(0);
        freq.resize(0);
        damp_ratios.resize(0);
        return 0;
    }

    StateScales scales = ComputeStateScales(M.diagonal().sum(), K.diagonal().cwiseAbs().sum(), n_vars);
    const double inv_omega_s = 1.0 / scales.frequency;
    const double inv_omega_s2 = inv_omega_s * inv_omega_s;

    ChSparseMatrix K_scaled = K * inv_omega_s2;
    ChSparseMatrix R_scaled = R * inv_omega_s;

    ChSparseMatrix A(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    ChSparseMatrix B(2 * n_vars + n_constr, 2 * n_vars + n_constr);
    double scaling = m_solver->BuildDampedSystem(M, R_scaled, K_scaled, Cq, A, B, m_scale_Cq);

    for (int row = 0; row < n_vars; ++row) {
        A.coeffRef(row, row + n_vars) *= scales.mass;
        B.coeffRef(row, row) *= scales.mass;
    }

    std::list<std::pair<int, std::complex<double>>> eig_requests;
    for (const auto& span : m_freq_spans) {
        eig_requests.emplace_back(span.num_modes, GetShift(span.freq) * inv_omega_s);
    }

    m_timer_matrix_assembly.stop();

    return SolveScaledDampedEigenProblem(*m_solver, A, B, eig_requests, n_vars, n_constr, scales.frequency, scaling, m_clip_position_coords, m_timer_eigen_solver,
                                         m_timer_solution_postprocessing, eigvects, eigvals, freq, damp_ratios);
}

}  // end namespace chrono
