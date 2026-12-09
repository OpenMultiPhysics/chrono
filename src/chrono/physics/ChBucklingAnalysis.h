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

#ifndef CHBUCKLINGANALYSIS_H
#define CHBUCKLINGANALYSIS_H

#include <memory>

#include "chrono/core/ChApiCE.h"
#include "chrono/core/ChMatrix.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"

namespace chrono {

class ChSystem;

/// @addtogroup chrono_physics
/// @{

/// Linear (eigenvalue) buckling analysis.
/// For a reference load pattern applied to the system, finds the load factors lambda and the buckling modes x of
/// <pre>
///   (K0 + lambda * Ks) x + Cq' mu = 0
///                         Cq x      = 0
/// </pre>
/// where K0 is the tangent stiffness matrix at the reference state, Ks the change of the tangent stiffness matrix caused
/// by the reference loads (the stress, or geometric, stiffness) and Cq the constraint Jacobian. The critical loads are
/// the reference loads multiplied by the load factors; a negative load factor is a buckling load of the reversed loads.
///
/// Solve(ChSystem&, ...) uses the classical two-state procedure:
/// - K0 at the current state of the system (normally unloaded and undeformed);
/// - a linear static analysis under the loads applied to the system, which are the reference loads; it uses the
///   solver of the system, which must be a direct solver;
/// - K1 at this pre-buckling state, and Ks = K1 - K0.
/// The system is left in the pre-buckling state.
///
/// Notes:
/// - Ks contains the geometric stiffness of the elements that provide it in their tangent stiffness (for example
///   ChElementBeamEuler, with its geometric stiffness enabled, ChElementBar and the Reissner and BST shells); elements
///   without it do not buckle.
/// - K1 - K0 also contains the change of the material stiffness with the pre-buckling displacements; it vanishes for
///   small pre-buckling displacements, the assumption of linear buckling analysis.
/// - The load stiffness of follower loads already present at the reference state is part of K0 and is not scaled.
/// - The system must be held against rigid-body motion, so that K0 is nonsingular on the constrained motions, and its
///   constraints must be independent (no redundant constraint rows in Cq).
///
/// The generalized eigenvalue problem A x = lambda B x, with A = -[K0 Cq'; Cq 0] (constraint rows scaled) and
/// B = [Ks 0; 0 0], is solved by shift-and-invert around a shift. Since Ks is indefinite, it needs an eigensolver for
/// general real matrices (by default ChGeneralizedEigenSolverKrylovSchur): the symmetric Lanczos solver requires a
/// positive semi-definite B.
class ChApi ChBucklingAnalysis {
  public:
    /// Create a buckling analysis for the given number of load factors, closest to the shift (default 0).
    ChBucklingAnalysis(int num_modes = 1, std::shared_ptr<ChGeneralizedEigenSolver> solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>());

    virtual ~ChBucklingAnalysis() {}

    /// Set the number of load factors (and buckling modes) to find.
    void SetNumModes(int num_modes) { m_num_modes = num_modes; }

    /// Get the number of load factors (and buckling modes) to find.
    int GetNumModes() const { return m_num_modes; }

    /// Set the shift of the eigensolver (default: 0): the load factors closest to it are found.
    /// With the default, these are the load factors of smallest magnitude, of either sign.
    void SetShift(double shift) { m_shift = shift; }

    /// Get the shift of the eigensolver.
    double GetShift() const { return m_shift; }

    /// Enable or disable the scaling of the constraint rows to the stiffness level (default: true).
    void SetScaleCq(bool scale) { m_scale_Cq = scale; }

    /// Get the inner eigensolver.
    std::shared_ptr<ChGeneralizedEigenSolver> GetEigenSolver() const { return m_solver; }

    /// Run the two-state procedure on the system loaded with the reference loads, and solve the eigenvalue problem.
    /// Returns the number of load factors found. 'load_factors' is sorted by increasing distance from the shift; the
    /// columns of 'modes' are the buckling modes, in the velocity-level coordinates of the system and scaled to a
    /// largest component of 1.
    int Solve(ChSystem& sys, ChMatrixDynamic<>& modes, ChVectorDynamic<>& load_factors);

    /// Solve the eigenvalue problem for given matrices: the stiffness K0 at the reference state, the stress stiffness Ks
    /// of the reference loads and the constraint Jacobian Cq. Outputs as in Solve(ChSystem&, ...).
    int Solve(const ChSparseMatrix& K0, const ChSparseMatrix& Ks, const ChSparseMatrix& Cq, ChMatrixDynamic<>& modes, ChVectorDynamic<>& load_factors) const;

  protected:
    int m_num_modes;
    double m_shift;
    bool m_scale_Cq;
    std::shared_ptr<ChGeneralizedEigenSolver> m_solver;
};

/// @} chrono_physics

}  // end namespace chrono

#endif
