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

#include <algorithm>
#include <cmath>
#include <complex>
#include <list>
#include <numeric>
#include <vector>

#include "chrono/physics/ChBucklingAnalysis.h"
#include "chrono/physics/ChSystem.h"
#include "chrono/timestepper/ChStaticAnalysis.h"

namespace chrono {

namespace {

// Static analysis that leaves the state unchanged. Running it through ChSystem::DoStaticAnalysis initializes the
// system, updates it and prepares its descriptor, as needed to assemble its matrices.
class ChStaticNoAnalysis : public ChStaticAnalysis {
  private:
    virtual void StaticAnalysis() override {}
};

}  // end namespace

ChBucklingAnalysis::ChBucklingAnalysis(int num_modes, std::shared_ptr<ChGeneralizedEigenSolver> solver) : m_num_modes(num_modes), m_shift(0), m_scale_Cq(true), m_solver(solver) {}

int ChBucklingAnalysis::Solve(ChSystem& sys, ChMatrixDynamic<>& modes, ChVectorDynamic<>& load_factors) {
    // Stiffness at the reference state
    ChStaticNoAnalysis setup;
    sys.DoStaticAnalysis(setup);
    ChSparseMatrix K0;
    sys.GetStiffnessMatrix(K0);

    // Pre-buckling state: linear static analysis under the reference loads
    sys.DoStaticLinear();

    // Stiffness at the pre-buckling state; its change is the stress stiffness of the reference loads
    ChSparseMatrix K1;
    ChSparseMatrix Cq;
    sys.GetStiffnessMatrix(K1);
    sys.GetConstraintJacobianMatrix(Cq);
    ChSparseMatrix Ks = K1 - K0;

    return Solve(K0, Ks, Cq, modes, load_factors);
}

int ChBucklingAnalysis::Solve(const ChSparseMatrix& K0, const ChSparseMatrix& Ks, const ChSparseMatrix& Cq, ChMatrixDynamic<>& modes, ChVectorDynamic<>& load_factors) const {
    using ScalarType = ChGeneralizedEigenSolver::ScalarType;

    const int n_vars = static_cast<int>(K0.rows());

    // A = [-K0 -Cq'; -Cq 0],  B = [Ks 0; 0 0]:  A x = lambda B x  <=>  (K0 + lambda Ks) x + Cq' mu = 0, Cq x = 0
    ChSparseMatrix A;
    ChSparseMatrix B;
    ChGeneralizedEigenSolver::BuildUndampedSystem(Ks, K0, Cq, A, B, m_scale_Cq);

    std::list<std::pair<int, ScalarType>> eig_requests;
    eig_requests.push_back(std::make_pair(m_num_modes, ScalarType(m_shift, 0)));

    ChMatrixDynamic<ScalarType> eigvects;
    ChVectorDynamic<ScalarType> eigvals;
    int found = SolveEigenProblem(*m_solver, A, B, eigvects, eigvals, eig_requests, false, n_vars);
    found = std::min(found, static_cast<int>(eigvals.size()));

    // The load factors are real for a symmetric stress stiffness: keep the real parts, sorted by distance from the
    // shift. Infinite eigenvalues (motions that the reference loads do not stress) are not load factors.
    std::vector<int> order;
    for (int i = 0; i < found; i++) {
        if (std::isfinite(eigvals(i).real()) && std::isfinite(eigvals(i).imag()))
            order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return std::abs(eigvals(a).real() - m_shift) < std::abs(eigvals(b).real() - m_shift); });

    const int num_found = static_cast<int>(order.size());
    load_factors.resize(num_found);
    modes.resize(n_vars, num_found);
    for (int k = 0; k < num_found; k++) {
        int i = order[k];
        load_factors(k) = eigvals(i).real();

        // Rotate the eigenvector so that its largest component is real, and scale that component to 1
        Eigen::Index imax = 0;
        eigvects.col(i).cwiseAbs().maxCoeff(&imax);
        ScalarType pivot = eigvects(imax, i);
        if (std::abs(pivot) > 0)
            modes.col(k) = (eigvects.col(i) / pivot).real();
        else
            modes.col(k).setZero();
    }

    return num_found;
}

}  // end namespace chrono
