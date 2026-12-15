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

#include <algorithm>
#include <cmath>
#include <limits>

#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/utils/ChConstants.h"

#include "chrono/solver/ChConstraintTwoGenericBoxed.h"
#include "chrono/solver/ChSolverADMM.h"

namespace chrono {

namespace {

void ComputeConstraintScaling(const std::vector<ChConstraint*>& mconstraints, int nc, ChVectorDynamic<>& S) {
    // Square root of the diagonal of N (mass-matrix contribution only).
    // Degenerate constraints with zero or negligible Schur complement keep unit scaling to avoid dividing by zero.
    S.setZero(nc);
    int d_i = 0;
    double Smax = 0.0;
    for (unsigned int ic = 0; ic < mconstraints.size(); ic++) {
        if (mconstraints[ic]->IsActive()) {
            double g_i = mconstraints[ic]->GetSchurComplement();
            double s_i = (std::isfinite(g_i) && g_i > 0.0) ? std::sqrt(g_i) : 0.0;
            S(d_i, 0) = s_i;
            Smax = std::max(Smax, s_i);
            ++d_i;
        }
    }
    const double floor_tol = std::numeric_limits<double>::epsilon() * Smax;
    for (int i = 0; i < nc; ++i) {
        if (!(S(i, 0) > floor_tol))
            S(i, 0) = 1.0;
    }
}

double ComputeBalancedUnscaledFactor(double r_prim_pre, double r_dual_pre, double max_factor) {
    if (r_dual_pre > 0.0)
        return std::sqrt(r_prim_pre / r_dual_pre);
    if (r_prim_pre > 0.0)
        return max_factor;
    return 1.0;
}

void SetPenaltyVector(const std::vector<ChConstraint*>& mconstraints, double rho_i, double rho_b, ChVectorDynamic<>& vrho) {
    vrho.setConstant(rho_i);
    int s_c = 0;
    for (unsigned int ic = 0; ic < mconstraints.size(); ic++) {
        if (mconstraints[ic]->IsActive()) {
            // Boxed constraints (e.g. ChConstraintTwoGenericBoxed) inherit Mode::LOCK,
            // but project onto finite multiplier bounds and need the adaptive penalty rho_i
            // rather than the small bilateral equality shortcut rho_b.
            if (mconstraints[ic]->GetMode() == ChConstraint::Mode::LOCK && dynamic_cast<const ChConstraintTwoGenericBoxed*>(mconstraints[ic]) == nullptr)
                vrho(s_c) = rho_b;
            s_c++;
        }
    }
}

std::vector<int> CollectBoxedIndices(const std::vector<ChConstraint*>& mconstraints) {
    std::vector<int> boxed_indices;
    int s_c = 0;
    for (unsigned int ic = 0; ic < mconstraints.size(); ic++) {
        if (mconstraints[ic]->IsActive()) {
            if (dynamic_cast<const ChConstraintTwoGenericBoxed*>(mconstraints[ic]) != nullptr)
                boxed_indices.push_back(s_c);
            s_c++;
        }
    }
    return boxed_indices;
}

void ProjectConstraints(ChSystemDescriptor& sysd, const ChVectorDynamic<>& S, bool precond, const std::vector<int>& boxed_indices, ChVectorDynamic<>& z) {
    if (!precond || boxed_indices.empty()) {
        sysd.ConstraintsProject(z);
        return;
    }

    // Boxed multiplier bounds [l_min, l_max] are defined in physical units, while z is scaled by 1/S.
    for (int idx : boxed_indices)
        z(idx) *= S(idx);
    sysd.ConstraintsProject(z);
    for (int idx : boxed_indices)
        z(idx) /= S(idx);
}

bool HasSameSparsityPattern(const ChSparseMatrix& prev, const ChSparseMatrix& curr) {
    if (!prev.isCompressed() || !curr.isCompressed())
        return false;
    if (prev.rows() == 0 || prev.rows() != curr.rows() || prev.cols() != curr.cols() || prev.nonZeros() != curr.nonZeros())
        return false;
    const auto outer_count = static_cast<size_t>(curr.outerSize() + 1);
    const auto nnz = static_cast<size_t>(curr.nonZeros());
    return std::equal(curr.outerIndexPtr(), curr.outerIndexPtr() + outer_count, prev.outerIndexPtr()) &&
           std::equal(curr.innerIndexPtr(), curr.innerIndexPtr() + nnz, prev.innerIndexPtr());
}

void AddConstraintDiagonalEntry(ChSparseMatrix& mat, int diag_idx, double delta) {
    if (mat.isCompressed()) {
        const int* outer = mat.outerIndexPtr();
        const int* inner = mat.innerIndexPtr();
        const int begin = outer[diag_idx];
        const int end = outer[diag_idx + 1];
        if (end > begin) {
            if (inner[end - 1] == diag_idx) {
                mat.valuePtr()[end - 1] += delta;
                return;
            }
            const int* it = std::lower_bound(inner + begin, inner + end, diag_idx);
            if (it != inner + end && *it == diag_idx) {
                mat.valuePtr()[it - inner] += delta;
                return;
            }
        }
    }
    mat.coeffRef(diag_idx, diag_idx) += delta;
}

}  // namespace

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChSolverADMM)

ChSolverADMM::ChSolverADMM()
    : r_prim(0),
      r_dual(0),
      precond(false),
      rho(0.1),
      rho_b(1e-9),
      sigma(1e-6),
      stepadjust_each(5),
      stepadjust_threshold(1.5),
      stepadjust_maxfactor(50),
      stepadjust_type(AdmmStepType::BALANCED_FAST),
      tol_prim(1e-6),
      tol_dual(1e-6),
      acceleration(AdmmAcceleration::BASIC) {
    LS_solver = chrono_types::make_shared<ChSolverSparseQR>();
}

ChSolverADMM::ChSolverADMM(std::shared_ptr<ChDirectSolverLS> my_LS_engine) : ChSolverADMM() {
    this->LS_solver = my_LS_engine;
}

double ChSolverADMM::Solve(ChSystemDescriptor& sysd) {
    switch (this->acceleration) {
        case AdmmAcceleration::BASIC:
            return _SolveBasic(sysd);
        case AdmmAcceleration::NESTEROV:
            return _SolveFast(sysd);
        default:
            return _SolveBasic(sysd);
    }
}

/// Performs basic ADMM, as in solve_kkt_ADMMbasic.m prototype

double ChSolverADMM::_SolveBasic(ChSystemDescriptor& sysd) {
    ChTimer m_timer_convert;
    ChTimer m_timer_factorize;
    ChTimer m_timer_solve;

    double rho_i = this->rho;

    std::vector<ChConstraint*>& mconstraints = sysd.GetConstraints();

    int nc = sysd.CountActiveConstraints();
    int nv = sysd.CountActiveVariables();

    if (nv == 0 && nc == 0) {
        r_prim = 0;
        r_dual = 0;
        m_iterations = 0;
        return 0;
    }

    ChVectorDynamic<> v(nv);

    // shortcut for the case of no constraints:
    if (nc == 0) {
        ChSparseMatrix H(nv, nv);
        ChVectorDynamic<> k(nv);

        m_timer_convert.start();

        // sysd.BuildSystemMatrix(0, &LS_solver->A(), 0, &LS_solver->b(), 0, 0, 0);
        // sysd.BuildSystemMatrix(0, &LS_solver->A(), 0, &LS_solver->b(), 0, 0, 0);
        // much faster to fill brand new sparse matrices??!!

        ChSparsityPatternLearner sparsity_pattern(nv, nv);
        sysd.BuildSystemMatrix(&sparsity_pattern, nullptr);
        sparsity_pattern.Apply(H);
        sysd.BuildSystemMatrix(&H, &k);
        H.makeCompressed();
        const bool same_pattern = HasSameSparsityPattern(LS_solver->A(), H);
        LS_solver->A().swap(H);
        LS_solver->b().swap(k);

        m_timer_convert.stop();
        if (verbose)
            std::cout << " Time for BuildSystemMatrix: << " << m_timer_convert.GetTimeSeconds() << "s" << std::endl;

        // v = H\k
        LS_solver->SetupCurrent(!same_pattern);
        LS_solver->SolveCurrent();

        // v = LS_solver->x();
        sysd.FromVectorToVariables(LS_solver->x());

        return 0;
    }

    ChVectorDynamic<> k(nv);
    k.setZero(nv);
    ChVectorDynamic<> b(nc);
    b.setZero(nc);

    ChSparseMatrix A(nv + nc, nv + nc);
    ChVectorDynamic<> B(nv + nc);
    // ChVectorDynamic<> X(nv+nc);

    ChVectorDynamic<> l(nc);
    ChVectorDynamic<> z(nc);
    ChVectorDynamic<> y(nc);

    ChVectorDynamic<> l_old(nc);
    ChVectorDynamic<> z_old(nc);
    ChVectorDynamic<> y_old(nc);

    sysd.BuildFbVector(k);
    sysd.BuildBiVector(b);

    if (!this->m_warm_start) {
        l.setZero();
        z.setZero();
        y.setZero();
    } else {
        ChSparseMatrix Cq(nc, nv);
        Cq.setZeroValues();
        ChSparseMatrix E(nc, nc);
        E.setZeroValues();
        sysd.PasteConstraintsJacobianMatrixInto(Cq);
        sysd.PasteComplianceMatrixInto(E);
        Cq.makeCompressed();
        E.makeCompressed();

        // warmstarted l:
        sysd.FromConstraintsToVector(l, false);

        // warmstarted v:
        // v = H\(k + D*l); // PERFORMANCE HIT, probably better reuse last v if possible..
        sysd.FromVariablesToVector(
            v, false);  // this works supposing that variables have been warmstarted with "v" too, otherwise:

        // warmstarted y:
        // the following correct only if r_dual was approx.=0. //// TODO  as parameter
        y = -(Cq * v - E * l + b);  //  dual residual exploiting the kkt form instead of - (N*l+r), faster!

        /*
        std::cout << "Y warmastarted:" << std::endl;
        for (int k = 0; k < std::min(y.rows(), 10); ++k)
            std::cout << "  " << y(k) << std::endl;
        */

        // warmstarted z:
        z = l;  //  warm start also this - should project? //// TODO  as parameter
        // sysd.ConstraintsProject(z);

        // y_hat  = y;   // only for spectral stepsize
    }

    ChVectorDynamic<> S(nc);

    if (this->precond == true) {
        // Compute diagonal values of N , only mass effect, neglecting stiffness for the moment, TODO
        //  g_i=[Cq_i]*[invM_i]*[Cq_i]'
        sysd.SchurComplementUpdateConstraints(true);

        // The vector with the square root of the diagonal of the N matrix
        ComputeConstraintScaling(mconstraints, nc, S);
        // Now we should scale Cq, E, b as
        // Cq = Cq*diag(S);
        // E = diag(S)*E*diag(S);

        // but to avoid storing Cq and E and assembly in A, we postpone this by scaling the entire A matrix later via a
        // IS*A*IS operation

        // b = diag(S)*b;
        b = b.cwiseProduct(S);

        // warm started values must be scaled too
        l = l.cwiseQuotient(S);  // from l to \breve{l}
        z = z.cwiseQuotient(S);
        y = y.cwiseProduct(S);

    } else {
        S.setConstant(1);
    }

    // vsigma = ones(nconstr,1)*sigma;
    ChVectorDynamic<> vsigma(nc);  // not needed
    vsigma.setConstant(this->sigma);

    // vrho = ones(nconstr,1)*rho;
    ChVectorDynamic<> vrho(nc);
    SetPenaltyVector(mconstraints, rho_i, rho_b, vrho);
    const std::vector<int> boxed_indices = this->precond ? CollectBoxedIndices(mconstraints) : std::vector<int>{};

    // FACTORIZATION
    //
    // A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];

    m_timer_convert.start();

    ChSparsityPatternLearner sparsity_pattern(nv + nc, nv + nc);
    sysd.BuildSystemMatrix(&sparsity_pattern, nullptr);
    for (int i = 0; i < nc; ++i)
        sparsity_pattern.SetElement(nv + i, nv + i, 1.0);
    sparsity_pattern.Apply(A);

    sysd.BuildSystemMatrix(&A, &B);  // A = [M, Cq'; Cq, E ];

    if (this->precond) {
        // the following is equivalent to having scaled
        // Cq = Cq*diag(S);
        // E = diag(S)*E*diag(S);
        ChVectorDynamic<> IS(nv + nc);
        IS << Eigen::VectorXd::Ones(nv), S;
        A = IS.asDiagonal() * A * IS.asDiagonal();
        B = IS.asDiagonal() * B;  // not needed? B here only factorization...
    }

    A.makeCompressed();
    for (int i = 0; i < nc; ++i)
        AddConstraintDiagonalEntry(A, nv + i, -(sigma + vrho(i)));  // A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];
    A.makeCompressed();

    const bool same_pattern = HasSameSparsityPattern(LS_solver->A(), A);
    LS_solver->A().swap(A);
    LS_solver->b().swap(B);

    m_timer_convert.stop();
    if (verbose)
        std::cout << " Time for BuildSystemMatrix: << " << m_timer_convert.GetTimeSeconds() << "s" << std::endl;

    m_timer_factorize.start();

    LS_solver->SetupCurrent(!same_pattern);  // LU decomposition ++++++++++++++++++++++++++++++++++++++

    m_timer_factorize.stop();
    if (verbose)
        std::cout << " Time for factorize : << " << m_timer_factorize.GetTimeSeconds() << "s" << std::endl;

    /*
    res_story.r_prim=zeros(1,1);
    res_story.r_dual_Nlry=zeros(1,1);
    res_story.r_dual=zeros(1,1);
    res_story.r_combined_pre=zeros(1,1);
    res_story.r_combined=zeros(1,1);
    res_story.r_deltal=zeros(1,1);
    res_story.r_rho=zeros(1,1);
    res_story.r_violation=zeros(1,1);
    */

    std::fill(violation_history.begin(), violation_history.end(), 0.0);
    std::fill(dlambda_history.begin(), dlambda_history.end(), 0.0);

    for (int iter = 0; iter < m_max_iterations; iter++) {
        // diagnostic
        l_old = l;
        z_old = z;
        y_old = y;

        // X   (lambda)

        // SOLVE LINEAR SYSTEM HERE
        // ckkt = -bkkt + (vsigma+vrho).*z - y;

        ChVectorDynamic<> ckkt = -b + (vsigma + vrho).cwiseProduct(z) - y;
        LS_solver->b() << k, ckkt;  // B = [k;ckkt];

        m_timer_solve.start();

        LS_solver->SolveCurrent();  // LU forward/backsolve ++++++++++++++++++++++++++++++++++++++

        m_timer_solve.stop();
        if (verbose)
            std::cout << " Time for solve : << " << m_timer_solve.GetTimeSeconds() << "s" << std::endl;

        // x = dA\B;      // A* x = B  with x = [v, -l]
        l = -LS_solver->x().block(nv, 0, nc, 1);
        v = LS_solver->x().block(0, 0, nv, 1);

        // Z

        //    z = project_orthogonal(l + y. / vrho, fric);
        z = l + y.cwiseQuotient(vrho);
        ProjectConstraints(sysd, S, this->precond, boxed_indices, z);

        // Y

        y = y + vrho.asDiagonal() * (l - z);

        // y_hat = y + vrho .* (l - z_old);

        // Compute residuals for tolerances

        r_prim = ((z - l).cwiseProduct(S)).lpNorm<Eigen::Infinity>();  // r_prim     = norm((z - l).*S, inf);
        double r_prim_pre = (z - l).lpNorm<Eigen::Infinity>();         // r_prim_pre = norm((z - l)   , inf);

        r_dual = (((z - z_old).cwiseProduct(vrho)).cwiseQuotient(S))
                     .lpNorm<Eigen::Infinity>();  // r_dual = norm((vrho.*(z - z_old)). / S, inf); % even faster!See
                                                  // book of Boyd.But coincides only for alpha = 1 !!!
        double r_dual_pre = ((z - z_old).cwiseProduct(vrho))
                                .lpNorm<Eigen::Infinity>();  // r_dual_pre     = norm((vrho.*(z - z_old))   ,inf);

        // r_combined = norm((z - l).*S, 2) + norm((z - z_old). / S, 2);% combined res.in original metric
        // r_combined_pre = norm((z - l), 2) + norm((z - z_old), 2);% combined res.in precond.metric

        /*
        res_story.r_prim(j) = r_prim;
        res_story.r_dual_Nlry(j) = r_dual_Nlry;
        res_story.r_dual(j) = r_dual;
        res_story.r_combined_pre(j) = r_combined_pre;
        res_story.r_combined(j) = r_combined;
        res_story.r_rho(j) = rho_i;
        res_story.r_deltal(j) = norm((l - l_old).*S, inf);% diagnostic
        */

        if (verbose)
            std::cout << "ADMM iter=" << iter << " prim=" << r_prim << " dual=" << r_dual << "  rho=" << rho_i
                      << "  tols=" << this->tol_prim << " " << this->tol_dual << "" << std::endl;

        // For recording into violation history, if debugging
        if (this->record_violation_history) {
            // combined residual
            double r_combined = ((z - l).cwiseProduct(S)).norm() + ((z - z_old).cwiseQuotient(S)).norm();
            AtIterationEnd(r_combined, (l - l_old).norm(), iter);
        }

        // Termination:
        if ((r_prim < this->tol_prim) && (r_dual < this->tol_dual)) {
            if (verbose)
                std::cout << "ADMM converged ok! at iter=" << iter << std::endl;
            break;
        }

        // once in a while update the rho step parameter
        if (this->stepadjust_each > 0 && iter > 0 && (iter % this->stepadjust_each) == 0) {
            double rhofactor = 1;  // default do not shrink / enlarge

            if (this->stepadjust_type == AdmmStepType::NONE) {
                rhofactor = 1.;
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_UNSCALED) {
                rhofactor = ComputeBalancedUnscaledFactor(r_prim_pre, r_dual_pre, this->stepadjust_maxfactor);
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_FAST) {
                double r_prim_scaled =
                    r_prim_pre / (std::max(z.lpNorm<Eigen::Infinity>(), l.lpNorm<Eigen::Infinity>()) +
                                  1e-10);  // maybe norm(l, inf) very similar to norm(z, inf)
                double r_dual_scaled =
                    r_dual_pre /
                    (y.lpNorm<Eigen::Infinity>() +
                     1e-10);  //  as in "ADMM Penalty Parameter Selection by Residual Balancing", Brendt Wohlberg
                rhofactor = std::sqrt(r_prim_scaled / (r_dual_scaled + 1e-10));
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_RANGE) {
                double r_prim_scaled = r_prim / this->tol_prim;
                double r_dual_scaled = r_dual / this->tol_dual;
                rhofactor = std::sqrt(r_prim_scaled / (r_dual_scaled + 1e-10));
            }

            // safeguards against extreme shrinking
            if (rhofactor < 1.0 / this->stepadjust_maxfactor) {
                rhofactor = 1.0 / this->stepadjust_maxfactor;
            }
            if (rhofactor > this->stepadjust_maxfactor) {
                rhofactor = this->stepadjust_maxfactor;
            }

            if ((rhofactor > this->stepadjust_threshold) || (rhofactor < 1.0 / this->stepadjust_threshold)) {
                ChTimer m_timer_refactorize;
                m_timer_refactorize.start();

                // Avoid rebuilding all sparse matrix: shift diagonal entries directly in one pass
                const ChVectorDynamic<> vrho_old = vrho;

                // Update rho
                rho_i = rho_i * rhofactor;

                SetPenaltyVector(mconstraints, rho_i, rho_b, vrho);

                // UPDATE FACTORIZATION
                //
                //  A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];
                //
                // Old diagonal held -(sigma + vrho_old(i)); update by vrho_old(i) - vrho(i).
                for (int i = 0; i < nc; ++i)
                    AddConstraintDiagonalEntry(LS_solver->A(), nv + i, vrho_old(i) - vrho(i));

                // Only diagonal values changed, so refactorize without a new analysis of the sparsity pattern
                LS_solver->SetupCurrent(false);  // LU decomposition ++++++++++++++++++++++++++++++++++++++

                m_timer_refactorize.stop();
                if (verbose)
                    std::cout << " Time for re-factorize : << " << m_timer_refactorize.GetTimeSeconds() << "s"
                              << std::endl;
            }

        }  // end step adjust

        m_iterations = iter;

    }  // end iteration

    l = l.cwiseProduct(S);

    /*
    std::cout << "Y resulting:" << std::endl;
        for (int k = 0; k < std::min(y.rows(), 10); ++k)
            std::cout << "  " << y(k) << std::endl;
    */

    sysd.FromVectorToConstraints(l);
    sysd.FromVectorToVariables(v);

    return r_dual;
}

/// Performs ADMM with Nesterov acceleration, as in solve_kkt_ADMMfast.m prototype

double ChSolverADMM::_SolveFast(ChSystemDescriptor& sysd) {
    // For Nesterov:
    double nalpha = 1.0;
    double c_k = 1e10;
    double eta = 0.9999;

    ChTimer m_timer_convert;
    ChTimer m_timer_factorize;
    ChTimer m_timer_solve;

    double rho_i = this->rho;

    std::vector<ChConstraint*>& mconstraints = sysd.GetConstraints();

    int nc = sysd.CountActiveConstraints();
    int nv = sysd.CountActiveVariables();

    if (nv == 0 && nc == 0) {
        r_prim = 0;
        r_dual = 0;
        m_iterations = 0;
        return 0;
    }

    ChVectorDynamic<> v(nv);

    // shortcut for the case of no constraints:
    if (nc == 0) {
        ChSparseMatrix H(nv, nv);
        ChVectorDynamic<> k(nv);

        m_timer_convert.start();

        ChSparsityPatternLearner sparsity_pattern(nv, nv);
        sysd.BuildSystemMatrix(&sparsity_pattern, 0);
        sparsity_pattern.Apply(H);
        sysd.BuildSystemMatrix(&H, &k);
        H.makeCompressed();
        const bool same_pattern = HasSameSparsityPattern(LS_solver->A(), H);
        LS_solver->A().swap(H);
        LS_solver->b().swap(k);

        m_timer_convert.stop();
        if (verbose)
            std::cout << " Time for BuildSystemMatrix: << " << m_timer_convert.GetTimeSeconds() << "s" << std::endl;

        // v = H\k
        LS_solver->SetupCurrent(!same_pattern);
        LS_solver->SolveCurrent();

        // v = LS_solver->x();
        sysd.FromVectorToVariables(LS_solver->x());

        return 0;
    }

    ChVectorDynamic<> k(nv);
    k.setZero(nv);
    ChVectorDynamic<> b(nc);
    b.setZero(nc);

    ChSparseMatrix A(nv + nc, nv + nc);
    ChVectorDynamic<> B(nv + nc);

    ChVectorDynamic<> l(nc);
    ChVectorDynamic<> z(nc);
    ChVectorDynamic<> y(nc);

    ChVectorDynamic<> l_old(nc);
    ChVectorDynamic<> z_old(nc);
    ChVectorDynamic<> y_old(nc);
    ChVectorDynamic<> v_old(nv);

    sysd.BuildFbVector(k);
    sysd.BuildBiVector(b);

    if (!this->m_warm_start) {
        l.setZero();
        z.setZero();
        y.setZero();

        ///// TODO or just accept approximation?
        // v = M\(k + D*l); % PERFORMANCE HIT, only needed if truncating Nesterov before convergence
        v.setZero();  // enough approx? or better sysd.FromVariablesToVector(v, false); ?
    } else {
        ChSparseMatrix Cq(nc, nv);
        Cq.setZeroValues();
        ChSparseMatrix E(nc, nc);
        E.setZeroValues();
        sysd.PasteConstraintsJacobianMatrixInto(Cq);
        sysd.PasteComplianceMatrixInto(E);
        Cq.makeCompressed();
        E.makeCompressed();

        // warmstarted l:
        sysd.FromConstraintsToVector(l, false);

        // warmstarted v:
        // v = H\(k + D*l); // PERFORMANCE HIT, probably better reuse last v if possible..
        sysd.FromVariablesToVector(
            v, false);  // this works supposing that variables have been warmstarted with "v" too, otherwise:

        // warmstarted y:
        // the following correct only if r_dual was approx.=0. //// TODO  as parameter
        y = -(Cq * v - E * l + b);  //  dual residual exploiting the kkt form instead of - (N*l+r), faster!

        /*
        std::cout << "Y warmastarted:" << std::endl;
        for (int k = 0; k < std::min(y.rows(), 10); ++k)
            std::cout << "  " << y(k) << std::endl;
        */

        // warmstarted z:
        z = l;  //  warm start also this - should project? //// TODO  as parameter
        // sysd.ConstraintsProject(z);
    }

    ChVectorDynamic<> S(nc);

    if (this->precond == true) {
        // Compute diagonal values of N , only mass effect, neglecting stiffness for the moment, TODO
        //  g_i=[Cq_i]*[invM_i]*[Cq_i]'
        sysd.SchurComplementUpdateConstraints(true);

        // The vector with the square root of the diagonal of the N matrix
        ComputeConstraintScaling(mconstraints, nc, S);
        // Now we should scale Cq, E, b as
        // Cq = Cq*diag(S);
        // E = diag(S)*E*diag(S);

        // but to avoid storing Cq and E and assembly in A, we postpone this by scaling the entire A matrix later via a
        // IS*A*IS operation

        // b = diag(S)*b;
        b = b.cwiseProduct(S);

        // warm started values must be scaled too
        l = l.cwiseQuotient(S);  // from l to \breve{l}
        z = z.cwiseQuotient(S);
        y = y.cwiseProduct(S);

    } else {
        S.setConstant(1);
    }

    // vsigma = ones(nconstr,1)*sigma;
    ChVectorDynamic<> vsigma(nc);  // not needed
    vsigma.setConstant(this->sigma);

    // vrho = ones(nconstr,1)*rho;
    ChVectorDynamic<> vrho(nc);
    SetPenaltyVector(mconstraints, rho_i, rho_b, vrho);
    const std::vector<int> boxed_indices = this->precond ? CollectBoxedIndices(mconstraints) : std::vector<int>{};

    // FACTORIZATION
    //
    // A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];

    m_timer_convert.start();

    ChSparsityPatternLearner sparsity_pattern(nv + nc, nv + nc);
    sysd.BuildSystemMatrix(&sparsity_pattern, nullptr);
    for (int i = 0; i < nc; ++i)
        sparsity_pattern.SetElement(nv + i, nv + i, 1.0);
    sparsity_pattern.Apply(A);

    sysd.BuildSystemMatrix(&A, &B);  // A = [M, Cq'; Cq, E ];

    if (this->precond) {
        // the following is equivalent to having scaled
        // Cq = Cq*diag(S);
        // E = diag(S)*E*diag(S);
        ChVectorDynamic<> IS(nv + nc);
        IS << Eigen::VectorXd::Ones(nv), S;
        A = IS.asDiagonal() * A * IS.asDiagonal();
        B = IS.asDiagonal() * B;  // not needed? B here only factorization...
    }

    A.makeCompressed();
    for (int i = 0; i < nc; ++i)
        AddConstraintDiagonalEntry(A, nv + i, -(sigma + vrho(i)));  // A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];
    A.makeCompressed();

    const bool same_pattern = HasSameSparsityPattern(LS_solver->A(), A);
    LS_solver->A().swap(A);
    LS_solver->b().swap(B);

    m_timer_convert.stop();
    if (verbose)
        std::cout << " Time for BuildSystemMatrix: << " << m_timer_convert.GetTimeSeconds() << "s" << std::endl;

    m_timer_factorize.start();

    LS_solver->SetupCurrent(!same_pattern);  // LU decomposition ++++++++++++++++++++++++++++++++++++++

    m_timer_factorize.stop();
    if (verbose)
        std::cout << " Time for factorize : << " << m_timer_factorize.GetTimeSeconds() << "s" << std::endl;

    /*
    res_story.r_prim=zeros(1,1);
    res_story.r_dual_Nlry=zeros(1,1);
    res_story.r_dual=zeros(1,1);
    res_story.r_combined_pre=zeros(1,1);
    res_story.r_combined=zeros(1,1);
    res_story.r_deltal=zeros(1,1);
    res_story.r_rho=zeros(1,1);
    res_story.r_violation=zeros(1,1);
    */

    for (int iter = 0; iter < m_max_iterations; iter++) {
        // diagnostic
        l_old = l;
        z_old = z;
        y_old = y;
        v_old = v;

        // Z  u

        // z = project_orthogonal( l + y./vrho,  fric);
        z = l + y.cwiseQuotient(vrho);
        ProjectConstraints(sysd, S, this->precond, boxed_indices, z);

        // X   (lambda)

        // SOLVE LINEAR SYSTEM HERE
        // ckkt = -bkkt + (vsigma+vrho).*z - y;

        ChVectorDynamic<> ckkt = -b + (vsigma + vrho).cwiseProduct(z) - y;
        LS_solver->b() << k, ckkt;  // B = [k;ckkt];

        m_timer_solve.start();

        LS_solver->SolveCurrent();  // LU forward/backsolve ++++++++++++++++++++++++++++++++++++++

        m_timer_solve.stop();
        if (verbose)
            std::cout << " Time for solve : << " << m_timer_solve.GetTimeSeconds() << "s" << std::endl;

        // x = dA\B;      // A* x = B  with x = [v, -l]
        l = -LS_solver->x().block(nv, 0, nc, 1);
        v = LS_solver->x().block(0, 0, nv, 1);

        // Y

        y = y + vrho.asDiagonal() * (l - z);

        // Compute residuals for tolerances
        /*
        r_prim         = norm((z-l).*S, inf);
        r_prim_pre     = norm((z-l)   , inf);
        r_dual_Nlry    = norm((D'*v-E*l+bkkt+y)./S,inf); % dual residual exploiting the kkt form instead of
        (N*l+r+y)./S, faster! r_dual_Nlry_pre= norm((D'*v-E*l+bkkt+y)   ,inf); % note: does not coincide with r_dual as
        in plain ADMM, discover why r_dual         = norm((vrho.*(l-l_old))./S,inf); % for order is Z-X-Y , different
        than in plain ADMM X-Z-Y - BUT NOT AFTER NESTEROV CORRECTION! r_dual_pre     = norm((vrho.*(l-l_old))   ,inf);
        r_combined     = norm((z-l).*S, 2) +  norm((l-l_old).*S, 2); % combined res. in original metric
        r_combined_pre = norm((z-l)   , 2) +  norm((l-l_old)    ,2); % combined res. in precond.metric
        */
        r_prim = ((z - l).cwiseProduct(S)).lpNorm<Eigen::Infinity>();  // r_prim     = norm((z - l).*S, inf);
        double r_prim_pre = (z - l).lpNorm<Eigen::Infinity>();         // r_prim_pre = norm((z - l)   , inf);

        r_dual = (((l - l_old).cwiseProduct(vrho)).cwiseQuotient(S))
                     .lpNorm<Eigen::Infinity>();  // r_dual = norm((vrho.*(l - l_old)). / S, inf); % even faster!See
                                                  // book of Boyd.But coincides only for alpha = 1 !!!
        double r_dual_pre = ((l - l_old).cwiseProduct(vrho))
                                .lpNorm<Eigen::Infinity>();  // r_dual_pre     = norm((vrho.*(l - l_old))   ,inf);

        // r_combined = norm((z - l).*S, 2) + norm((l - l_old). / S, 2);% combined res.in original metric
        // r_combined_pre = norm((z - l), 2) + norm((l - l_old), 2);% combined res.in precond.metric

        if (verbose)
            std::cout << "ADMMfast iter=" << iter << " prim=" << r_prim << " dual=" << r_dual << "  rho=" << rho_i
                      << " alpha=" << nalpha << "  tols=" << this->tol_prim << " " << this->tol_dual << std::endl;

        // For recording into violation history, if debugging
        if (this->record_violation_history) {
            // combined residual
            // double r_combined = ((z - l).cwiseProduct(S)).norm() + ((l - l_old).cwiseQuotient(S)).norm();
            // double r_combined_pre = (z - l).norm() + (l - l_old).norm(); //combined res.in precond.metric
            double c_k_p = (1 / rho) * (y - y_old).norm() + rho * (l - l_old).norm();
            AtIterationEnd(c_k_p, (l - l_old).norm(), iter);
        }

        // Termination:
        if ((r_prim < this->tol_prim) && (r_dual < this->tol_dual)) {
            if (verbose)
                std::cout << "ADMMfast converged ok! at iter=" << iter << std::endl;
            break;
        }

        // Nesterov acceleration
        if (iter > 1) {
            double c_k_p = (1 / rho) * (y - y_old).norm() + rho * (l - l_old).norm();
            if (c_k_p < eta * c_k) {
                double nalpha_p = (1.0 + std::sqrt(1.0 + 4 * std::pow(nalpha, 2))) / (2.0);
                l = l + ((nalpha - 1.0) / (nalpha_p)) * (l - l_old);
                v = v + ((nalpha - 1.0) / (nalpha_p)) * (v - v_old);  // trick to avoid recomputing it at the end
                y = y + ((nalpha - 1.0) / (nalpha_p)) * (y - y_old);
                nalpha = nalpha_p;
                c_k = c_k_p;
            } else {
                if (verbose)
                    std::cout << "ADMMfast Nesterov restart." << iter << std::endl;
                nalpha = 1.0;
                c_k = (1 / eta) * c_k_p;
            }
        }

        // once in a while update the rho step parameter
        if (this->stepadjust_each > 0 && iter > 0 && (iter % this->stepadjust_each) == 0) {
            double rhofactor = 1;  // default do not shrink / enlarge

            if (this->stepadjust_type == AdmmStepType::NONE) {
                rhofactor = 1.;
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_UNSCALED) {
                rhofactor = ComputeBalancedUnscaledFactor(r_prim_pre, r_dual_pre, this->stepadjust_maxfactor);
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_FAST) {
                double r_prim_scaled =
                    r_prim_pre / (std::max(z.lpNorm<Eigen::Infinity>(), l.lpNorm<Eigen::Infinity>()) +
                                  1e-10);  // maybe norm(l, inf) very similar to norm(z, inf)
                double r_dual_scaled =
                    r_dual_pre /
                    (y.lpNorm<Eigen::Infinity>() +
                     1e-10);  //  as in "ADMM Penalty Parameter Selection by Residual Balancing", Brendt Wohlberg
                rhofactor = std::sqrt(r_prim_scaled / (r_dual_scaled + 1e-10));
            }

            if (this->stepadjust_type == AdmmStepType::BALANCED_RANGE) {
                double r_prim_scaled = r_prim / this->tol_prim;
                double r_dual_scaled = r_dual / this->tol_dual;
                rhofactor = std::sqrt(r_prim_scaled / (r_dual_scaled + 1e-10));
            }

            // safeguards against extreme shrinking
            if (rhofactor < 1.0 / this->stepadjust_maxfactor) {
                rhofactor = 1.0 / this->stepadjust_maxfactor;
            }
            if (rhofactor > this->stepadjust_maxfactor) {
                rhofactor = this->stepadjust_maxfactor;
            }

            if ((rhofactor > this->stepadjust_threshold) || (rhofactor < 1.0 / this->stepadjust_threshold)) {
                ChTimer m_timer_refactorize;
                m_timer_refactorize.start();

                // Avoid rebuilding all sparse matrix: shift diagonal entries directly in one pass
                const ChVectorDynamic<> vrho_old = vrho;

                // Update rho
                rho_i = rho_i * rhofactor;

                SetPenaltyVector(mconstraints, rho_i, rho_b, vrho);

                // UPDATE FACTORIZATION
                //
                //  A = [M, Cq'; Cq, -diag(vsigma+vrho) + E ];
                //
                // Old diagonal held -(sigma + vrho_old(i)); update by vrho_old(i) - vrho(i).
                for (int i = 0; i < nc; ++i)
                    AddConstraintDiagonalEntry(LS_solver->A(), nv + i, vrho_old(i) - vrho(i));

                // Only diagonal values changed, so refactorize without a new analysis of the sparsity pattern
                LS_solver->SetupCurrent(false);  // LU decomposition ++++++++++++++++++++++++++++++++++++++

                m_timer_refactorize.stop();
                if (verbose)
                    std::cout << " Time for re-factorize : << " << m_timer_refactorize.GetTimeSeconds() << "s"
                              << std::endl;
            }

        }  // end step adjust

        m_iterations = iter;

    }  // end iteration

    l = l.cwiseProduct(S);

    /*
    std::cout << "Y resulting:" << std::endl;
        for (int k = 0; k < std::min(y.rows(), 10); ++k)
            std::cout << "  " << y(k) << std::endl;
    */

    sysd.FromVectorToConstraints(l);
    sysd.FromVectorToVariables(v);

    return r_dual;
}

//////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////

class ChSolverADMM_StepType_enum_mapper : public ChSolverADMM {
  public:
    CH_ENUM_MAPPER_BEGIN(AdmmStepType);
    CH_ENUM_VAL(NONE);
    CH_ENUM_VAL(BALANCED_UNSCALED);
    CH_ENUM_VAL(BALANCED_FAST);
    CH_ENUM_VAL(BALANCED_RANGE);
    CH_ENUM_MAPPER_END(AdmmStepType);
};

void ChSolverADMM::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChSolverADMM>();
    // serialize parent class
    ChIterativeSolverVI::ArchiveOut(archive_out);
    // serialize all member data:
    archive_out << CHNVP(precond);
    archive_out << CHNVP(rho);
    archive_out << CHNVP(rho_b);
    archive_out << CHNVP(sigma);
    archive_out << CHNVP(stepadjust_each);
    archive_out << CHNVP(stepadjust_threshold);
    archive_out << CHNVP(stepadjust_maxfactor);
    archive_out << CHNVP(tol_prim);
    archive_out << CHNVP(tol_dual);
    ChSolverADMM_StepType_enum_mapper::AdmmStepType_mapper mmapper;
    archive_out << CHNVP(mmapper(this->stepadjust_type), "stepadjust_type");
}

void ChSolverADMM::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    /*int version =*/archive_in.VersionRead<ChSolverADMM>();
    // deserialize parent class
    ChIterativeSolverVI::ArchiveIn(archive_in);
    // stream in all member data:
    archive_in >> CHNVP(precond);
    archive_in >> CHNVP(rho);
    archive_in >> CHNVP(rho_b);
    archive_in >> CHNVP(sigma);
    archive_in >> CHNVP(stepadjust_each);
    archive_in >> CHNVP(stepadjust_threshold);
    archive_in >> CHNVP(stepadjust_maxfactor);
    archive_in >> CHNVP(tol_prim);
    archive_in >> CHNVP(tol_dual);
    ChSolverADMM_StepType_enum_mapper::AdmmStepType_mapper mmapper;
    archive_in >> CHNVP(mmapper(this->stepadjust_type), "stepadjust_type");
}

}  // end namespace chrono
