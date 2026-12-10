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
//
// Tests for ChModalAnalysisDamped frequency-balanced scaling on stiff
// lightly-damped systems (K ~ 1e9, M ~ 1e-2, Rayleigh beta = 1e-5) and empty
// assemblies, checked against exact damped natural frequencies and damping
// ratios.
//
// =============================================================================

#include <cmath>
#include <complex>
#include <vector>

#include "chrono/physics/ChAssembly.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChModalAnalysisDamped.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"
#include "chrono/utils/ChConstants.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

void CheckNormalizedDampedResidual(const ChSparseMatrix& K,
                                   const ChSparseMatrix& R,
                                   const ChSparseMatrix& M,
                                   const ChSparseMatrix& Cq,
                                   const ChMatrixDynamic<std::complex<double>>& eigvects,
                                   const ChVectorDynamic<std::complex<double>>& eigvals,
                                   double tol) {
    const int n = static_cast<int>(K.rows());
    const int m = static_cast<int>(Cq.rows());
    ASSERT_EQ(eigvects.rows(), 2 * n + m);

    for (int j = 0; j < eigvals.size(); j++) {
        const auto x = eigvects.col(j).topRows(n);
        const auto v = eigvects.col(j).segment(n, n);
        const auto mu = eigvects.col(j).bottomRows(m);
        const std::complex<double> lambda = eigvals(j);

        const double res_p = (v - lambda * x).norm() / std::max(1.0, v.norm() + std::abs(lambda) * x.norm());
        const double dyn_scale = (K * x).norm() + (R * v).norm() + std::abs(lambda) * (M * v).norm();
        const double res_v = (K * x + R * v + Cq.transpose() * mu + lambda * (M * v)).norm() / std::max(1.0, dyn_scale);
        const double res_c = (m > 0) ? (Cq * x).norm() / std::max(1.0, x.norm()) : 0.0;

        EXPECT_LT(res_p, tol) << "mode " << j;
        EXPECT_LT(res_v, tol) << "mode " << j;
        EXPECT_LT(res_c, tol) << "mode " << j;
    }
}

}  // namespace

TEST(ChModalAnalysisDamped, stiff_2dof_grounded_system) {
    const double mass = 1e-2;
    const double k1 = 1e5;
    const double k2 = 1e9;
    const double beta = 1e-5;

    // Grounded 2-DOF system represented with coordinate 0 constrained by Cq
    ChSparseMatrix K(3, 3), M(3, 3), Cq(1, 3);
    std::vector<Eigen::Triplet<double>> K_triplets = {
        {0, 0, k1}, {0, 1, -k1}, {1, 0, -k1}, {1, 1, k1 + k2}, {1, 2, -k2}, {2, 1, -k2}, {2, 2, k2},
    };
    std::vector<Eigen::Triplet<double>> M_triplets = {
        {0, 0, mass},
        {1, 1, mass},
        {2, 2, mass},
    };
    K.setFromTriplets(K_triplets.begin(), K_triplets.end());
    M.setFromTriplets(M_triplets.begin(), M_triplets.end());
    ChSparseMatrix R = K * beta;
    Cq.insert(0, 0) = 1.0;
    Cq.makeCompressed();

    // Analytic first (lightly-damped) mode from (m*w^2)^2 - (k1 + 2*k2)*(m*w^2) + k1*k2 = 0
    const double omega1 = std::sqrt(2.0 * k1 * k2 / (mass * (k1 + 2.0 * k2 + std::hypot(k1, 2.0 * k2))));
    const double fn1 = omega1 / CH_2PI;
    const double zeta1 = 0.5 * beta * omega1;
    const double fd1 = fn1 * std::sqrt(1.0 - zeta1 * zeta1);

    auto eigen_solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisDamped modal(1, 300.0, true, false, eigen_solver);
    modal.SetClipPositionCoords(false);

    ChMatrixDynamic<std::complex<double>> eigvects;
    ChVectorDynamic<std::complex<double>> eigvals;
    ChVectorDynamic<double> freq;
    ChVectorDynamic<double> damp_ratios;
    const int found = modal.Solve(K, R, M, Cq, eigvects, eigvals, freq, damp_ratios);
    ASSERT_EQ(found, 1);

    ChVectorDynamic<double> damped_freq;
    ChGeneralizedEigenSolver::GetDampedFrequencies(eigvals, damped_freq);

    EXPECT_NEAR(freq(0), fn1, 1e-4 * fn1);
    EXPECT_NEAR(damped_freq(0), fd1, 1e-4 * fd1);
    EXPECT_NEAR(damp_ratios(0), zeta1, 1e-4);
    CheckNormalizedDampedResidual(K, R, M, Cq, eigvects, eigvals, 1e-6);
}

TEST(ChModalAnalysisDamped, stiff_multidof_chain) {
    const int num_masses = 16;
    const int n = num_masses + 1;
    const double mass = 1e-2;
    const double stiffness = 1e9;
    const double beta = 2e-6;

    std::vector<Eigen::Triplet<double>> K_triplets;
    std::vector<Eigen::Triplet<double>> M_triplets;
    for (int i = 0; i < n; i++)
        M_triplets.push_back({i, i, mass});
    for (int i = 1; i < n; i++) {
        K_triplets.push_back({i - 1, i - 1, stiffness});
        K_triplets.push_back({i, i, stiffness});
        K_triplets.push_back({i - 1, i, -stiffness});
        K_triplets.push_back({i, i - 1, -stiffness});
    }

    ChSparseMatrix K(n, n), M(n, n), Cq(1, n);
    K.setFromTriplets(K_triplets.begin(), K_triplets.end());
    M.setFromTriplets(M_triplets.begin(), M_triplets.end());
    ChSparseMatrix R = K * beta;
    Cq.insert(0, 0) = 1.0;
    Cq.makeCompressed();

    // All modes are underdamped with beta = 2e-6 (modes 1..3 have zeta approx 0.030, 0.090, 0.149)
    const int num_modes = 3;
    auto eigen_solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisDamped modal(num_modes, 4000.0, true, false, eigen_solver);
    modal.SetClipPositionCoords(false);

    ChMatrixDynamic<std::complex<double>> eigvects;
    ChVectorDynamic<std::complex<double>> eigvals;
    ChVectorDynamic<double> freq;
    ChVectorDynamic<double> damp_ratios;
    const int found = modal.Solve(K, R, M, Cq, eigvects, eigvals, freq, damp_ratios);
    ASSERT_EQ(found, num_modes);

    ChVectorDynamic<double> damped_freq;
    ChGeneralizedEigenSolver::GetDampedFrequencies(eigvals, damped_freq);

    for (int j = 0; j < num_modes; j++) {
        const double theta = (2 * (j + 1) - 1) * CH_PI / (2 * num_masses + 1);
        const double omega = 2.0 * std::sqrt(stiffness / mass) * std::sin(theta / 2.0);
        const double fn = omega / CH_2PI;
        const double zeta = 0.5 * beta * omega;
        const double fd = fn * std::sqrt(1.0 - zeta * zeta);

        EXPECT_NEAR(freq(j), fn, 1e-4 * fn) << "mode " << j;
        EXPECT_NEAR(damped_freq(j), fd, 1e-4 * fd) << "mode " << j;
        EXPECT_NEAR(damp_ratios(j), zeta, 1e-4) << "mode " << j;
    }
    CheckNormalizedDampedResidual(K, R, M, Cq, eigvects, eigvals, 1e-6);
}

TEST(ChModalAnalysisDamped, stiff_assembly_and_empty_assembly) {
    // Empty assembly returns 0 cleanly
    {
        ChAssembly empty_assembly;
        ChModalAnalysisDamped modal(1, 100.0);
        ChMatrixDynamic<std::complex<double>> eigvects;
        ChVectorDynamic<std::complex<double>> eigvals;
        ChVectorDynamic<double> freq;
        ChVectorDynamic<double> damp_ratios;
        EXPECT_EQ(modal.Solve(empty_assembly, eigvects, eigvals, freq, damp_ratios), 0);
        EXPECT_EQ(eigvals.size(), 0);
    }

    // 2-DOF assembly of ChBody + ChLinkMatePrismatic + stiff ChLinkTSDA
    const double mass = 1e-2;
    const double k1 = 1e5;
    const double k2 = 1e9;
    const double beta = 1e-5;

    ChSystemSMC sys;
    auto assembly = chrono_types::make_shared<ChAssembly>();
    sys.Add(assembly);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    assembly->AddBody(ground);

    auto body1 = chrono_types::make_shared<ChBody>();
    body1->SetMass(mass);
    body1->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
    body1->SetPos(ChVector3d(0, 0, 1));
    assembly->AddBody(body1);

    auto body2 = chrono_types::make_shared<ChBody>();
    body2->SetMass(mass);
    body2->SetInertiaXX(ChVector3d(1e-3, 1e-3, 1e-3));
    body2->SetPos(ChVector3d(0, 0, 2));
    assembly->AddBody(body2);

    auto prism1 = chrono_types::make_shared<ChLinkMatePrismatic>();
    prism1->Initialize(body1, ground, false, ChVector3d(0, 0, 1), ChVector3d(0, 0, 1), VECT_Z, VECT_Z);
    assembly->AddLink(prism1);

    auto prism2 = chrono_types::make_shared<ChLinkMatePrismatic>();
    prism2->Initialize(body2, ground, false, ChVector3d(0, 0, 2), ChVector3d(0, 0, 2), VECT_Z, VECT_Z);
    assembly->AddLink(prism2);

    auto spring1 = chrono_types::make_shared<ChLinkTSDA>();
    spring1->SetSpringCoefficient(k1);
    spring1->SetDampingCoefficient(beta * k1);
    spring1->IsStiff(true);
    spring1->Initialize(body1, ground, false, ChVector3d(0, 0, 1), ChVector3d(0, 0, 0));
    assembly->AddLink(spring1);

    auto spring2 = chrono_types::make_shared<ChLinkTSDA>();
    spring2->SetSpringCoefficient(k2);
    spring2->SetDampingCoefficient(beta * k2);
    spring2->IsStiff(true);
    spring2->Initialize(body2, body1, false, ChVector3d(0, 0, 2), ChVector3d(0, 0, 1));
    assembly->AddLink(spring2);

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL);

    const double omega1 = std::sqrt(2.0 * k1 * k2 / (mass * (k1 + 2.0 * k2 + std::hypot(k1, 2.0 * k2))));
    const double fn1 = omega1 / CH_2PI;
    const double zeta1 = 0.5 * beta * omega1;
    const double fd1 = fn1 * std::sqrt(1.0 - zeta1 * zeta1);

    ChModalAnalysisDamped modal(1, 300.0);
    ChMatrixDynamic<std::complex<double>> eigvects;
    ChVectorDynamic<std::complex<double>> eigvals;
    ChVectorDynamic<double> freq;
    ChVectorDynamic<double> damp_ratios;
    const int found = modal.Solve(*assembly, eigvects, eigvals, freq, damp_ratios);
    ASSERT_EQ(found, 1);

    ChVectorDynamic<double> damped_freq;
    ChGeneralizedEigenSolver::GetDampedFrequencies(eigvals, damped_freq);

    EXPECT_NEAR(freq(0), fn1, 1e-4 * fn1);
    EXPECT_NEAR(damped_freq(0), fd1, 1e-4 * fd1);
    EXPECT_NEAR(damp_ratios(0), zeta1, 1e-4);
}
