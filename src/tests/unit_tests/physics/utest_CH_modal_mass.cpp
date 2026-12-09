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
// Test for the generalized (modal) masses computed by ChModalAnalysis.
//
// A fixed-free chain of N equal masses m joined by equal springs k has the modes
//   phi_i = sin(i * theta_j),  theta_j = (2j - 1) * pi / (2N + 1),  i = 1..N
// with natural frequencies w_j = 2 * sqrt(k / m) * sin(theta_j / 2) and modal masses
//   phi^T * M * phi = m * sum_i sin^2(i * theta_j) = m * (2N + 1) / 4.
//
// =============================================================================

#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChModalAnalysisUndamped.h"
#include "chrono/solver/ChGeneralizedEigenSolverSym.h"
#include "chrono/utils/ChConstants.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

const int num_masses = 40;
const double mass = 2.0;
const double stiffness = 1000.0;

// Mass and stiffness matrices of the chain, with coordinate 0 the grounded end (removed by the constraint Cq).
void BuildChain(ChSparseMatrix& K, ChSparseMatrix& M, ChSparseMatrix& Cq) {
    int n = num_masses + 1;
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
    K.resize(n, n);
    K.setFromTriplets(K_triplets.begin(), K_triplets.end());
    M.resize(n, n);
    M.setFromTriplets(M_triplets.begin(), M_triplets.end());
    Cq.resize(1, n);
    Cq.insert(0, 0) = 1.0;
    Cq.makeCompressed();
}

double Theta(int mode) {
    return (2 * (mode + 1) - 1) * CH_PI / (2 * num_masses + 1);
}

}  // namespace

// The modes of the undamped analysis are mass-normalized, and the masses of the analytic shapes are m * (2N + 1) / 4.
TEST(ChModalAnalysis, modal_masses_spring_mass_chain) {
    ChSparseMatrix K, M, Cq;
    BuildChain(K, M, Cq);

    const int num_modes = 4;
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverLanczos> modal_solver(num_modes, 1e-3);
    ChMatrixDynamic<double> eigvects;
    ChVectorDynamic<double> eigvals;
    ChVectorDynamic<double> freq;
    ASSERT_EQ(modal_solver.Solve(K, M, Cq, eigvects, eigvals, freq), num_modes);

    // analytic shapes, unscaled
    ChMatrixDynamic<double> shapes(num_masses + 1, num_modes);
    for (int j = 0; j < num_modes; j++) {
        shapes(0, j) = 0;
        for (int i = 1; i <= num_masses; i++)
            shapes(i, j) = std::sin(i * Theta(j));
    }
    const double analytic_mass = mass * (2 * num_masses + 1) / 4.0;

    ChVectorDynamic<double> masses;
    ChModalAnalysis::ComputeModalMasses(M, shapes, masses);
    ASSERT_EQ(masses.size(), num_modes);
    for (int j = 0; j < num_modes; j++)
        EXPECT_NEAR(masses(j), analytic_mass, 1e-10 * analytic_mass);

    // solver modes: analytic frequencies, unit modal masses, hence tip amplitude |sin(N theta)| / sqrt(analytic mass)
    ChModalAnalysis::ComputeModalMasses(M, eigvects, masses);
    ASSERT_EQ(masses.size(), num_modes);
    for (int j = 0; j < num_modes; j++) {
        double w = 2 * std::sqrt(stiffness / mass) * std::sin(Theta(j) / 2);
        EXPECT_NEAR(freq(j), w / CH_2PI, 1e-6 * w / CH_2PI);
        EXPECT_NEAR(masses(j), 1.0, 1e-10);
        double tip = std::abs(std::sin(num_masses * Theta(j))) / std::sqrt(analytic_mass);
        EXPECT_NEAR(std::abs(eigvects(num_masses, j)), tip, 1e-4 * tip);
    }

    // complex shapes: the modal mass scales with |c|^2 and does not depend on the phase
    const std::complex<double> c(1.2, 1.6);  // |c| = 2
    ChMatrixDynamic<std::complex<double>> shapes_complex = shapes.cast<std::complex<double>>() * c;
    ChModalAnalysis::ComputeModalMasses(M, shapes_complex, masses);
    for (int j = 0; j < num_modes; j++)
        EXPECT_NEAR(masses(j), 4 * analytic_mass, 1e-10 * analytic_mass);

    // rows beyond the size of the mass matrix (e.g. Lagrange multipliers of unclipped eigenvectors) are ignored
    ChMatrixDynamic<double> shapes_extended(num_masses + 3, num_modes);
    shapes_extended.topRows(num_masses + 1) = shapes;
    shapes_extended.bottomRows(2).setConstant(100.0);
    ChModalAnalysis::ComputeModalMasses(M, shapes_extended, masses);
    for (int j = 0; j < num_modes; j++)
        EXPECT_NEAR(masses(j), analytic_mass, 1e-10 * analytic_mass);
}

// The mass matrix of an assembly holds the mass and the inertia (in body coordinates) of each free body.
TEST(ChModalAnalysis, modal_masses_assembly) {
    ChSystemNSC sys;

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    const double m1 = 3.0;
    const ChVector3d J1(0.2, 0.3, 0.4);
    auto body1 = chrono_types::make_shared<ChBody>();
    body1->SetMass(m1);
    body1->SetInertiaXX(J1);
    sys.AddBody(body1);

    const double m2 = 5.0;
    const ChVector3d J2(0.6, 0.7, 0.8);
    auto body2 = chrono_types::make_shared<ChBody>();
    body2->SetMass(m2);
    body2->SetInertiaXX(J2);
    body2->SetPos(ChVector3d(1, 0, 0));
    sys.AddBody(body2);

    // velocity-level coordinates of the free bodies: linear velocity, then angular velocity in body coordinates
    ChMatrixDynamic<double> shapes(12, 2);
    shapes.col(0) << 1, 2, 3, 0.5, -1, 2, 0, 0, 0, 0, 0, 0;
    shapes.col(1) << 0, 0, 0, 0, 0, 0, -1, 1, 0.5, 1, 2, -3;
    double expected0 = m1 * (1 + 4 + 9) + J1.x() * 0.25 + J1.y() * 1 + J1.z() * 4;
    double expected1 = m2 * (1 + 1 + 0.25) + J2.x() * 1 + J2.y() * 4 + J2.z() * 9;

    ChVectorDynamic<double> masses;
    ChModalAnalysis::ComputeModalMasses(sys.GetAssembly(), shapes, masses);
    ASSERT_EQ(masses.size(), 2);
    EXPECT_NEAR(masses(0), expected0, 1e-12 * expected0);
    EXPECT_NEAR(masses(1), expected1, 1e-12 * expected1);

    const std::complex<double> c(0.0, -0.5);  // |c| = 0.5
    ChMatrixDynamic<std::complex<double>> shapes_complex = shapes.cast<std::complex<double>>() * c;
    ChModalAnalysis::ComputeModalMasses(sys.GetAssembly(), shapes_complex, masses);
    ASSERT_EQ(masses.size(), 2);
    EXPECT_NEAR(masses(0), 0.25 * expected0, 1e-12 * expected0);
    EXPECT_NEAR(masses(1), 0.25 * expected1, 1e-12 * expected1);

    // shapes shorter than the number of coordinates are rejected
    ChMatrixDynamic<double> short_shapes(6, 1);
    short_shapes.setOnes();
    EXPECT_THROW(ChModalAnalysis::ComputeModalMasses(sys.GetAssembly(), short_shapes, masses), std::invalid_argument);
}
