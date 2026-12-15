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
// Unit tests for ChElementBeamIGA mass matrix formulations:
//  1) Default ChElementBeamIGA::lumped_mass == false (consistent mass) yields
//     monotone modal frequency convergence under mesh refinement against
//     Euler-Bernoulli theory.
//  2) When ChElementBeamIGA::lumped_mass == true is explicitly selected, B-spline
//     row-sum basis weights \int N_i ds preserve exact total mass and linear
//     center-of-mass moment in ComputeMmatrixGlobal, ComputeGravityForces, and
//     ComputeNodalMass.
//
// =============================================================================

#include <cmath>
#include <vector>

#include <Eigen/Eigenvalues>

#include "gtest/gtest.h"

#include "chrono/fea/ChBeamSectionCosserat.h"
#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChElementBeamIGA.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChSystemDescriptor.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

struct ScopedLumpedMass {
    bool saved;
    explicit ScopedLumpedMass(bool val) : saved(ChElementBeamIGA::lumped_mass) { ChElementBeamIGA::lumped_mass = val; }
    ~ScopedLumpedMass() { ChElementBeamIGA::lumped_mass = saved; }
};

double ComputeCantileverFirstFrequency(int nspans, int order, double L, double wy, double wz, double E, double G, double rho) {
    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto section = chrono_types::make_shared<ChBeamSectionCosseratEasyRectangular>(wy, wz, E, G, rho);

    ChBuilderBeamIGA builder;
    builder.BuildBeam(mesh, section, nspans, ChVector3d(0, 0, 0), ChVector3d(L, 0, 0), VECT_Y, order);
    builder.GetLastBeamNodes().front()->SetFixed(true);

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    ChSystemDescriptor desc;
    desc.BeginInsertion();
    mesh->InjectVariables(desc);
    mesh->InjectKRMMatrices(desc);
    desc.EndInsertion();

    const int ndof = desc.CountActiveVariables();
    ChSparseMatrix K_sp(ndof, ndof);
    ChSparseMatrix M_sp(ndof, ndof);

    mesh->LoadKRMMatrices(1.0, 0.0, 0.0);
    desc.SetMassFactor(0.0);
    desc.PasteMassKRMMatrixInto(K_sp, 0, 0);

    mesh->LoadKRMMatrices(0.0, 0.0, 1.0);
    desc.SetMassFactor(1.0);
    desc.PasteMassKRMMatrixInto(M_sp, 0, 0);

    Eigen::MatrixXd K(K_sp);
    Eigen::MatrixXd M(M_sp);
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(K, M);
    EXPECT_EQ(es.info(), Eigen::Success);

    return std::sqrt(std::abs(es.eigenvalues()(0))) / CH_2PI;
}

}  // namespace

TEST(ChElementBeamIGA, consistent_mass_default_monotone_frequency_convergence) {
    // Consistent mass should be enabled by default
    EXPECT_FALSE(ChElementBeamIGA::lumped_mass);

    // Slender square cantilever (L/h = 100) so shear deformation is negligible
    const double L = 2.0;
    const double h = 0.02;
    const double E = 2e11;
    const double nu = 0.3;
    const double G = E / (2.0 * (1.0 + nu));
    const double rho = 7800.0;
    const int order = 3;

    const double I = std::pow(h, 4) / 12.0;
    const double A = h * h;
    const double beta1 = 1.8751040687119611;
    const double f1_exact = (beta1 * beta1) / (CH_2PI * L * L) * std::sqrt((E * I) / (rho * A));

    const int spans[4] = {4, 8, 12, 16};
    double rel_err[4];
    for (int i = 0; i < 4; i++) {
        double f1_num = ComputeCantileverFirstFrequency(spans[i], order, L, h, h, E, G, rho);
        rel_err[i] = std::abs(f1_num - f1_exact) / f1_exact;
        // Consistent finite-element mass provides upper bound on fundamental frequency
        EXPECT_GT(f1_num, f1_exact * (1.0 - 1e-3));
    }

    EXPECT_LT(rel_err[1], rel_err[0]);
    EXPECT_LT(rel_err[2], rel_err[1]);
    EXPECT_LT(rel_err[3], rel_err[2]);
    EXPECT_LT(rel_err[3], 2e-3);
}

TEST(ChElementBeamIGA, lumped_mass_bspline_weights_exact_mass_and_com) {
    ScopedLumpedMass guard(true);

    const double L = 2.0;
    const double wy = 0.04;
    const double wz = 0.06;
    const double E = 2e11;
    const double G = E / 2.6;
    const double rho = 7800.0;
    const int nspans = 6;
    const int order = 3;

    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    auto section = chrono_types::make_shared<ChBeamSectionCosseratEasyRectangular>(wy, wz, E, G, rho);

    ChBuilderBeamIGA builder;
    builder.BuildBeam(mesh, section, nspans, ChVector3d(0, 0, 0), ChVector3d(L, 0, 0), VECT_Y, order);
    const auto& beam_nodes = builder.GetLastBeamNodes();

    // sys.Setup() resets m_TotalMass and calls ComputeNodalMass() on each element once
    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    const double m_exact = rho * wy * wz * L;

    double nodal_mass_sum = 0.0;
    double nodal_mass_x_moment = 0.0;
    for (const auto& nd : beam_nodes) {
        nodal_mass_sum += nd->m_TotalMass;
        nodal_mass_x_moment += nd->GetX0().GetPos().x() * nd->m_TotalMass;
    }
    EXPECT_NEAR(nodal_mass_sum, m_exact, 1e-12 * m_exact);
    EXPECT_NEAR(nodal_mass_x_moment, 0.5 * L * m_exact, 1e-12 * L * m_exact);

    // 1. Check ComputeMassProperties (total mass and center of mass)
    double total_mass = 0.0;
    ChVector3d cog = VNULL;
    ChMatrix33<> inertia;
    mesh->ComputeMassProperties(total_mass, cog, inertia);
    EXPECT_NEAR(total_mass, m_exact, 1e-12 * m_exact);
    EXPECT_NEAR(cog.x(), 0.5 * L, 1e-12 * L);
    EXPECT_NEAR(cog.y(), 0.0, 1e-12);
    EXPECT_NEAR(cog.z(), 0.0, 1e-12);

    // 2. Check element-by-element gravity forces with B-spline basis weights
    const ChVector3d g_acc(0.0, -9.81, 0.0);
    double total_Fy = 0.0;
    double total_Mz_com = 0.0;
    for (const auto& base_el : mesh->GetElements()) {
        auto el = std::dynamic_pointer_cast<ChElementBeamIGA>(base_el);
        ASSERT_TRUE(el != nullptr);

        ChVectorDynamic<> Fg(el->GetNumCoordsPosLevel());
        el->ComputeGravityForces(Fg, g_acc);
        for (unsigned int i = 0; i < el->GetNumNodes(); i++) {
            auto nd = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(el->GetNode(i));
            double fy = Fg(6 * i + 1);
            total_Fy += fy;
            total_Mz_com += nd->GetX0().GetPos().x() * fy;
        }
    }

    EXPECT_NEAR(total_Fy, -m_exact * 9.81, 1e-11 * m_exact * 9.81);
    EXPECT_NEAR(total_Mz_com, -(0.5 * L) * m_exact * 9.81, 1e-11 * L * m_exact * 9.81);
}
