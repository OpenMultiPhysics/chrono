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
// Unit tests for the consistent cubic-Hermitian mass matrix of ChElementBeamEuler:
//  1) Default ChBeamSectionEuler settings preserve the lumped mass matrix and
//     artificial lumped-mass factor JzzJyy_factor = 1/500 for backward compatibility.
//  2) A 20-element slender Euler cantilever reproduces analytic Euler-Bernoulli
//     first bending frequencies in both xy and xz planes within 0.01%, as well
//     as axial and torsional fundamental frequencies, while the lumped fallback
//     exhibits larger frequency error.
//  3) A single rotated element preserves symmetry, positive definiteness, exact
//     rigid-body translational mass, exact rigid-body bending rotational inertia
//     m*L^2/3 in both bending planes (confirming sign conventions rz = +duy/dx
//     and ry = -duz/dx), exact consistent gravity forces and end moments,
//     physical Rayleigh rotary inertia, and offset center-of-mass inertia.
//
// =============================================================================

#include <cmath>
#include <vector>

#include <Eigen/Eigenvalues>

#include "gtest/gtest.h"

#include "chrono/fea/ChBeamSectionEuler.h"
#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChElementBeamEuler.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChSystemDescriptor.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

Eigen::VectorXd ComputeCantileverFrequencies(int n_elem, double L, double wy, double wz, double E, double G, double rho, bool consistent, double artificial_factor = 0.0) {
    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto section = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(wy, wz, E, G, rho);
    section->SetConsistentMassMatrix(consistent);
    if (artificial_factor != 0.0)
        section->SetArtificialJyyJzzFactor(artificial_factor);

    ChBuilderBeamEuler builder;
    builder.BuildBeam(mesh, section, n_elem, ChVector3d(0, 0, 0), ChVector3d(L, 0, 0), VECT_Y);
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

    Eigen::VectorXd freqs(es.eigenvalues().size());
    for (Eigen::Index i = 0; i < es.eigenvalues().size(); ++i)
        freqs(i) = std::sqrt(std::max(0.0, es.eigenvalues()(i))) / CH_2PI;
    return freqs;
}

}  // namespace

TEST(ChElementBeamEuler, consistent_mass_default_and_cantilever_modes) {
    const double L = 2.0;
    const double wy = 0.01;
    const double wz = 0.02;
    const double E = 2.0e11;
    const double nu = 0.3;
    const double G = E / (2.0 * (1.0 + nu));
    const double rho = 7800.0;
    const int n_elem = 20;

    auto default_sec = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(wy, wz, E, G, rho);
    EXPECT_FALSE(default_sec->GetConsistentMassMatrix());
    EXPECT_DOUBLE_EQ(default_sec->GetArtificialJyyJzzFactor(), 1.0 / 500.0);

    const double A = wy * wz;
    const double Izz = wz * std::pow(wy, 3) / 12.0;  // xy-plane bending (weak axis)
    const double Iyy = wy * std::pow(wz, 3) / 12.0;  // xz-plane bending (strong axis)
    const double beta1 = 1.8751040687119611;
    const double f1_xy_exact = (beta1 * beta1) / (CH_2PI * L * L) * std::sqrt((E * Izz) / (rho * A));
    const double f1_xz_exact = (beta1 * beta1) / (CH_2PI * L * L) * std::sqrt((E * Iyy) / (rho * A));

    const Eigen::VectorXd f_cons = ComputeCantileverFrequencies(n_elem, L, wy, wz, E, G, rho, true);
    // Weak-axis bending mode (xy plane) is mode 0; strong-axis bending mode (xz plane) is mode 1.
    const double err_xy_cons = std::abs(f_cons(0) - f1_xy_exact) / f1_xy_exact;
    const double err_xz_cons = std::abs(f_cons(1) - f1_xz_exact) / f1_xz_exact;
    EXPECT_LT(err_xy_cons, 1e-4);
    EXPECT_LT(err_xz_cons, 1e-4);
    // Consistent mass matrix yields an upper bound on exact Euler-Bernoulli frequencies.
    EXPECT_GE(f_cons(0), f1_xy_exact * (1.0 - 1e-12));
    EXPECT_GE(f_cons(1), f1_xz_exact * (1.0 - 1e-12));

    // Confirm axial and torsional fundamental modes match closed-form theory.
    const double f1_axial_exact = std::sqrt(E / rho) / (4.0 * L);
    const double f1_torsion_exact = std::sqrt((default_sec->GetTorsionRigidityX()) / (default_sec->GetInertiaJxxPerUnitLength())) / (4.0 * L);
    double best_axial_err = 1.0;
    double best_torsion_err = 1.0;
    for (Eigen::Index i = 0; i < f_cons.size(); ++i) {
        best_axial_err = std::min(best_axial_err, std::abs(f_cons(i) - f1_axial_exact) / f1_axial_exact);
        best_torsion_err = std::min(best_torsion_err, std::abs(f_cons(i) - f1_torsion_exact) / f1_torsion_exact);
    }
    EXPECT_LT(best_axial_err, 5e-4);
    EXPECT_LT(best_torsion_err, 5e-4);

    // Explicitly setting an artificial factor must not perturb the consistent mass matrix.
    const Eigen::VectorXd f_cons_art = ComputeCantileverFrequencies(n_elem, L, wy, wz, E, G, rho, true, 1.0 / 500.0);
    EXPECT_NEAR(f_cons_art(0), f_cons(0), 1e-12 * f_cons(0));
    EXPECT_NEAR(f_cons_art(1), f_cons(1), 1e-12 * f_cons(1));

    // Lumped fallback with artificial JzzJyy_factor = 1/500 reproduces the larger frequency error (~0.12%).
    const Eigen::VectorXd f_lumped = ComputeCantileverFrequencies(n_elem, L, wy, wz, E, G, rho, false, 1.0 / 500.0);
    const double err_xy_lumped = std::abs(f_lumped(0) - f1_xy_exact) / f1_xy_exact;
    EXPECT_GT(err_xy_lumped, 5e-4);
    EXPECT_LT(err_xy_cons, 0.05 * err_xy_lumped);
}

TEST(ChElementBeamEuler, consistent_mass_rigid_inertia_signs_and_gravity) {
    const double L = 0.8;
    const double wy = 0.04;
    const double wz = 0.06;
    const double E = 2.0e11;
    const double G = 7.7e10;
    const double rho = 7800.0;
    const double m = rho * wy * wz * L;
    const double Iyy = wy * std::pow(wz, 3) / 12.0;
    const double Izz = wz * std::pow(wy, 3) / 12.0;
    const double Jxx = rho * (Iyy + Izz);

    const ChQuaternion<> Q = QuatFromAngleAxis(0.65, ChVector3d(0.3, -0.5, 0.8).GetNormalized());
    const ChMatrix33<> R(Q);

    auto make_elem = [&](std::shared_ptr<ChBeamSectionEuler> sec) {
        ChSystemNSC sys;
        auto mesh = chrono_types::make_shared<ChMesh>();
        mesh->SetAutomaticGravity(false);
        sys.Add(mesh);
        auto nA = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1.0, -2.0, 0.5), Q));
        auto nB = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1.0, -2.0, 0.5) + R * ChVector3d(L, 0, 0), Q));
        mesh->AddNode(nA);
        mesh->AddNode(nB);
        auto el = chrono_types::make_shared<ChElementBeamEuler>();
        el->SetNodes(nA, nB);
        el->SetSection(sec);
        mesh->AddElement(el);
        sys.Setup();
        sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);
        return std::make_pair(el, mesh);
    };

    // 1) Pure Euler section (consistent mass)
    auto euler_sec = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(wy, wz, E, G, rho);
    euler_sec->SetConsistentMassMatrix(true);
    euler_sec->SetArtificialJyyJzzFactor(0.0);
    auto [el, mesh] = make_elem(euler_sec);

    ChMatrixDynamic<> M(12, 12);
    M.setZero();
    el->ComputeMmatrixGlobal(M);

    // Symmetric and strictly positive definite
    EXPECT_NEAR((M - M.transpose()).norm(), 0.0, 1e-13 * M.norm());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(M);
    EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);

    // Exact rigid translation mass along all 3 global axes
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v(axis) = 1.0;
        v(6 + axis) = 1.0;
        EXPECT_NEAR(v.dot(M * v), m, 1e-12 * m);
    }

    // Exact rigid rotation inertia about node A in local xy plane (rz = +duy/dx)
    {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v.segment<3>(3) = Eigen::Vector3d(0, 0, 1);
        v.segment<3>(6) = (R * ChVector3d(0, L, 0)).eigen();
        v.segment<3>(9) = Eigen::Vector3d(0, 0, 1);
        EXPECT_NEAR(v.dot(M * v), m * L * L / 3.0, 1e-12 * m * L * L);
    }
    // Exact rigid rotation inertia about node A in local xz plane (ry = -duz/dx)
    {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v.segment<3>(3) = Eigen::Vector3d(0, 1, 0);
        v.segment<3>(6) = (R * ChVector3d(0, 0, -L)).eigen();
        v.segment<3>(9) = Eigen::Vector3d(0, 1, 0);
        EXPECT_NEAR(v.dot(M * v), m * L * L / 3.0, 1e-12 * m * L * L);
    }
    // Exact torsional inertia about local x
    {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v(3) = 1.0;
        v(9) = 1.0;
        EXPECT_NEAR(v.dot(M * v), Jxx * L, 1e-12 * Jxx * L);
    }

    // Exact consistent gravity loads and fixed-end moments in both local bending planes
    for (int plane = 0; plane < 2; ++plane) {
        const double g_mag = -9.81;
        const ChVector3d g_local = (plane == 0) ? ChVector3d(0, g_mag, 0) : ChVector3d(0, 0, g_mag);
        const ChVector3d g_global = R * g_local;
        ChVectorDynamic<> Fg(12);
        el->ComputeGravityForces(Fg, g_global);

        const ChVector3d fA_loc = R.transpose() * ChVector3d(Fg.segment<3>(0));
        const ChVector3d fB_loc = R.transpose() * ChVector3d(Fg.segment<3>(6));
        const ChVector3d mA_loc(Fg.segment<3>(3));
        const ChVector3d mB_loc(Fg.segment<3>(9));
        if (plane == 0) {
            EXPECT_NEAR(fA_loc.y(), 0.5 * m * g_mag, 1e-12 * std::abs(m * g_mag));
            EXPECT_NEAR(fB_loc.y(), 0.5 * m * g_mag, 1e-12 * std::abs(m * g_mag));
            EXPECT_NEAR(mA_loc.z(), m * g_mag * L / 12.0, 1e-12 * std::abs(m * g_mag * L));
            EXPECT_NEAR(mB_loc.z(), -m * g_mag * L / 12.0, 1e-12 * std::abs(m * g_mag * L));
        } else {
            EXPECT_NEAR(fA_loc.z(), 0.5 * m * g_mag, 1e-12 * std::abs(m * g_mag));
            EXPECT_NEAR(fB_loc.z(), 0.5 * m * g_mag, 1e-12 * std::abs(m * g_mag));
            EXPECT_NEAR(mA_loc.y(), -m * g_mag * L / 12.0, 1e-12 * std::abs(m * g_mag * L));
            EXPECT_NEAR(mB_loc.y(), m * g_mag * L / 12.0, 1e-12 * std::abs(m * g_mag * L));
        }
    }

    // 2) Rayleigh section adds exact physical rotary inertia Jzz*L (xy) and Jyy*L (xz)
    auto ray_sec = chrono_types::make_shared<ChBeamSectionRayleighEasyRectangular>(wy, wz, E, G, rho);
    ray_sec->SetConsistentMassMatrix(true);
    ray_sec->SetArtificialJyyJzzFactor(0.0);
    auto [el_ray, mesh_ray] = make_elem(ray_sec);
    ChMatrixDynamic<> M_ray(12, 12);
    M_ray.setZero();
    el_ray->ComputeMmatrixGlobal(M_ray);
    {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v.segment<3>(3) = Eigen::Vector3d(0, 0, 1);
        v.segment<3>(6) = (R * ChVector3d(0, L, 0)).eigen();
        v.segment<3>(9) = Eigen::Vector3d(0, 0, 1);
        const double expected = m * L * L / 3.0 + rho * Izz * L;
        EXPECT_NEAR(v.dot(M_ray * v), expected, 1e-12 * expected);
    }
    {
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v.segment<3>(3) = Eigen::Vector3d(0, 1, 0);
        v.segment<3>(6) = (R * ChVector3d(0, 0, -L)).eigen();
        v.segment<3>(9) = Eigen::Vector3d(0, 1, 0);
        const double expected = m * L * L / 3.0 + rho * Iyy * L;
        EXPECT_NEAR(v.dot(M_ray * v), expected, 1e-12 * expected);
    }

    // 3) Offset center of mass (4-point Gauss-Legendre path) preserves total mass and parallel-axis inertia
    const double my_off = 0.03;
    const double mz_off = -0.02;
    auto off_sec =
        chrono_types::make_shared<ChBeamSectionEulerAdvancedGeneric>(E * wy * wz, G * (Iyy + Izz), E * Iyy, E * Izz, 0.0, 0.0, 0.0, 0.0, 0.0, rho * wy * wz, Jxx, my_off, mz_off);
    off_sec->SetConsistentMassMatrix(true);
    off_sec->SetArtificialJyyJzzFactor(0.0);
    auto [el_off, mesh_off] = make_elem(off_sec);
    ChMatrixDynamic<> M_off(12, 12);
    M_off.setZero();
    el_off->ComputeMmatrixGlobal(M_off);
    EXPECT_NEAR((M_off - M_off.transpose()).norm(), 0.0, 1e-13 * M_off.norm());
    {
        // Rigid rotation about local y through node A: r(x) = (x, my_off, mz_off), v = ey x r = (mz_off, 0, -x)
        Eigen::VectorXd v = Eigen::VectorXd::Zero(12);
        v.segment<3>(0) = (R * ChVector3d(0, 0, 0)).eigen();
        v.segment<3>(3) = Eigen::Vector3d(0, 1, 0);
        v.segment<3>(6) = (R * ChVector3d(0, 0, -L)).eigen();
        v.segment<3>(9) = Eigen::Vector3d(0, 1, 0);
        const double expected = m * (L * L / 3.0 + mz_off * mz_off);
        EXPECT_NEAR(v.dot(M_off * v), expected, 1e-12 * expected);
    }
}
