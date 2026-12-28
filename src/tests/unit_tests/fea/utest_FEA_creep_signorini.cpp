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
// Unit tests for ChMaterial3DStressCreep and ChMaterial3DStressSignorini.
//
// Creep tests (NAFEMS R0027, "Fundamental Tests of Creep Behaviour", 1995):
// - Test 6(a): 3D triaxial load, secondary (Norton) creep at S = diag(300, 200, 100) MPa,
//   E = 200 GPa, nu = 0.3, A = 3.125e-14 h^-1 MPa^-5, N = 5. At t = 1 h,
//   eps_c_xx = (3/2) * A * q^5 * t * (s_xx / q) = 4.21875e-3.
// - Test 6(b): 3D triaxial displacement relaxation, secondary (Norton) creep at constant
//   strain E = diag(0.003, 0.002, 0.001) to t = 1000 h. Analytical relaxation gives
//   q(t) = [q0^(1-N) + 3*G*(N-1)*A*t]^(1/(1-N)) and S_xx(1000 h) = 1007.878 MPa
//   (NAFEMS R0027 reference value: 1007.7 MPa).
// - Test 11: 3D triaxial load, primary Bailey-Norton creep with M = -0.5, N = 5,
//   creep strain law eps_c = 3.125e-14 * q^5 * t^0.5 (MPa, h), equivalent to rate form
//   A = 0.5 * 3.125e-14 h^-0.5 MPa^-5. At t = 1000 h, analytical eps_c_xx = 0.133408589
//   (NAFEMS R0027 reference value: 0.133380). Verifies both TimeHardening and
//   StrainHardening, step-size invariance under constant stress, and divergence after a
//   stress jump.
// - Consistent tangent modulus against central finite differences for all three laws.
// - Parameter validation and extreme/non-finite deformation gradient handling.
//
// Signorini / unconstrained Mooney-Rivlin tests:
// - Closed-form incompressible Cauchy stress differences for uniaxial, equibiaxial, and
//   planar (pure shear) loading, including negative-C10 Mooney-Rivlin and signed C20.
// - Exact equivalence to ChMaterial3DStressOgden::SetAsMooneyRivlin when C20 = 0, plus
//   volumetric pressure response and strain energy evaluation.
// - Exact closed-form tangent modulus against central finite differences, small-strain
//   limit (G0 = 2*(C10+C01), K = kappa), and single-Hex8 Newton convergence.
//
// =============================================================================

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressCreep.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressOgden.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressSignorini.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

// Stretch tensor F = U = sqrt(I + 2 E) corresponding to symmetric Green-Lagrange strain E.
ChMatrix33d StretchFromStrain(const ChMatrix33d& E) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(ChMatrix33d::Identity() + 2.0 * E);
    return eig.eigenvectors() * eig.eigenvalues().cwiseSqrt().asDiagonal() * eig.eigenvectors().transpose();
}

// Compute Cauchy stress sigma = F * S * F^T / J for a hyperelastic material.
ChMatrix33d CauchyStress(ChMaterial3DHyperelastic& material, const ChMatrix33d& F) {
    ChStressTensor<> S_voigt;
    material.ComputeStress(S_voigt, F, nullptr, nullptr, nullptr);
    ChMatrix33d S;
    S_voigt.ConvertToMatrix(S);
    return F * S * F.transpose() / F.determinant();
}

// Central finite-difference tangent dS/dE in engineering-strain Voigt notation {E11, E22, E33, 2E23, 2E13, 2E12}.
template <typename EvalStressFn>
ChMatrixNM<double, 6, 6> TangentFiniteDiff(EvalStressFn&& eval_stress, const ChMatrix33d& E, double h) {
    static constexpr int vi[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int vj[6] = {0, 1, 2, 2, 2, 1};
    ChMatrixNM<double, 6, 6> C_fd;
    for (int j = 0; j < 6; ++j) {
        const double dE = (j < 3) ? h : 0.5 * h;
        ChMatrix33d Ep = E;
        ChMatrix33d Em = E;
        Ep(vi[j], vj[j]) += dE;
        Em(vi[j], vj[j]) -= dE;
        if (j >= 3) {
            Ep(vj[j], vi[j]) += dE;
            Em(vj[j], vi[j]) -= dE;
        }
        ChStressTensor<> Sp;
        ChStressTensor<> Sm;
        eval_stress(StretchFromStrain(Ep), Sp);
        eval_stress(StretchFromStrain(Em), Sm);
        C_fd.col(j) = (Sp - Sm) / (2.0 * h);
    }
    return C_fd;
}

// Single-Hex8 unit cube with symmetry faces at X=0, Y=0, Z=0 driven to a target homogeneous diagonal PK2 stress.
class TriaxialCreepHex {
  public:
    explicit TriaxialCreepHex(std::shared_ptr<ChMaterial3DStressCreep> mat) : material(mat) {
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->material = material;
        model->SetAutomaticGravity(false);

        const double X[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        for (int i = 0; i < 8; ++i) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(ChVector3d(X[i][0], X[i][1], X[i][2]));
            nodes.push_back(node);
            x.push_back(ChVector3d(X[i][0], X[i][1], X[i][2]));
        }
        element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes)
            displacement->AddNode(node);
        model->InitialDataSetup();
    }

    // Solve for diagonal stretches (lx, ly, lz) such that homogeneous PK2 stress equals (Sx, Sy, Sz) over dt.
    // Returns Newton iteration count.
    int StepTargetPK2(const ChVector3d& S_target, double dt) {
        material->SetTimeStep(dt);
        ChVector3d stretch(x[1].x(), x[3].y(), x[4].z());
        const double scale = std::max({1.0, std::abs(S_target.x()), std::abs(S_target.y()), std::abs(S_target.z())});

        for (int iter = 0; iter < 25; ++iter) {
            ApplyStretch(stretch);
            ChVectorDynamic<> Fi(24);
            model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);

            // External nodal forces corresponding to constant PK2 stress S_target on the unit cube faces:
            // F_ext_k = S_target_k * stretch_k / 4 on each of the 4 nodes on face X_k = 1.
            ChVectorDynamic<> R(3);
            R(0) = Fi(3 * 1 + 0) + Fi(3 * 2 + 0) + Fi(3 * 5 + 0) + Fi(3 * 6 + 0) + S_target.x() * stretch.x();
            R(1) = Fi(3 * 2 + 1) + Fi(3 * 3 + 1) + Fi(3 * 6 + 1) + Fi(3 * 7 + 1) + S_target.y() * stretch.y();
            R(2) = Fi(3 * 4 + 2) + Fi(3 * 5 + 2) + Fi(3 * 6 + 2) + Fi(3 * 7 + 2) + S_target.z() * stretch.z();

            if (R.lpNorm<Eigen::Infinity>() < 1e-10 * scale) {
                model->IntStateOnEndStep(material->GetTimeStep());
                return iter;
            }

            ChMatrixDynamic<> K(24, 24);
            model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1.0, 0.0, 0.0);

            // Aggregate tangent d(-R)/d(stretch) for the three face-displacement coordinates.
            const int x_nodes[4] = {1, 2, 5, 6};
            const int y_nodes[4] = {2, 3, 6, 7};
            const int z_nodes[4] = {4, 5, 6, 7};
            const int* face_nodes[3] = {x_nodes, y_nodes, z_nodes};

            ChMatrix33d J = ChMatrix33d::Zero();
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double entry = 0.0;
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            entry += K(3 * face_nodes[r][a] + r, 3 * face_nodes[c][b] + c);
                    J(r, c) = entry;
                }
                J(r, r) -= S_target[r];
            }

            const ChVector3d d_stretch = J.colPivHouseholderQr().solve(R);
            stretch += d_stretch;
        }
        return 1000;
    }

    void ApplyStretch(const ChVector3d& s) {
        for (int i = 0; i < 8; ++i) {
            x[i].x() = (i == 1 || i == 2 || i == 5 || i == 6) ? s.x() : 0.0;
            x[i].y() = (i == 2 || i == 3 || i == 6 || i == 7) ? s.y() : 0.0;
            x[i].z() = (i >= 4) ? s.z() : 0.0;
            displacement->NodeData(nodes[i]).SetPos(x[i]);
        }
    }

    ChStressTensor<> Stress() { return model->ElementData(element).matpoints_data_aux[0].S_pk2; }

    ChFieldDataCreep* PointData(int i) { return dynamic_cast<ChFieldDataCreep*>(model->ElementData(element).matpoints_data[i].get()); }

    std::shared_ptr<ChMaterial3DStressCreep> material;
    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::vector<ChVector3d> x;
    std::shared_ptr<ChFieldElementHexahedron8> element;
};

}  // namespace

TEST(FEA_creep, nafems_r27_test6a_secondary_triaxial_load) {
    const double E_young = 200e9;
    const double nu = 0.3;
    const double A_si = 3.125e-14 / (3600.0 * 1e30);  // 3.125e-14 h^-1 MPa^-5 in SI units
    const double N = 5.0;
    const double t_total = 3600.0;  // 1 hour

    auto material = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, 0.0, ChMaterial3DStressCreep::CreepLaw::Norton);
    TriaxialCreepHex hex(material);

    const ChVector3d S_target(300e6, 200e6, 100e6);
    const int n_steps = 10;
    for (int k = 0; k < n_steps; ++k) {
        const int iters = hex.StepTargetPK2(S_target, t_total / n_steps);
        EXPECT_LE(iters, 6);
    }

    const ChStressTensor<> S = hex.Stress();
    EXPECT_NEAR(S.XX(), S_target.x(), 1e-6 * S_target.x());
    EXPECT_NEAR(S.YY(), S_target.y(), 1e-6 * S_target.x());
    EXPECT_NEAR(S.ZZ(), S_target.z(), 1e-6 * S_target.x());

    // Analytical NAFEMS R0027 Test 6(a): eps_c_xx = 4.21875e-3, eps_c_yy = 0, eps_c_zz = -4.21875e-3.
    const double ec_expected = 4.21875e-3;
    const double q_expected = 100e6 * std::sqrt(3.0);
    const double eq_expected = A_si * std::pow(q_expected, N) * t_total;
    for (int i = 0; i < 8; ++i) {
        const ChFieldDataCreep* d = hex.PointData(i);
        ASSERT_NE(d, nullptr);
        EXPECT_NEAR(d->GetCreepStrain()(0, 0), ec_expected, 1e-8);
        EXPECT_NEAR(d->GetCreepStrain()(1, 1), 0.0, 1e-8);
        EXPECT_NEAR(d->GetCreepStrain()(2, 2), -ec_expected, 1e-8);
        EXPECT_NEAR(d->GetCreepStrain().trace(), 0.0, 1e-12);
        EXPECT_NEAR(d->GetAccumulatedCreepStrain(), eq_expected, 1e-8);
        EXPECT_NEAR(d->GetCommittedTime(), t_total, 1e-9);
    }
}

TEST(FEA_creep, nafems_r27_test6b_secondary_triaxial_relaxation) {
    const double E_young = 200e9;
    const double nu = 0.3;
    const double G = E_young / (2.0 * (1.0 + nu));
    const double lambda = E_young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    const double K = E_young / (3.0 * (1.0 - 2.0 * nu));
    const double A_si = 3.125e-14 / (3600.0 * 1e30);
    const double N = 5.0;
    const double t_end = 1000.0 * 3600.0;  // 1000 hours in seconds

    auto material = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, 0.0, ChMaterial3DStressCreep::CreepLaw::Norton);
    auto data_base = material->CreateMaterialPointData();
    auto* data = dynamic_cast<ChFieldDataCreep*>(data_base.get());
    ASSERT_NE(data, nullptr);

    // Prescribed constant triaxial Green-Lagrange strain E = diag(0.003, 0.002, 0.001).
    ChMatrix33d E = ChMatrix33d::Zero();
    E(0, 0) = 0.003;
    E(1, 1) = 0.002;
    E(2, 2) = 0.001;
    const ChMatrix33d F = StretchFromStrain(E);

    const double trE = E.trace();
    const double S_mean = K * trE;
    const double S0_xx = lambda * trE + 2.0 * G * E(0, 0);
    const double S0_yy = lambda * trE + 2.0 * G * E(1, 1);
    const double S0_zz = lambda * trE + 2.0 * G * E(2, 2);
    const double q0 = std::sqrt(0.5 * ((S0_xx - S0_yy) * (S0_xx - S0_yy) + (S0_yy - S0_zz) * (S0_yy - S0_zz) + (S0_zz - S0_xx) * (S0_zz - S0_xx)));

    // Verify ComputeStress does not mutate committed state before ComputeUpdateEndStep.
    ChStressTensor<> S;
    material->SetStepEndTime(3600.0);
    material->ComputeStress(S, F, nullptr, data, nullptr);
    EXPECT_DOUBLE_EQ(data->GetAccumulatedCreepStrain(), 0.0);
    EXPECT_DOUBLE_EQ(data->GetCommittedTime(), 0.0);

    // Integrate to t = 1000 h with log-spaced steps using SetStepEndTime().
    const int n_steps = 400;
    const double t_first = 1e-4 * 3600.0;
    for (int k = 1; k <= n_steps; ++k) {
        const double frac = static_cast<double>(k - 1) / static_cast<double>(n_steps - 1);
        const double t_next = (k == n_steps) ? t_end : t_first * std::pow(t_end / t_first, frac);
        material->SetStepEndTime(t_next);
        material->ComputeStress(S, F, nullptr, data, nullptr);
        material->ComputeUpdateEndStep(data, nullptr, t_next);
    }

    const double q_exact = std::pow(std::pow(q0, 1.0 - N) + 3.0 * G * (N - 1.0) * A_si * t_end, 1.0 / (1.0 - N));
    const double S_xx_exact = S_mean + (S0_xx - S_mean) * (q_exact / q0);
    const double S_yy_exact = S_mean + (S0_yy - S_mean) * (q_exact / q0);
    const double S_zz_exact = S_mean + (S0_zz - S_mean) * (q_exact / q0);

    // Deviatoric creep leaves hydrostatic stress unchanged.
    EXPECT_NEAR((S.XX() + S.YY() + S.ZZ()) / 3.0, S_mean, 1e-9 * S_mean);
    EXPECT_NEAR(S.XX(), S_xx_exact, 1e-4 * S_xx_exact);
    EXPECT_NEAR(S.YY(), S_yy_exact, 1e-4 * S_yy_exact);
    EXPECT_NEAR(S.ZZ(), S_zz_exact, 1e-4 * S_zz_exact);
    // Agreement with NAFEMS R0027 Test 6(b) reference value 1007.7 MPa.
    EXPECT_NEAR(S.XX(), 1007.7e6, 5e-4 * 1007.7e6);
    EXPECT_NEAR(data->GetCommittedTime(), t_end, 1e-6);
}

TEST(FEA_creep, nafems_r27_test11_primary_time_and_strain_hardening) {
    // NAFEMS R0027 Test 11: eps_c = 3.125e-14 * q^5 * t^0.5 (q in MPa, t in h),
    // equivalent to rate form eps_c_dot = A * q^5 * t^-0.5 with A = 0.5 * 3.125e-14 h^-0.5 MPa^-5.
    const double E_young = 200e9;
    const double nu = 0.3;
    const double N = 5.0;
    const double M = -0.5;
    const double A_si = (0.5 * 3.125e-14) / (std::sqrt(3600.0) * 1e30);
    const double t_end = 1000.0 * 3600.0;  // 1000 h

    const ChVector3d S_target(300e6, 200e6, 100e6);
    const double q = 100e6 * std::sqrt(3.0);
    const double eq_exact = (A_si / (M + 1.0)) * std::pow(q, N) * std::pow(t_end, M + 1.0);
    const double ec_xx_exact = 1.5 * eq_exact * (100e6 / q);

    for (auto law : {ChMaterial3DStressCreep::CreepLaw::TimeHardening, ChMaterial3DStressCreep::CreepLaw::StrainHardening}) {
        // Single step starting directly at t = 0 with M = -0.5 (must not divide by zero).
        auto mat_one = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, M, law);
        TriaxialCreepHex hex_one(mat_one);
        EXPECT_LE(hex_one.StepTargetPK2(S_target, t_end), 15);
        EXPECT_NEAR(hex_one.PointData(0)->GetCreepStrain()(0, 0), ec_xx_exact, 1e-8);
        EXPECT_NEAR(hex_one.PointData(0)->GetCreepStrain()(1, 1), 0.0, 1e-8);
        EXPECT_NEAR(hex_one.PointData(0)->GetCreepStrain()(2, 2), -ec_xx_exact, 1e-8);

        // Multi-step integration with non-uniform steps must match the single-step result identically at constant stress.
        auto mat_multi = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, M, law);
        TriaxialCreepHex hex_multi(mat_multi);
        const std::vector<double> step_fracs = {1e-4, 4e-4, 1.5e-3, 8e-3, 0.02, 0.05, 0.12, 0.2, 0.3, 0.3};
        for (double f : step_fracs) {
            EXPECT_LE(hex_multi.StepTargetPK2(S_target, f * t_end), 8);
        }
        const double ec_xx = hex_multi.PointData(0)->GetCreepStrain()(0, 0);
        EXPECT_NEAR(ec_xx, ec_xx_exact, 1e-8);
        // Agreement with NAFEMS R0027 Test 11 reference value 0.133380.
        EXPECT_NEAR(ec_xx, 0.133380, 5e-4 * 0.133380);
    }

    // Under a stress jump at t1 = 100 h (S -> 1.2 * S for t2 = 100 h, keeping Green-Lagrange strain
    // physically achievable with E_zz > -0.5), TimeHardening and StrainHardening follow distinct analytical curves.
    const double t1 = 100.0 * 3600.0;
    const double t2 = 100.0 * 3600.0;
    const double jump = 1.2;
    const double q1 = q;
    const double q2 = jump * q;
    const double eq1 = (A_si / (M + 1.0)) * std::pow(q1, N) * std::pow(t1, M + 1.0);
    const double eq_time_expected = eq1 + (A_si / (M + 1.0)) * std::pow(q2, N) * (std::pow(t1 + t2, M + 1.0) - std::pow(t1, M + 1.0));
    const double p = 1.0 / (M + 1.0);
    const double eq_strain_expected = std::pow(std::pow(eq1, p) + std::pow(A_si * std::pow(q2, N) / (M + 1.0), p) * t2, M + 1.0);

    auto mat_th = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, M, ChMaterial3DStressCreep::CreepLaw::TimeHardening);
    auto mat_sh = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, N, M, ChMaterial3DStressCreep::CreepLaw::StrainHardening);
    TriaxialCreepHex hex_th(mat_th);
    TriaxialCreepHex hex_sh(mat_sh);
    EXPECT_LE(hex_th.StepTargetPK2(S_target, t1), 15);
    EXPECT_LE(hex_th.StepTargetPK2(jump * S_target, t2), 15);
    EXPECT_LE(hex_sh.StepTargetPK2(S_target, t1), 15);
    EXPECT_LE(hex_sh.StepTargetPK2(jump * S_target, t2), 15);

    EXPECT_NEAR(hex_th.PointData(0)->GetAccumulatedCreepStrain(), eq_time_expected, 1e-8 * eq_time_expected);
    EXPECT_NEAR(hex_sh.PointData(0)->GetAccumulatedCreepStrain(), eq_strain_expected, 1e-8 * eq_strain_expected);
    EXPECT_GT(hex_sh.PointData(0)->GetAccumulatedCreepStrain(), hex_th.PointData(0)->GetAccumulatedCreepStrain());
}

TEST(FEA_creep, tangent_finite_differences_all_laws) {
    const double E_young = 200e9;
    const double nu = 0.3;

    ChMatrix33d E1;
    E1 << 2.5e-3, 1.0e-3, -0.3e-3,  //
        1.0e-3, -1.2e-3, 0.6e-3,    //
        -0.3e-3, 0.6e-3, -0.8e-3;
    ChMatrix33d E2;
    E2 << 4.0e-3, 1.8e-3, -0.7e-3,  //
        1.8e-3, -2.0e-3, 1.1e-3,    //
        -0.7e-3, 1.1e-3, -1.3e-3;

    for (auto law : {ChMaterial3DStressCreep::CreepLaw::Norton, ChMaterial3DStressCreep::CreepLaw::TimeHardening, ChMaterial3DStressCreep::CreepLaw::StrainHardening}) {
        const double M = (law == ChMaterial3DStressCreep::CreepLaw::Norton) ? 0.0 : -0.5;
        const double A_si = (law == ChMaterial3DStressCreep::CreepLaw::Norton) ? (3.125e-14 / (3600.0 * 1e30)) : (1.5625e-14 / (std::sqrt(3600.0) * 1e30));
        auto mat = chrono_types::make_shared<ChMaterial3DStressCreep>(E_young, nu, A_si, 5.0, M, law);
        auto data = mat->CreateMaterialPointData();

        // Commit a first multiaxial creep step so E_c, eps_c, and t_committed are all non-zero.
        ChStressTensor<> S;
        mat->ComputeStress(S, StretchFromStrain(E1), 0.0, 1800.0, data.get(), nullptr);
        mat->ComputeUpdateEndStep(data.get(), nullptr, 1800.0);

        const double dt2 = 900.0;
        ChMatrixNM<double, 6, 6> C;
        ChMatrixNM<double, 6, 6> D;
        mat->ComputeTangentModulus(C, &D, StretchFromStrain(E2), 1800.0, dt2, data.get(), nullptr);
        EXPECT_EQ(D.cwiseAbs().maxCoeff(), 0.0);
        EXPECT_LT((C - C.transpose()).cwiseAbs().maxCoeff(), 1e-10 * C.cwiseAbs().maxCoeff());

        const auto C_fd = TangentFiniteDiff([&](const ChMatrix33d& F, ChStressTensor<>& S_out) { mat->ComputeStress(S_out, F, 1800.0, dt2, data.get(), nullptr); }, E2, 1e-8);
        const double rel_err = (C - C_fd).cwiseAbs().maxCoeff() / C.cwiseAbs().maxCoeff();
        EXPECT_LT(rel_err, 1e-6);
    }
}

TEST(FEA_creep, extreme_inputs_and_validation) {
    EXPECT_THROW(ChMaterial3DStressCreep(200e9, 0.3, -1e-10, 3.0, 0.0), std::invalid_argument);
    EXPECT_THROW(ChMaterial3DStressCreep(200e9, 0.3, 1e-10, 0.0, 0.0), std::invalid_argument);
    EXPECT_THROW(ChMaterial3DStressCreep(200e9, 0.3, 1e-10, 3.0, -1.0), std::invalid_argument);

    // High stress exponent with stiff relaxation must converge cleanly and stay finite.
    ChMaterial3DStressCreep stiff(200e9, 0.3, 1e-120, 15.0, 0.0, ChMaterial3DStressCreep::CreepLaw::Norton);
    auto mp = stiff.CreateMaterialPointData();
    ChStressTensor<> S;
    ChMatrixNM<double, 6, 6> C;
    ChMatrix33d F_uni = ChMatrix33d::Identity();
    F_uni(0, 0) = 1.005;
    stiff.ComputeCreepResponse(F_uni, 0.0, 1e4, mp.get(), S, &C);
    EXPECT_TRUE(S.allFinite());
    EXPECT_TRUE(C.allFinite());

    // Pure hydrostatic state leaves zero creep strain and finite tangent.
    ChMatrix33d F_hyd = 1.01 * ChMatrix33d::Identity();
    stiff.ComputeCreepResponse(F_hyd, 0.0, 1e4, mp.get(), S, &C);
    EXPECT_TRUE(S.allFinite());
    EXPECT_TRUE(C.allFinite());
    auto* creep_data = dynamic_cast<ChFieldDataCreep*>(mp.get());
    ASSERT_NE(creep_data, nullptr);
    EXPECT_DOUBLE_EQ(creep_data->GetTrialAccumulatedCreepStrain(), 0.0);

    // Zero time step returns exact elastic response.
    ChMaterial3DStressCreep elastic_check(200e9, 0.3, 1e-20, 5.0, -0.5, ChMaterial3DStressCreep::CreepLaw::TimeHardening);
    elastic_check.ComputeCreepResponse(F_uni, 0.0, 0.0, mp.get(), S, &C);
    EXPECT_DOUBLE_EQ(creep_data->GetTrialAccumulatedCreepStrain(), 0.0);

    // Huge and NaN deformation gradients must stay finite and leave committed data untouched.
    ChMatrix33d F_huge = ChMatrix33d::Identity();
    F_huge(0, 0) = 1e160;
    stiff.ComputeCreepResponse(F_huge, 0.0, 1.0, mp.get(), S, &C);
    EXPECT_TRUE(S.allFinite());
    EXPECT_TRUE(C.allFinite());

    ChMatrix33d F_nan = ChMatrix33d::Identity();
    F_nan(0, 0) = std::numeric_limits<double>::quiet_NaN();
    stiff.ComputeCreepResponse(F_nan, 0.0, 1.0, mp.get(), S, &C);
    EXPECT_TRUE(S.allFinite());
    EXPECT_TRUE(C.allFinite());
    EXPECT_DOUBLE_EQ(creep_data->GetAccumulatedCreepStrain(), 0.0);
}

TEST(FEA_signorini, uniaxial_equibiaxial_planar_including_negative_c10) {
    struct ParamSet {
        double C10;
        double C01;
        double C20;
        double kappa;
    };

    const std::vector<ParamSet> sets = {
        {-0.15e6, 0.65e6, 0.0, 1e9},     // Negative-C10 Mooney-Rivlin (G0 = 1.0 MPa)
        {0.40e6, 0.10e6, 0.05e6, 1e9},   // Positive 3-term Signorini
        {-0.10e6, 0.55e6, 0.04e6, 1e9},  // Signed Signorini with negative C10
    };

    for (const auto& p : sets) {
        ChMaterial3DStressSignorini mat(p.C10, p.C01, p.C20, p.kappa);
        EXPECT_FALSE(mat.IsSpatialVelocityGradientNeeded());

        for (double s : {0.6, 0.8, 1.2, 2.0, 3.0}) {
            const double s2 = s * s;

            // Uniaxial incompressible: F = diag(s, s^-1/2, s^-1/2)
            {
                ChMatrix33d F = ChMatrix33d::Zero();
                F(0, 0) = s;
                F(1, 1) = F(2, 2) = 1.0 / std::sqrt(s);
                const double I1 = s2 + 2.0 / s;
                const double w1 = p.C10 + 2.0 * p.C20 * (I1 - 3.0);
                const double diff_exp = 2.0 * (s2 - 1.0 / s) * (w1 + p.C01 / s);
                const ChMatrix33d sigma = CauchyStress(mat, F);
                EXPECT_NEAR(sigma(0, 0) - sigma(1, 1), diff_exp, 1e-9 * std::max(1.0, std::abs(diff_exp)));
                EXPECT_NEAR(sigma(1, 1), sigma(2, 2), 1e-9 * std::max(1.0, std::abs(diff_exp)));
            }

            // Equibiaxial incompressible: F = diag(s, s, s^-2)
            {
                ChMatrix33d F = ChMatrix33d::Zero();
                F(0, 0) = F(1, 1) = s;
                F(2, 2) = 1.0 / s2;
                const double I1 = 2.0 * s2 + 1.0 / (s2 * s2);
                const double w1 = p.C10 + 2.0 * p.C20 * (I1 - 3.0);
                const double diff_exp = 2.0 * (s2 - 1.0 / (s2 * s2)) * (w1 + p.C01 * s2);
                const ChMatrix33d sigma = CauchyStress(mat, F);
                EXPECT_NEAR(sigma(0, 0) - sigma(2, 2), diff_exp, 1e-9 * std::max(1.0, std::abs(diff_exp)));
                EXPECT_NEAR(sigma(0, 0), sigma(1, 1), 1e-9 * std::max(1.0, std::abs(diff_exp)));
            }

            // Planar (pure shear) incompressible: F = diag(s, 1, s^-1)
            {
                ChMatrix33d F = ChMatrix33d::Zero();
                F(0, 0) = s;
                F(1, 1) = 1.0;
                F(2, 2) = 1.0 / s;
                const double I1 = s2 + 1.0 + 1.0 / s2;
                const double w1 = p.C10 + 2.0 * p.C20 * (I1 - 3.0);
                const double diff13_exp = 2.0 * (s2 - 1.0 / s2) * (w1 + p.C01);
                const double diff23_exp = 2.0 * (1.0 - 1.0 / s2) * (w1 + p.C01 * s2);
                const ChMatrix33d sigma = CauchyStress(mat, F);
                EXPECT_NEAR(sigma(0, 0) - sigma(2, 2), diff13_exp, 1e-9 * std::max(1.0, std::abs(diff13_exp)));
                EXPECT_NEAR(sigma(1, 1) - sigma(2, 2), diff23_exp, 1e-9 * std::max(1.0, std::abs(diff13_exp)));
            }
        }
    }
}

TEST(FEA_signorini, matches_ogden_mooney_rivlin_and_volumetric) {
    const double C10 = 0.45e6;
    const double C01 = 0.15e6;
    const double kappa = 5e7;

    ChMaterial3DStressSignorini sig(C10, C01, 0.0, kappa);
    ChMaterial3DStressOgden ogden;
    ogden.SetAsMooneyRivlin(C10, C01, kappa);

    ChMatrix33d F;
    F << 1.35, 0.18, -0.05,  //
        0.04, 0.88, 0.12,    //
        -0.06, 0.03, 1.08;
    ChStressTensor<> S_sig;
    ChStressTensor<> S_ogden;
    sig.ComputeStress(S_sig, F, nullptr, nullptr, nullptr);
    ogden.ComputeStress(S_ogden, F, nullptr, nullptr, nullptr);
    EXPECT_LT((S_sig - S_ogden).cwiseAbs().maxCoeff(), 1e-10 * S_ogden.cwiseAbs().maxCoeff());

    // Pure dilatation: S = kappa * (J - 1) * J * C^-1.
    for (double J : {0.85, 1.0, 1.15}) {
        const ChMatrix33d F_vol = std::cbrt(J) * ChMatrix33d::Identity();
        ChStressTensor<> S;
        sig.ComputeStress(S, F_vol, nullptr, nullptr, nullptr);
        const double S_exp = kappa * (J - 1.0) * J / std::pow(J, 2.0 / 3.0);
        for (int i = 0; i < 3; ++i)
            EXPECT_NEAR(S(i), S_exp, 1e-9 * std::max(1.0, std::abs(S_exp)));
        for (int i = 3; i < 6; ++i)
            EXPECT_NEAR(S(i), 0.0, 1e-9 * kappa);
        EXPECT_NEAR(sig.ComputeStrainEnergy(F_vol.transpose() * F_vol), 0.5 * kappa * (J - 1.0) * (J - 1.0), 1e-9 * kappa);
    }
}

TEST(FEA_signorini, tangent_finite_differences_and_small_strain) {
    const double C10 = -0.12e6;
    const double C01 = 0.58e6;
    const double C20 = 0.06e6;
    const double kappa = 2e7;
    ChMaterial3DStressSignorini mat(C10, C01, C20, kappa);

    // Reference configuration C = I matches isotropic linear elasticity with G0 = 2*(C10 + C01) and K = kappa.
    ChMatrixNM<double, 6, 6> C0;
    ChMatrixNM<double, 6, 6> D0;
    mat.ComputeTangentModulus(C0, &D0, ChMatrix33d::Identity(), nullptr, nullptr, nullptr);
    EXPECT_EQ(D0.cwiseAbs().maxCoeff(), 0.0);
    const double G0 = 2.0 * (C10 + C01);
    const double lambda0 = kappa - (2.0 / 3.0) * G0;
    EXPECT_NEAR(mat.GetSmallStrainShearModulus(), G0, 1e-12);
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(C0(i, i), lambda0 + 2.0 * G0, 1e-9 * kappa);
        for (int j = 0; j < 3; ++j) {
            if (i != j)
                EXPECT_NEAR(C0(i, j), lambda0, 1e-9 * kappa);
        }
        EXPECT_NEAR(C0(i + 3, i + 3), G0, 1e-9 * kappa);
    }

    // General finite-strain non-diagonal deformation gradient.
    ChMatrix33d F;
    F << 1.4, 0.25, -0.1,  //
        0.05, 0.85, 0.15,  //
        -0.08, 0.04, 1.1;
    const ChMatrix33d C_def = F.transpose() * F;
    const ChMatrix33d E = 0.5 * (C_def - ChMatrix33d::Identity());

    ChMatrixNM<double, 6, 6> C_tan;
    mat.ComputeElasticTangentModulus(C_tan, C_def);
    EXPECT_LT((C_tan - C_tan.transpose()).cwiseAbs().maxCoeff(), 1e-10 * C_tan.cwiseAbs().maxCoeff());

    const auto C_fd = TangentFiniteDiff([&](const ChMatrix33d& F_p, ChStressTensor<>& S_out) { mat.ComputeStress(S_out, F_p, nullptr, nullptr, nullptr); }, E, 1e-7);
    EXPECT_LT((C_tan - C_fd).cwiseAbs().maxCoeff() / C_tan.cwiseAbs().maxCoeff(), 1e-6);

    // Agreement with base-class forward finite-difference fallback.
    ChMatrixNM<double, 6, 6> C_base_fd;
    mat.ChMaterial3DHyperelastic::ComputeElasticTangentModulus(C_base_fd, C_def);
    EXPECT_LT((C_tan - C_base_fd).cwiseAbs().maxCoeff() / C_tan.cwiseAbs().maxCoeff(), 1e-4);

    // Non-finite and singular C must return finite zero stress and tangent.
    ChMatrix33d C_bad = ChMatrix33d::Identity();
    C_bad(0, 0) = -1.0;
    ChStressTensor<> S_bad;
    ChMatrixNM<double, 6, 6> C_tan_bad;
    mat.ComputeElasticStress(S_bad, C_bad);
    mat.ComputeElasticTangentModulus(C_tan_bad, C_bad);
    EXPECT_EQ(S_bad.cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(C_tan_bad.cwiseAbs().maxCoeff(), 0.0);
}

TEST(FEA_signorini, single_hex8_newton_convergence) {
    auto mat = chrono_types::make_shared<ChMaterial3DStressSignorini>(-0.1e6, 0.6e6, 0.05e6, 2e7);
    auto disp = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(disp);
    model->material = mat;
    model->SetAutomaticGravity(false);

    const double X[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::vector<ChVector3d> x;
    for (int i = 0; i < 8; ++i) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(ChVector3d(X[i][0], X[i][1], X[i][2]));
        nodes.push_back(node);
        x.push_back(ChVector3d(X[i][0], X[i][1], X[i][2]));
    }
    auto elem = chrono_types::make_shared<ChFieldElementHexahedron8>();
    elem->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    model->AddElement(elem);
    for (auto& node : nodes)
        disp->AddNode(node);
    model->InitialDataSetup();

    std::vector<int> free_dofs;
    for (int i : {2, 3, 6, 7})
        free_dofs.push_back(3 * i + 1);
    for (int i : {4, 5, 6, 7})
        free_dofs.push_back(3 * i + 2);

    const double stretch = 1.6;
    for (int i : {1, 2, 5, 6})
        x[i].x() = stretch;

    const int nf = static_cast<int>(free_dofs.size());
    int converged_iter = 1000;
    for (int iter = 0; iter < 15; ++iter) {
        for (size_t i = 0; i < nodes.size(); ++i)
            disp->NodeData(nodes[i]).SetPos(x[i]);
        ChVectorDynamic<> Fi(24);
        model->ElementComputeInternalLoads(elem, model->ElementData(elem), Fi);
        ChVectorDynamic<> R(nf);
        for (int a = 0; a < nf; ++a)
            R(a) = Fi(free_dofs[a]);
        if (R.lpNorm<Eigen::Infinity>() < 1e-8 * 1e6) {
            converged_iter = iter;
            break;
        }
        ChMatrixDynamic<> K(24, 24);
        model->ElementComputeKRMmatrices(elem, model->ElementData(elem), K, 1.0, 0.0, 0.0);
        ChMatrixDynamic<> Kff(nf, nf);
        for (int a = 0; a < nf; ++a)
            for (int b = 0; b < nf; ++b)
                Kff(a, b) = K(free_dofs[a], free_dofs[b]);
        const ChVectorDynamic<> dx = Kff.lu().solve(R);
        for (int a = 0; a < nf; ++a)
            x[free_dofs[a] / 3][free_dofs[a] % 3] += dx(a);
    }
    EXPECT_LE(converged_iter, 7);
    const ChStressTensor<> S = model->ElementData(elem).matpoints_data_aux[0].S_pk2;
    EXPECT_GT(S.XX(), 0.0);
    EXPECT_NEAR(S.YY(), 0.0, 1e-6 * S.XX());
    EXPECT_NEAR(S.ZZ(), 0.0, 1e-6 * S.XX());
}
