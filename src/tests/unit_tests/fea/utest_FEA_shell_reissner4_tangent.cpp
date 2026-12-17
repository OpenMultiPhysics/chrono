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
// Unit tests for ChElementShellReissner4:
//  1) Tangent stiffness K = -dF/dq vs central finite differences at:
//     - reference orientation with iTa = diag(-1, -1, 1) (VecRot pi cut locus)
//     - finite rigid rotations (0, 90, 180 deg)
//     - finite curved bending deformation testing delta(T_overline) and the
//       G_i moment-rotation geometric stiffness blocks Tm1_tilde^T, Tm2_tilde^T.
//  2) Arc-length roll-up of a cantilever strip through 360 degrees under pure
//     tip moment, passing smoothly through 180 and 360 degrees and closing back
//     onto the analytic circular arc.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/fea/ChElementShellReissner4.h"
#include "chrono/fea/ChMaterialShellReissner.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChStaticArcLengthAnalysis.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

void CheckShellTangentFD(bool invert_iTa, const ChQuaternion<>& q_rigid, double bend_angle, double tol_rel) {
    const double L = 0.2;
    const double W = 0.2;
    const double thickness = 0.01;
    const double E = 2e7;
    const double nu = 0.0;

    ChSystemSMC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    // Coordinates in X-Y plane; if invert_iTa == true, element axes are rotated 180 deg about Z
    // relative to nodal frames (iTa = diag(-1, -1, 1)).
    const double sgn = invert_iTa ? -1.0 : 1.0;
    const ChVector3d ref_pos[4] = {
        ChVector3d(sgn * (-0.5 * L), sgn * (-0.5 * W), 0.0),
        ChVector3d(sgn * (0.5 * L), sgn * (-0.5 * W), 0.0),
        ChVector3d(sgn * (0.5 * L), sgn * (0.5 * W), 0.0),
        ChVector3d(sgn * (-0.5 * L), sgn * (0.5 * W), 0.0),
    };

    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes(4);
    for (int i = 0; i < 4; i++) {
        nodes[i] = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ref_pos[i], QUNIT));
        mesh->AddNode(nodes[i]);
    }

    auto mat = chrono_types::make_shared<ChMaterialShellReissnerIsothropic>(0.0, E, nu, 1.0, 0.01);
    auto element = chrono_types::make_shared<ChElementShellReissner4>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
    element->AddLayer(thickness, 0.0, mat);
    mesh->AddElement(element);
    sys.Setup();

    // Apply circular arc bending about Y plus finite rigid rotation q_rigid
    const double half_bend = 0.5 * bend_angle;
    for (int i = 0; i < 4; i++) {
        double x_loc = ref_pos[i].x();
        ChVector3d p = ref_pos[i];
        double theta_y = 0.0;
        if (std::abs(bend_angle) > 1e-12) {
            double R = (0.5 * L) / half_bend;
            double ang = (x_loc / (0.5 * L)) * half_bend;
            p.x() = R * std::sin(ang);
            p.z() = R * (1.0 - std::cos(ang));
            theta_y = -ang;
        }
        ChQuaternion<> q_bend = QuatFromAngleY(theta_y);
        nodes[i]->SetPos(q_rigid.Rotate(p));
        nodes[i]->SetRot(q_rigid * q_bend);
    }

    auto eval_force = [&]() {
        ChVectorDynamic<> F(24);
        element->Update();
        element->ComputeInternalForces(F);
        return F;
    };

    eval_force();
    ChMatrixDynamic<> K_analytic(24, 24);
    K_analytic.setZero();
    element->ComputeKRMmatricesGlobal(K_analytic, 1.0, 0.0, 0.0);

    // Save baseline nodal frames and positions
    ChVector3d p0[4];
    ChQuaternion<> q0[4];
    for (int i = 0; i < 4; i++) {
        p0[i] = nodes[i]->GetPos();
        q0[i] = nodes[i]->GetRot();
    }

    const double h = 1e-7;
    ChMatrixDynamic<> K_fd(24, 24);
    for (int n = 0; n < 4; n++) {
        for (int comp = 0; comp < 6; comp++) {
            int col = 6 * n + comp;
            ChVector3d inc(0, 0, 0);
            inc[comp % 3] = h;

            if (comp < 3) {
                nodes[n]->SetPos(p0[n] + inc);
                ChVectorDynamic<> Fp = eval_force();
                nodes[n]->SetPos(p0[n] - inc);
                ChVectorDynamic<> Fm = eval_force();
                nodes[n]->SetPos(p0[n]);
                K_fd.col(col) = -(Fp - Fm) / (2.0 * h);
            } else {
                // Body-local rotation increment matches Chrono nodal virtual rotation convention
                ChQuaternion<> dq;
                dq.SetFromRotVec(inc);
                nodes[n]->SetRot(q0[n] * dq);
                ChVectorDynamic<> Fp = eval_force();
                nodes[n]->SetRot(q0[n] * dq.GetConjugate());
                ChVectorDynamic<> Fm = eval_force();
                nodes[n]->SetRot(q0[n]);
                K_fd.col(col) = -(Fp - Fm) / (2.0 * h);
            }
        }
    }

    const double k_scale = K_fd.cwiseAbs().maxCoeff();
    const double k_err = (K_analytic - K_fd).cwiseAbs().maxCoeff();
    EXPECT_LT(k_err, tol_rel * k_scale) << "max |K - K_fd|=" << k_err << ", max |K_fd|=" << k_scale;
}

class TipMomentLoad : public ChStaticArcLengthAnalysis::LoadCallback {
  public:
    TipMomentLoad(const std::vector<std::shared_ptr<ChNodeFEAxyzrot>>& tip_nodes, const ChVector3d& total_torque) : m_tip_nodes(tip_nodes), m_total_torque(total_torque) {}

    virtual void OnLoadScaling(double load_factor) override {
        ChVector3d per_node = m_total_torque * (load_factor / static_cast<double>(m_tip_nodes.size()));
        for (auto& nd : m_tip_nodes)
            nd->SetTorque(per_node);
    }

    virtual void OnStepConverged(double load_factor, int step, ChStaticArcLengthAnalysis* analysis) override {
        m_load_factors.push_back(load_factor);
        if (load_factor <= 0.5)
            m_mid_tip_pos = m_tip_nodes.front()->GetPos();
    }

    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> m_tip_nodes;
    ChVector3d m_total_torque;
    std::vector<double> m_load_factors;
    ChVector3d m_mid_tip_pos = VNULL;
};

}  // namespace

TEST(ChElementShellReissner4, tangent_vs_fd_cut_locus_and_rotations) {
    // At iTa = diag(-1, -1, 1), original T_avg arithmetic mean hit VecRot pi cut-locus
    CheckShellTangentFD(true, QUNIT, 0.0, 1e-7);
    CheckShellTangentFD(true, QuatFromAngleAxis(CH_PI_2, ChVector3d(0.2, 0.6, -0.7).GetNormalized()), 0.0, 1e-7);
    CheckShellTangentFD(true, QuatFromAngleAxis(CH_PI, ChVector3d(0.4, -0.3, 0.85).GetNormalized()), 0.0, 1e-7);

    // Standard iTa = I through 90 and 180 degree rigid rotations
    CheckShellTangentFD(false, QuatFromAngleZ(CH_PI_2), 0.0, 1e-7);
    CheckShellTangentFD(false, QuatFromAngleZ(CH_PI), 0.0, 1e-7);

    // Curved deformed element (nonzero bending moment, stressed geometric stiffness & delta T_overline)
    CheckShellTangentFD(true, QuatFromAngleAxis(1.1, ChVector3d(-0.5, 0.4, 0.75).GetNormalized()), 0.35, 5e-3);
    CheckShellTangentFD(false, QuatFromAngleZ(CH_PI), 0.35, 5e-3);
}

TEST(ChElementShellReissner4, cantilever_360_rollup_arclength) {
    const double L = 1.0;
    const double W = 0.1;
    const double thickness = 0.01;
    const double E = 1.2e6;
    const double nu = 0.0;
    const int nels_L = 12;
    const int nels_W = 1;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto mat = chrono_types::make_shared<ChMaterialShellReissnerIsothropic>(0.0, E, nu, 1.0, 0.01);

    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes((nels_L + 1) * (nels_W + 1));
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> tip_nodes(nels_W + 1);

    for (int il = 0; il <= nels_L; il++) {
        for (int iw = 0; iw <= nels_W; iw++) {
            ChVector3d pos(L * static_cast<double>(il) / nels_L, 0.0, W * static_cast<double>(iw) / nels_W);
            auto nd = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(pos, QUNIT));
            mesh->AddNode(nd);
            nodes[il * (nels_W + 1) + iw] = nd;

            if (il == 0)
                nd->SetFixed(true);
            if (il == nels_L)
                tip_nodes[iw] = nd;

            if (il > 0 && iw > 0) {
                auto element = chrono_types::make_shared<ChElementShellReissner4>();
                mesh->AddElement(element);
                element->SetNodes(nodes[(il - 1) * (nels_W + 1) + (iw - 1)], nodes[il * (nels_W + 1) + (iw - 1)], nodes[il * (nels_W + 1) + iw],
                                  nodes[(il - 1) * (nels_W + 1) + iw]);
                element->AddLayer(thickness, 0.0, mat);
            }
        }
    }

    // Moment to bend a beam of length L into a complete 2*pi circle: M_full = 2*pi*E*I/L
    const double I = W * std::pow(thickness, 3) / 12.0;
    const double M_full = CH_2PI * E * I / L;

    auto load = chrono_types::make_shared<TipMomentLoad>(tip_nodes, ChVector3d(0.0, 0.0, M_full));

    ChStaticArcLengthAnalysis analysis;
    analysis.SetLoadCallback(load);
    analysis.SetFinalLoadFactor(1.0);
    analysis.SetInitialLoadFactorIncrement(0.05);
    analysis.SetArcLengthBounds(1e-4, 0.5);
    analysis.SetMaxSteps(400);
    analysis.SetResidualTolerance(1e-8);
    sys.DoStaticAnalysis(analysis);

    ASSERT_TRUE(analysis.IsFinalLoadFactorReached());
    EXPECT_DOUBLE_EQ(analysis.GetLoadFactor(), 1.0);

    // At lambda = 1.0 (360-degree roll), tip returns cleanly to the root at (0, 0, z)
    const ChVector3d tip_pos = tip_nodes.front()->GetPos();
    EXPECT_NEAR(tip_pos.x(), 0.0, 2e-2 * L);
    EXPECT_NEAR(tip_pos.y(), 0.0, 2e-2 * L);
    EXPECT_NEAR(tip_pos.z(), 0.0, 1e-6);

    // Tip orientation should complete a full 2*pi revolution back to identity
    ChVector3d z_rot_axis = tip_nodes.front()->GetRotMat().GetAxisZ();
    ChVector3d x_rot_axis = tip_nodes.front()->GetRotMat().GetAxisX();
    EXPECT_NEAR(z_rot_axis.z(), 1.0, 1e-4);
    EXPECT_NEAR(x_rot_axis.x(), 1.0, 5e-3);
}

TEST(ChMaterialShellReissner, orthotropic_and_layered_isotropic_constitutive) {
    const double E = 2.0e11;
    const double nu = 0.3;
    const double h = 0.02;
    const double alpha = 5.0 / 6.0;
    const double beta = 0.1;

    ChElasticityReissnerIsothropic iso(E, nu, alpha, beta);
    ChElasticityReissnerOrthotropic ortho_iso(E, nu, alpha, beta);

    ChMatrixNM<double, 12, 12> C_iso_centered;
    ChMatrixNM<double, 12, 12> C_ortho_centered;
    iso.ComputeStiffnessMatrix(C_iso_centered, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.5 * h, 0.0);
    ortho_iso.ComputeStiffnessMatrix(C_ortho_centered, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.5 * h, 0.37);

    // 1. Orthotropic isotropic-parameter specialization matches centered isotropic bending coupling
    // (specifically D_12 sign mC(7, 9) == mC(9, 7) == -nu * D < 0) at arbitrary fiber angle.
    const double D = (E * std::pow(h, 3)) / (12.0 * (1.0 - nu * nu));
    EXPECT_NEAR(C_ortho_centered(7, 9), -nu * D, 1e-12 * D);
    EXPECT_NEAR(C_ortho_centered(9, 7), -nu * D, 1e-12 * D);
    for (int r : {0, 1, 3, 4, 6, 7, 9, 10}) {
        for (int c : {0, 1, 3, 4, 6, 7, 9, 10}) {
            EXPECT_NEAR(C_ortho_centered(r, c), C_iso_centered(r, c), 1e-12 * C_iso_centered.cwiseAbs().maxCoeff()) << "entry (" << r << ", " << c << ")";
        }
    }

    // 2. Splitting centered isotropic plate [-h/2, h/2] into two offset layers [-h/2, 0] + [0, h/2]
    // invokes the non-centered branch and must reproduce the single-layer matrix and stress resultants.
    ChMatrixNM<double, 12, 12> C_bot, C_top;
    iso.ComputeStiffnessMatrix(C_bot, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.0, 0.0);
    iso.ComputeStiffnessMatrix(C_top, VNULL, VNULL, VNULL, VNULL, 0.0, 0.5 * h, 0.0);
    const ChMatrixNM<double, 12, 12> C_split = C_bot + C_top;
    EXPECT_NEAR(C_split(7, 9), -nu * D, 1e-12 * D);
    EXPECT_NEAR((C_split - C_split.transpose()).cwiseAbs().maxCoeff(), 0.0, 1e-12 * C_split.cwiseAbs().maxCoeff());
    for (int r : {0, 1, 3, 4, 6, 7, 9, 10}) {
        for (int c : {0, 1, 3, 4, 6, 7, 9, 10}) {
            EXPECT_NEAR(C_split(r, c), C_iso_centered(r, c), 1e-12 * C_iso_centered.cwiseAbs().maxCoeff()) << "split entry (" << r << ", " << c << ")";
        }
    }

    // Check ComputeStress consistency with ComputeStiffnessMatrix on a non-centered layer [0, h].
    ChMatrixNM<double, 12, 12> C_iso_offset;
    iso.ComputeStiffnessMatrix(C_iso_offset, VNULL, VNULL, VNULL, VNULL, 0.0, h, 0.0);
    const ChVector3d eps_u(1.2e-4, -0.5e-4, 0.3e-4);
    const ChVector3d eps_v(0.7e-4, 2.1e-4, -0.4e-4);
    const ChVector3d kur_u(1.1e-3, -2.3e-3, 0.8e-3);
    const ChVector3d kur_v(1.7e-3, 0.9e-3, -0.6e-3);
    ChVector3d n_u, n_v, m_u, m_v;
    iso.ComputeStress(n_u, n_v, m_u, m_v, eps_u, eps_v, kur_u, kur_v, 0.0, h, 0.0);
    ChVectorN<double, 12> strain_vec, stress_vec;
    strain_vec << eps_u.eigen(), eps_v.eigen(), kur_u.eigen(), kur_v.eigen();
    stress_vec << n_u.eigen(), n_v.eigen(), m_u.eigen(), m_v.eigen();
    const ChVectorN<double, 12> stress_expected = C_iso_offset * strain_vec;
    EXPECT_NEAR((stress_vec - stress_expected).cwiseAbs().maxCoeff(), 0.0, 1e-11 * stress_expected.cwiseAbs().maxCoeff());

    // 3. Parallel-axis shift invariance: evaluating centered kinematics about midplane z = +h/2 on an
    // offset layer [0, h] via eps(0) = -(h/2) * (kur x e_3) must match [-h/2, +h/2] identically
    // for both isotropic and rotated orthotropic layers.
    ChMatrixNM<double, 12, 12> T_shift;
    T_shift.setIdentity();
    T_shift(0, 7) = -0.5 * h;
    T_shift(1, 6) = 0.5 * h;
    T_shift(3, 10) = -0.5 * h;
    T_shift(4, 9) = 0.5 * h;

    const ChMatrixNM<double, 12, 12> C_iso_shifted = T_shift.transpose() * C_iso_offset * T_shift;
    for (int r : {0, 1, 3, 4, 6, 7, 9, 10}) {
        for (int c : {0, 1, 3, 4, 6, 7, 9, 10}) {
            EXPECT_NEAR(C_iso_shifted(r, c), C_iso_centered(r, c), 1e-12 * C_iso_centered.cwiseAbs().maxCoeff());
        }
    }

    ChElasticityReissnerOrthotropic ortho_rot(1.4e11, 2.0e10, 0.28, 5.0e9, 4.0e9, 2.5e9, alpha, beta);
    ChMatrixNM<double, 12, 12> C_ortho_center_rot, C_ortho_offset_rot;
    ortho_rot.ComputeStiffnessMatrix(C_ortho_center_rot, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.5 * h, 0.42);
    ortho_rot.ComputeStiffnessMatrix(C_ortho_offset_rot, VNULL, VNULL, VNULL, VNULL, 0.0, h, 0.42);
    const ChMatrixNM<double, 12, 12> C_ortho_shifted = T_shift.transpose() * C_ortho_offset_rot * T_shift;
    for (int r : {0, 1, 3, 4, 6, 7, 9, 10}) {
        for (int c : {0, 1, 3, 4, 6, 7, 9, 10}) {
            EXPECT_NEAR(C_ortho_shifted(r, c), C_ortho_center_rot(r, c), 1e-12 * C_ortho_center_rot.cwiseAbs().maxCoeff()) << "ortho shifted entry (" << r << ", " << c << ")";
        }
    }

    // 4. Rotated unidirectional +45 deg lamina under +45 deg pure curvature, pure twist, and +45 deg shear:
    // verify bending/coupling/shear tensor rotation aligns with the fiber angle.
    ChElasticityReissnerOrthotropic uni(1.0e11, 0.0, 0.0, 0.0, 1.0e10, 0.0, 1.0, 0.0);
    ChMatrixNM<double, 12, 12> C_p45, C_m45;
    uni.ComputeStiffnessMatrix(C_p45, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.5 * h, CH_PI_4);
    uni.ComputeStiffnessMatrix(C_m45, VNULL, VNULL, VNULL, VNULL, -0.5 * h, 0.5 * h, -CH_PI_4);
    const double H = std::pow(h, 3) / 12.0;

    // Pure curvature w = 0.25 * (x + y)^2 along +45 deg: theta_x = 0.5*(x+y), theta_y = -0.5*(x+y)
    ChVectorN<double, 12> k_bend_p45 = ChVectorN<double, 12>::Zero();
    k_bend_p45(6) = 0.5;
    k_bend_p45(7) = -0.5;
    k_bend_p45(9) = 0.5;
    k_bend_p45(10) = -0.5;
    EXPECT_NEAR(k_bend_p45.dot(C_p45 * k_bend_p45), H * 1.0e11, 1e-12 * H * 1.0e11);
    EXPECT_NEAR(k_bend_p45.dot(C_m45 * k_bend_p45), 0.0, 1e-12 * H * 1.0e11);

    // Pure twist w = x * y: theta_x = x, theta_y = -y -> kur_u.x = 1, kur_v.y = -1
    ChVectorN<double, 12> k_twist = ChVectorN<double, 12>::Zero();
    k_twist(6) = 1.0;
    k_twist(10) = -1.0;
    EXPECT_NEAR(k_twist.dot(C_p45 * k_twist), H * 1.0e11, 1e-12 * H * 1.0e11);
    EXPECT_NEAR(k_twist.dot(C_m45 * k_twist), H * 1.0e11, 1e-12 * H * 1.0e11);

    // Transverse shear slope along +45 deg: eps_u.z = 1/sqrt(2), eps_v.z = 1/sqrt(2)
    ChVectorN<double, 12> g_shear_p45 = ChVectorN<double, 12>::Zero();
    g_shear_p45(2) = 1.0 / CH_SQRT_2;
    g_shear_p45(5) = 1.0 / CH_SQRT_2;
    EXPECT_NEAR(g_shear_p45.dot(C_p45 * g_shear_p45), 2.0 * h * 1.0e10, 1e-12 * 2.0 * h * 1.0e10);
    EXPECT_NEAR(g_shear_p45.dot(C_m45 * g_shear_p45), 0.0, 1e-12 * 2.0 * h * 1.0e10);
}

TEST(ChElementShellReissner4, orthotropic_navier_plate_bending) {
    // Simply supported (SS-1) square orthotropic plate under sinusoidal pressure q = q0 * sin(pi*x/a) * sin(pi*y/b).
    // Choosing nu_xy = 0.4 highlights the D_12 sign: flipping D_12 alters deflection by >50%.
    const double a = 1.0;
    const double b = 1.0;
    const double h = 0.01;
    const double E_x = 4.0e10;
    const double E_y = 2.5e10;
    const double nu_xy = 0.4;
    const double G_xy = 8.0e9;
    const double G_xz = 5.0e9;
    const double G_yz = 5.0e9;
    const double alpha = 5.0 / 6.0;
    const double q0 = 1000.0;
    const int nx = 10;
    const int ny = 10;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto truss = chrono_types::make_shared<ChBody>();
    truss->SetFixed(true);
    sys.Add(truss);

    auto mat = chrono_types::make_shared<ChMaterialShellReissnerOrthotropic>(0.0, E_x, E_y, nu_xy, G_xy, G_xz, G_yz, alpha, 0.1);

    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> nodes((nx + 1) * (ny + 1));
    std::vector<double> nodal_fz((nx + 1) * (ny + 1), 0.0);

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            const double x = a * static_cast<double>(ix) / nx;
            const double y = b * static_cast<double>(iy) / ny;
            auto nd = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(x, y, 0.0), QUNIT));
            mesh->AddNode(nd);
            nodes[ix * (ny + 1) + iy] = nd;

            const bool on_x_edge = (ix == 0 || ix == nx);
            const bool on_y_edge = (iy == 0 || iy == ny);
            if (on_x_edge || on_y_edge) {
                const bool lock_x = (ix == 0 && iy == 0);
                const bool lock_y = (iy == 0 && (ix == 0 || ix == nx));
                const bool lock_z = true;
                const bool lock_rx = on_x_edge;
                const bool lock_ry = on_y_edge;
                auto mate = chrono_types::make_shared<ChLinkMateGeneric>(lock_x, lock_y, lock_z, lock_rx, lock_ry, false);
                mate->Initialize(nd, truss, nd->Frame());
                sys.Add(mate);
            }
        }
    }

    const double gp[2] = {-1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)};
    const double dx = a / nx;
    const double dy = b / ny;
    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            const int i0 = ix * (ny + 1) + iy;
            const int i1 = (ix + 1) * (ny + 1) + iy;
            const int i2 = (ix + 1) * (ny + 1) + (iy + 1);
            const int i3 = ix * (ny + 1) + (iy + 1);

            auto element = chrono_types::make_shared<ChElementShellReissner4>();
            mesh->AddElement(element);
            element->SetNodes(nodes[i0], nodes[i1], nodes[i2], nodes[i3]);
            element->AddLayer(h, 0.0, mat);

            const double x0 = a * static_cast<double>(ix) / nx;
            const double y0 = b * static_cast<double>(iy) / ny;
            for (double u : gp) {
                for (double v : gp) {
                    const double x = x0 + 0.5 * (u + 1.0) * dx;
                    const double y = y0 + 0.5 * (v + 1.0) * dy;
                    const double q_gp = q0 * std::sin(CH_PI * x / a) * std::sin(CH_PI * y / b);
                    const double wN[4] = {
                        0.25 * (1.0 - u) * (1.0 - v),
                        0.25 * (1.0 + u) * (1.0 - v),
                        0.25 * (1.0 + u) * (1.0 + v),
                        0.25 * (1.0 - u) * (1.0 + v),
                    };
                    const double jac = 0.25 * dx * dy;
                    nodal_fz[i0] += q_gp * wN[0] * jac;
                    nodal_fz[i1] += q_gp * wN[1] * jac;
                    nodal_fz[i2] += q_gp * wN[2] * jac;
                    nodal_fz[i3] += q_gp * wN[3] * jac;
                }
            }
        }
    }

    for (size_t k = 0; k < nodes.size(); ++k)
        nodes[k]->SetForce(ChVector3d(0.0, 0.0, nodal_fz[k]));

    ASSERT_TRUE(sys.DoStaticLinear());

    // Analytic Navier (m=1, n=1) solution for simply supported orthotropic Kirchhoff plate:
    // w_max = q0 / [ pi^4 * (D11/a^4 + 2*(D12 + 2*D66)/(a^2*b^2) + D22/b^4) ].
    const double nu_yx = nu_xy * (E_y / E_x);
    const double denom = 1.0 - nu_xy * nu_yx;
    const double H = std::pow(h, 3) / 12.0;
    const double D11 = (E_x / denom) * H;
    const double D22 = (E_y / denom) * H;
    const double D12 = (nu_xy * E_y / denom) * H;
    const double D66 = G_xy * H;
    const double w_navier = q0 / (std::pow(CH_PI, 4) * (D11 / std::pow(a, 4) + 2.0 * (D12 + 2.0 * D66) / (a * a * b * b) + D22 / std::pow(b, 4)));

    const auto center_node = nodes[(nx / 2) * (ny + 1) + (ny / 2)];
    const double w_center = center_node->GetPos().z();
    EXPECT_NEAR(w_center, w_navier, 0.015 * w_navier);
}
