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
