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
// Unit tests for ChCmsAssembly support of 3-DOF translational FEA nodes
// (ChNodeFEAxyz), mixed 3-DOF / 6-DOF assemblies, and preservation of
// nonsymmetric (e.g., skew-symmetric gyroscopic) reduced damping matrices.
//
// =============================================================================

#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include <Eigen/Eigenvalues>

#include "gtest/gtest.h"

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaCorot_20.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChModalAnalysisUndamped.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChGeneralizedEigenSolver.h"
#include "chrono_modal/ChCmsAssembly.h"
#include "chrono_modal/ChCmsDamping.h"

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::modal;

namespace {

// Damping model injecting a skew-symmetric gyroscopic matrix into m_R_red.
class SkewGyroDamping : public ChCmsDamping {
  public:
    explicit SkewGyroDamping(double strength) : m_strength(strength) {}

    virtual void ComputeR(ChCmsAssembly& assembly,
                          const ChMatrixDynamic<>& M_red,
                          const ChMatrixDynamic<>& K_red,
                          const ChMatrixDynamic<>& Psi,
                          ChMatrixDynamic<>& R_red) const override {
        const Eigen::Index n = M_red.rows();
        R_red.setZero(n, n);
        for (Eigen::Index i = 0; i + 1 < n; ++i) {
            R_red(i, i + 1) = m_strength * static_cast<double>(i + 1);
            R_red(i + 1, i) = -m_strength * static_cast<double>(i + 1);
        }
    }

  private:
    double m_strength;
};

}  // namespace

TEST(ChCmsAssembly, CraigBampton_Hex20_SolidBlock) {
    const double Lx = 0.6;
    const double Ly = 0.2;
    const double Lz = 0.2;
    const int nx = 2;
    const double rho = 2700.0;
    const double E = 7.0e10;
    const double nu = 0.3;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto cms = chrono_types::make_shared<ChCmsAssembly>();
    cms->SetReductionType(ChCmsAssembly::ReductionType::CRAIG_BAMPTON);
    cms->SetInternalNodesUpdate(true);
    cms->SetModalAutomaticGravity(false);
    sys.Add(cms);

    auto mesh_bnd = chrono_types::make_shared<ChMesh>();
    auto mesh_int = chrono_types::make_shared<ChMesh>();
    mesh_bnd->SetAutomaticGravity(false);
    mesh_int->SetAutomaticGravity(false);
    cms->AddMesh(mesh_bnd);
    cms->AddInternalMesh(mesh_int);

    auto mat = chrono_types::make_shared<ChContinuumElastic>();
    mat->SetYoungModulus(E);
    mat->SetPoissonRatio(nu);
    mat->SetDensity(rho);

    // Build a 2x1x1 Hex20 bar: 8 outer corner nodes on x=0 and x=Lx are boundary (24 DOFs);
    // all remaining nodes are internal.
    std::map<std::tuple<int, int, int>, std::shared_ptr<ChNodeFEAxyz>> node_map;
    std::vector<std::shared_ptr<ChNodeFEAxyz>> bnd_nodes;
    auto get_node = [&](int ix2, int iy2, int iz2) {
        const auto key = std::make_tuple(ix2, iy2, iz2);
        auto it = node_map.find(key);
        if (it != node_map.end())
            return it->second;
        const ChVector3d pos((Lx / (2 * nx)) * ix2, (Ly / 2.0) * iy2, (Lz / 2.0) * iz2);
        auto nd = chrono_types::make_shared<ChNodeFEAxyz>(pos);
        const bool is_outer_corner = (ix2 == 0 || ix2 == 2 * nx) && (iy2 == 0 || iy2 == 2) && (iz2 == 0 || iz2 == 2);
        if (is_outer_corner) {
            mesh_bnd->AddNode(nd);
            bnd_nodes.push_back(nd);
        } else {
            mesh_int->AddNode(nd);
        }
        node_map[key] = nd;
        return nd;
    };

    for (int ex = 0; ex < nx; ++ex) {
        const int x0 = 2 * ex;
        auto n0 = get_node(x0, 0, 0);
        auto n1 = get_node(x0 + 2, 0, 0);
        auto n2 = get_node(x0 + 2, 2, 0);
        auto n3 = get_node(x0, 2, 0);
        auto n4 = get_node(x0, 0, 2);
        auto n5 = get_node(x0 + 2, 0, 2);
        auto n6 = get_node(x0 + 2, 2, 2);
        auto n7 = get_node(x0, 2, 2);
        auto n8 = get_node(x0 + 1, 0, 0);
        auto n9 = get_node(x0 + 2, 1, 0);
        auto n10 = get_node(x0 + 1, 2, 0);
        auto n11 = get_node(x0, 1, 0);
        auto n12 = get_node(x0 + 1, 0, 2);
        auto n13 = get_node(x0 + 2, 1, 2);
        auto n14 = get_node(x0 + 1, 2, 2);
        auto n15 = get_node(x0, 1, 2);
        auto n16 = get_node(x0, 0, 1);
        auto n17 = get_node(x0 + 2, 0, 1);
        auto n18 = get_node(x0 + 2, 2, 1);
        auto n19 = get_node(x0, 2, 1);
        auto el = chrono_types::make_shared<ChElementHexaCorot_20>();
        el->SetNodes(n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15, n16, n17, n18, n19);
        el->SetMaterial(mat);
        mesh_int->AddElement(el);
    }

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    // Reference full free-free elastic frequency
    ChSparseMatrix K_full_sp, M_full_sp, Cq_full_sp;
    cms->GetSubassemblyMatrices(&K_full_sp, nullptr, &M_full_sp, &Cq_full_sp);
    const Eigen::MatrixXd K_full(K_full_sp);
    const Eigen::MatrixXd M_full(M_full_sp);
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es_full(K_full, M_full);
    ASSERT_EQ(es_full.info(), Eigen::Success);
    ASSERT_GT(es_full.eigenvalues().size(), 6);
    const double f1_full = std::sqrt(std::max(0.0, es_full.eigenvalues()(6))) / CH_2PI;

    // Craig-Bampton reduction with 6 internal modes and skew-symmetric damping check
    auto eigen_solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> modal_solver(6, 1e-3, true, false, eigen_solver);
    SkewGyroDamping skew_damping(2.5);
    cms->DoModalReduction(modal_solver, skew_damping);

    EXPECT_EQ(cms->GetNumCoordinatesVelBoundary(), 24u);
    EXPECT_EQ(cms->GetNumCoordinatesModal(), 6);

    // Reduced mass and stiffness matrices are symmetric and M_red is positive definite
    const auto& M_red = cms->GetModalMassMatrix();
    const auto& K_red = cms->GetModalStiffnessMatrix();
    const auto& R_red = cms->GetModalDampingMatrix();
    EXPECT_NEAR((M_red - M_red.transpose()).norm(), 0.0, 1e-10 * M_red.norm());
    EXPECT_NEAR((K_red - K_red.transpose()).norm(), 0.0, 1e-10 * K_red.norm());

    // Skew-symmetric damping matrix must NOT be symmetrized away
    EXPECT_GT(R_red.norm(), 0.0);
    EXPECT_NEAR((R_red + R_red.transpose()).norm(), 0.0, 1e-12 * R_red.norm());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_m(M_red);
    EXPECT_GT(es_m.eigenvalues().minCoeff(), 0.0);

    // Exact total translational mass along x, y, and z via rigid-body translation of the 8 boundary nodes
    const double m_exact = rho * Lx * Ly * Lz;
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd u = Eigen::VectorXd::Zero(M_red.rows());
        for (size_t i = 0; i < bnd_nodes.size(); ++i)
            u(static_cast<Eigen::Index>(3 * i + axis)) = 1.0;
        EXPECT_NEAR(u.dot(M_red * u), m_exact, 1e-10 * m_exact);
    }

    // First free-free elastic frequency of the reduced model matches the full model closely
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es_red(K_red, M_red);
    ASSERT_EQ(es_red.info(), Eigen::Success);
    const double f1_red = std::sqrt(std::max(0.0, es_red.eigenvalues()(6))) / CH_2PI;
    EXPECT_NEAR(f1_red, f1_full, 1e-2 * f1_full);

    // Exercise internal state recovery for 3-DOF nodes
    cms->UpdateInternalState(UpdateFlags::UPDATE_ALL_NO_VISUAL);
}

TEST(ChCmsAssembly, CraigBampton_Mixed3DOFAnd6DOF) {
    const double a = 0.2;
    const double rho = 2000.0;
    const double E = 1.0e8;
    const double nu = 0.3;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto cms = chrono_types::make_shared<ChCmsAssembly>();
    cms->SetReductionType(ChCmsAssembly::ReductionType::CRAIG_BAMPTON);
    cms->SetInternalNodesUpdate(true);
    cms->SetModalAutomaticGravity(false);
    sys.Add(cms);

    // 6-DOF boundary rigid body
    auto bnd_body = chrono_types::make_shared<ChBodyEasyBox>(0.1, 0.1, 0.1, rho);
    bnd_body->SetPos(ChVector3d(-0.2, 0.0, 0.0));
    cms->AddBody(bnd_body);

    // 3-DOF solid Hex8 mesh (8 outer corners in boundary mesh, 4 center-slice nodes in internal mesh)
    auto mesh_bnd = chrono_types::make_shared<ChMesh>();
    auto mesh_int = chrono_types::make_shared<ChMesh>();
    mesh_bnd->SetAutomaticGravity(false);
    mesh_int->SetAutomaticGravity(false);
    cms->AddMesh(mesh_bnd);
    cms->AddInternalMesh(mesh_int);

    auto mat = chrono_types::make_shared<ChContinuumElastic>();
    mat->SetYoungModulus(E);
    mat->SetPoissonRatio(nu);
    mat->SetDensity(rho);

    std::shared_ptr<ChNodeFEAxyz> n[3][2][2];
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                auto nd = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(ix * a, iy * a, iz * a));
                if (ix == 1)
                    mesh_int->AddNode(nd);
                else
                    mesh_bnd->AddNode(nd);
                n[ix][iy][iz] = nd;
            }
        }
    }
    for (int ix = 0; ix < 2; ++ix) {
        auto el = chrono_types::make_shared<ChElementHexaCorot_8>();
        el->SetNodes(n[ix][0][0], n[ix + 1][0][0], n[ix + 1][1][0], n[ix][1][0], n[ix][0][1], n[ix + 1][0][1], n[ix + 1][1][1], n[ix][1][1]);
        el->SetMaterial(mat);
        mesh_int->AddElement(el);
    }

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    auto eigen_solver = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> modal_solver(3, 1e-3, true, false, eigen_solver);
    cms->DoModalReduction(modal_solver);

    // 1 body (6 vel DOFs) + 8 boundary 3-DOF nodes (24 vel DOFs) = 30 boundary vel DOFs
    EXPECT_EQ(cms->GetNumCoordinatesVelBoundary(), 30u);
    EXPECT_EQ(cms->GetNumCoordinatesModal(), 3);

    // Total mass: body + 2*a^3*rho
    const double m_body = rho * 0.1 * 0.1 * 0.1;
    const double m_solid = rho * 2.0 * a * a * a;
    const double m_total = m_body + m_solid;
    const auto& M_red = cms->GetModalMassMatrix();
    for (int axis = 0; axis < 3; ++axis) {
        Eigen::VectorXd u = Eigen::VectorXd::Zero(M_red.rows());
        u(axis) = 1.0;  // body translation
        for (int i = 0; i < 8; ++i)
            u(6 + 3 * i + axis) = 1.0;  // 8 boundary 3-DOF nodes
        EXPECT_NEAR(u.dot(M_red * u), m_total, 1e-10 * m_total);
    }

    cms->UpdateInternalState(UpdateFlags::UPDATE_ALL_NO_VISUAL);
}

TEST(ChCmsAssembly, CraigBampton_Hex8_ClampedCantilever) {
    const double dx = 0.25;
    const double dy = 0.2;
    const double dz = 0.2;
    const int nx = 4;
    const double rho = 2700.0;
    const double E = 7.0e10;
    const double nu = 0.3;

    auto build_cantilever = [&](bool use_cms, ChSystemNSC& sys, std::shared_ptr<ChCmsAssembly>& cms_out) {
        sys.SetGravitationalAcceleration(VNULL);
        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.Add(ground);

        auto mesh_bnd = chrono_types::make_shared<ChMesh>();
        auto mesh_int = chrono_types::make_shared<ChMesh>();
        mesh_bnd->SetAutomaticGravity(false);
        mesh_int->SetAutomaticGravity(false);

        if (use_cms) {
            cms_out = chrono_types::make_shared<ChCmsAssembly>();
            cms_out->SetReductionType(ChCmsAssembly::ReductionType::CRAIG_BAMPTON);
            cms_out->SetInternalNodesUpdate(true);
            cms_out->SetModalAutomaticGravity(false);
            sys.Add(cms_out);
            cms_out->AddMesh(mesh_bnd);
            cms_out->AddInternalMesh(mesh_int);
        } else {
            sys.Add(mesh_int);
        }

        auto mat = chrono_types::make_shared<ChContinuumElastic>();
        mat->SetYoungModulus(E);
        mat->SetPoissonRatio(nu);
        mat->SetDensity(rho);

        std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes((nx + 1) * 4);
        auto idx = [](int ix, int iy, int iz) { return ix * 4 + iy * 2 + iz; };
        for (int ix = 0; ix <= nx; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    auto nd = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(ix * dx, iy * dy, iz * dz));
                    nodes[idx(ix, iy, iz)] = nd;
                    if (use_cms && ix == 0) {
                        mesh_bnd->AddNode(nd);
                        auto lk = chrono_types::make_shared<ChLinkNodeFrameGeneric>(true, true, true);
                        lk->Initialize(nd, ground);
                        sys.Add(lk);
                    } else {
                        mesh_int->AddNode(nd);
                        if (!use_cms && ix == 0)
                            nd->SetFixed(true);
                    }
                }
            }
        }
        for (int ex = 0; ex < nx; ++ex) {
            auto el = chrono_types::make_shared<ChElementHexaCorot_8>();
            el->SetNodes(nodes[idx(ex, 0, 0)], nodes[idx(ex + 1, 0, 0)], nodes[idx(ex + 1, 1, 0)], nodes[idx(ex, 1, 0)], nodes[idx(ex, 0, 1)], nodes[idx(ex + 1, 0, 1)],
                         nodes[idx(ex + 1, 1, 1)], nodes[idx(ex, 1, 1)]);
            el->SetMaterial(mat);
            mesh_int->AddElement(el);
        }

        sys.Setup();
        sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);
    };

    ChSystemNSC sys_full;
    std::shared_ptr<ChCmsAssembly> cms_unused;
    build_cantilever(false, sys_full, cms_unused);
    auto eig_full = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> ma_full(2, 1e-3, true, false, eig_full);
    ChMatrixDynamic<std::complex<double>> ev_full;
    ChVectorDynamic<std::complex<double>> ew_full;
    ChVectorDynamic<double> freq_full;
    ASSERT_GT(ma_full.Solve(sys_full.GetAssembly(), ev_full, ew_full, freq_full), 0);
    const double f1_full = freq_full(0);
    ASSERT_GT(f1_full, 1.0);

    ChSystemNSC sys_cms;
    std::shared_ptr<ChCmsAssembly> cms;
    build_cantilever(true, sys_cms, cms);
    auto eig_cms = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> ma_cms(12, 1e-3, true, false, eig_cms);
    cms->DoModalReduction(ma_cms);
    sys_cms.Setup();
    sys_cms.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    auto eig_red = chrono_types::make_shared<ChGeneralizedEigenSolverKrylovSchur>();
    ChModalAnalysisUndamped<ChGeneralizedEigenSolverKrylovSchur> ma_red(2, 1e-3, true, false, eig_red);
    ChMatrixDynamic<std::complex<double>> ev_red;
    ChVectorDynamic<std::complex<double>> ew_red;
    ChVectorDynamic<double> freq_red;
    ASSERT_GT(ma_red.Solve(sys_cms.GetAssembly(), ev_red, ew_red, freq_red), 0);
    const double f1_cms = freq_red(0);
    EXPECT_GT(f1_cms, 1.0);
    EXPECT_NEAR(f1_cms, f1_full, 1e-3 * f1_full);
}
