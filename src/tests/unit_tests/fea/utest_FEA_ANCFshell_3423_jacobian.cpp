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
// Unit test for the Jacobians of the internal forces of ChElementShellANCF_3423.
//
// The stiffness matrix K = -dF/dq and the damping matrix R = -dF/dv returned by ComputeKRMmatricesGlobal are compared
// with central finite differences of ComputeInternalForces, for one element with a curved and skewed reference
// configuration, an orthotropic fiber angle, a finite rotation and strain of the current configuration, and nodal
// velocities made of a rigid rotation plus a strain rate. With structural damping, the damping force depends on the
// coordinates as well (the strain rate is strainD(q) * v), which matters for meshes that rotate fast (e.g., tires).
//
// =============================================================================

#include <cmath>
#include <random>

#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/physics/ChSystemNSC.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static void CheckJacobians(double alpha_damp, double spin) {
    const double L = 1.0;   // element side
    const double t = 0.1;   // thickness
    const double R0 = 1.0;  // radius of the cylindrical reference surface

    ChSystemNSC sys;
    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    // Reference configuration: skewed patch of a cylinder with axis y
    std::vector<std::shared_ptr<ChNodeFEAxyzD>> nodes;
    const double uv[4][2] = {{-L / 2, -L / 2}, {L / 2, -L / 2}, {L / 2, L / 2}, {-L / 2, L / 2}};
    for (int i = 0; i < 4; i++) {
        double th = uv[i][0] / R0;
        double y = uv[i][1] + 0.1 * uv[i][0];
        ChVector3d dir(std::sin(th), 0, std::cos(th));
        auto node = chrono_types::make_shared<ChNodeFEAxyzD>(R0 * dir + ChVector3d(0, y, 0), dir);
        mesh->AddNode(node);
        nodes.push_back(node);
    }

    auto mat = chrono_types::make_shared<ChMaterialShellANCF>(1000, 2e9, 0.3);
    auto element = chrono_types::make_shared<ChElementShellANCF_3423>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
    element->SetDimensions(L, L);
    element->AddLayer(t, 0.3, mat);
    element->SetAlphaDamp(alpha_damp);
    mesh->AddElement(element);
    mesh->InitializePhase(ChPhysicsItem::InitPhase::STRUCTURE);

    // Current configuration: finite rotation plus perturbations of positions and slopes; rigid spin about y plus a
    // perturbation of the velocities
    std::mt19937 gen(1);
    std::uniform_real_distribution<double> U(-1, 1);
    auto rnd = [&]() { return ChVector3d(U(gen), U(gen), U(gen)); };
    ChQuaternion<> rot = QuatFromAngleAxis(0.7, ChVector3d(0.3, 1, 0.2).GetNormalized());
    ChVector3d w(0, spin, 0);
    for (auto& node : nodes) {
        ChVector3d p = rot.Rotate(node->GetPos()) + 0.01 * rnd();
        ChVector3d d = rot.Rotate(node->GetSlope1()) + 0.01 * rnd();
        node->SetPos(p);
        node->SetSlope1(d);
        node->SetPosDt(Vcross(w, p) + 0.05 * rnd());
        node->SetSlope1Dt(Vcross(w, d) + 0.05 * rnd());
    }

    auto get = [&](ChVectorDynamic<>& x, ChVectorDynamic<>& v) {
        x.resize(24);
        v.resize(24);
        for (int i = 0; i < 4; i++) {
            x.segment(6 * i, 3) = nodes[i]->GetPos().eigen();
            x.segment(6 * i + 3, 3) = nodes[i]->GetSlope1().eigen();
            v.segment(6 * i, 3) = nodes[i]->GetPosDt().eigen();
            v.segment(6 * i + 3, 3) = nodes[i]->GetSlope1Dt().eigen();
        }
    };
    auto force = [&](const ChVectorDynamic<>& x, const ChVectorDynamic<>& v) {
        for (int i = 0; i < 4; i++) {
            nodes[i]->SetPos(ChVector3d(x.segment(6 * i, 3)));
            nodes[i]->SetSlope1(ChVector3d(x.segment(6 * i + 3, 3)));
            nodes[i]->SetPosDt(ChVector3d(v.segment(6 * i, 3)));
            nodes[i]->SetSlope1Dt(ChVector3d(v.segment(6 * i + 3, 3)));
        }
        ChVectorDynamic<> F(24);
        element->ComputeInternalForces(F);
        return F;
    };

    ChVectorDynamic<> x0, v0;
    get(x0, v0);

    // Finite-difference Jacobians (central differences)
    ChMatrixDynamic<> K_fd(24, 24);
    ChMatrixDynamic<> R_fd(24, 24);
    const double hx = 1e-6;
    const double hv = 1e-4;
    for (int j = 0; j < 24; j++) {
        ChVectorDynamic<> xp = x0, xm = x0, vp = v0, vm = v0;
        xp(j) += hx;
        xm(j) -= hx;
        vp(j) += hv;
        vm(j) -= hv;
        K_fd.col(j) = -(force(xp, v0) - force(xm, v0)) / (2 * hx);
        R_fd.col(j) = -(force(x0, vp) - force(x0, vm)) / (2 * hv);
    }

    // Analytic Jacobians (evaluated after the internal forces at the same state)
    ChMatrixDynamic<> K(24, 24);
    ChMatrixDynamic<> R(24, 24);
    force(x0, v0);
    element->ComputeKRMmatricesGlobal(K, 1, 0, 0);
    force(x0, v0);
    element->ComputeKRMmatricesGlobal(R, 0, 1, 0);

    double errK = (K - K_fd).norm() / K_fd.norm();
    std::cout << "alpha = " << alpha_damp << ", spin = " << spin << ":  |K - K_fd| / |K_fd| = " << errK;
    EXPECT_LT(errK, 1e-6);
    if (alpha_damp > 0) {
        double errR = (R - R_fd).norm() / R_fd.norm();
        std::cout << ",  |R - R_fd| / |R_fd| = " << errR;
        EXPECT_LT(errR, 1e-6);
    }
    std::cout << std::endl;
}

TEST(ANCFshell_3423, jacobian_undamped) {
    CheckJacobians(0.0, 0.0);
}

TEST(ANCFshell_3423, jacobian_damped) {
    CheckJacobians(0.15, 0.0);
}

TEST(ANCFshell_3423, jacobian_damped_spinning) {
    CheckJacobians(0.15, 20.0);
}

// Matrices requested before the first evaluation of the internal forces (e.g., the mass matrix only, as done by
// integrators with Kfactor = Rfactor = 0, or a stiffness matrix at the initial state) must be finite and equal to the
// ones obtained after the internal forces at the same state.
TEST(ANCFshell_3423, matrices_before_internal_forces) {
    const double L = 1.0;
    const double t = 0.1;

    auto make_element = [&](ChSystemNSC& sys) {
        auto mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);
        std::vector<std::shared_ptr<ChNodeFEAxyzD>> nodes;
        const double xy[4][2] = {{0, 0}, {L, 0}, {L, L}, {0, L}};
        for (int i = 0; i < 4; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAxyzD>(ChVector3d(xy[i][0], xy[i][1], 0), ChVector3d(0, 0, 1));
            mesh->AddNode(node);
            nodes.push_back(node);
        }
        auto mat = chrono_types::make_shared<ChMaterialShellANCF>(1000, 2e9, 0.3);
        auto element = chrono_types::make_shared<ChElementShellANCF_3423>();
        element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
        element->SetDimensions(L, L);
        element->AddLayer(t, 0.0, mat);
        element->SetAlphaDamp(0.05);
        mesh->AddElement(element);
        mesh->InitializePhase(ChPhysicsItem::InitPhase::STRUCTURE);
        return element;
    };

    // Mass matrix only, before any internal force evaluation
    {
        ChSystemNSC sys;
        auto element = make_element(sys);
        ChMatrixDynamic<> H(24, 24);
        ChMatrixDynamic<> M(24, 24);
        element->ComputeKRMmatricesGlobal(H, 0, 0, 1);
        element->ComputeMmatrixGlobal(M);
        ASSERT_TRUE(H.allFinite());
        EXPECT_EQ((H - M).norm(), 0.0);
        // Total mass rho * L * L * t, recovered from the position rows of the ANCF mass matrix
        double mass = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                mass += H(6 * i, 6 * j);
        EXPECT_NEAR(mass, 1000 * L * L * t, 1e-9 * 1000 * L * L * t);
    }

    // Stiffness and damping matrices, before and after an internal force evaluation
    {
        ChSystemNSC sys;
        auto element = make_element(sys);
        ChMatrixDynamic<> H0(24, 24);
        element->ComputeKRMmatricesGlobal(H0, 1, 0.1, 0);
        ASSERT_TRUE(H0.allFinite());

        ChVectorDynamic<> F(24);
        element->ComputeInternalForces(F);
        EXPECT_LT(F.norm(), 1e-6);  // reference configuration, no motion
        ChMatrixDynamic<> H1(24, 24);
        element->ComputeKRMmatricesGlobal(H1, 1, 0.1, 0);
        EXPECT_LT((H0 - H1).norm(), 1e-12 * H1.norm());
    }
}
