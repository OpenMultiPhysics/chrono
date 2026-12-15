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
// Unit tests for step-committed plasticity state in ChElementHexaANCF_3813_9:
//  1) Repeated ComputeInternalForces() evaluations at trial deformations (both
//     J2 and Drucker-Prager) do not ratchet committed internal variables or
//     alter forces until ElementUpdateEndStep() is called.
//  2) Overshooting into plastic yield and reverting to the elastic regime leaves
//     the committed plastic state unchanged.
//  3) Analytic J2 uniaxial Hencky return-mapping check after ElementUpdateEndStep.
//  4) Standalone ComputeKRMmatricesGlobal() before ComputeInternalForces()
//     evaluates current nodal coordinates rather than stale zeros.
//  5) Load-unload static sequence via DoStaticNonlinear() commits plastic state
//     at step end without Newton-iteration ratcheting.
//
// =============================================================================

#include <cmath>
#include <memory>

#include "gtest/gtest.h"

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaANCF_3813_9.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAcurv.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

struct Brick9PlasticFixture {
    ChSystemNSC sys;
    std::shared_ptr<ChMesh> mesh;
    std::shared_ptr<ChNodeFEAxyz> nodes[8];
    std::shared_ptr<ChNodeFEAcurv> nodeC;
    std::shared_ptr<ChElementHexaANCF_3813_9> element;

    Brick9PlasticFixture(double E, double nu, double rho = 1000.0) {
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

        mesh = chrono_types::make_shared<ChMesh>();
        mesh->SetAutomaticGravity(false);
        sys.Add(mesh);

        const double sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1};
        const double sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
        const double sz[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
        for (int i = 0; i < 8; i++) {
            nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0.5 * sx[i], 0.5 * sy[i], 0.5 * sz[i]));
            mesh->AddNode(nodes[i]);
        }
        nodeC = chrono_types::make_shared<ChNodeFEAcurv>(VNULL, VNULL, VNULL);
        mesh->AddNode(nodeC);

        element = chrono_types::make_shared<ChElementHexaANCF_3813_9>();
        element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7], nodeC);
        element->SetDimensions(ChVector3d(1.0, 1.0, 1.0));
        element->SetMaterial(chrono_types::make_shared<ChContinuumElastic>(E, nu, rho));
        element->SetStrainFormulation(ChElementHexaANCF_3813_9::StrainFormulation::Hencky);
        mesh->AddElement(element);
    }

    void ApplyUniaxialStretch(double lambda_x) {
        for (int i = 0; i < 8; i++) {
            const ChVector3d X0 = nodes[i]->GetX0();
            nodes[i]->SetPos(ChVector3d(lambda_x * X0.x(), X0.y(), X0.z()));
        }
    }

    ChVectorDynamic<> EvalForces() {
        ChVectorDynamic<> Fi(33);
        static_cast<ChElementBase&>(*element).ComputeInternalForces(Fi);
        return Fi;
    }

    void CommitStep(double time) { static_cast<ChElementBase&>(*element).ElementUpdateEndStep(time); }
};

}  // namespace

TEST(ChElementHexaANCF_3813_9, trial_evaluations_do_not_ratchet_j2) {
    const double E = 1.0e7;
    const double nu = 0.3;
    const double sigma_y = 1.0e4;
    const double H = 5.0e5;

    Brick9PlasticFixture fx(E, nu);
    fx.element->SetPlasticity(true);
    fx.element->SetPlasticityFormulation(ChElementHexaANCF_3813_9::PlasticityFormulation::J2);
    fx.element->SetYieldStress(sigma_y);
    fx.element->SetHardeningSlope(H);

    fx.sys.Setup();
    fx.sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    const double stretch = 1.02;
    fx.ApplyUniaxialStretch(stretch);

    // Analytic J2 uniaxial Hencky return mapping for F = diag(lambda, 1, 1):
    // log_strain = (ln(lambda), 0, 0), q_trial = 2 * G * ln(lambda), delta_gamma = (q_trial - sigma_y) / (3G + H)
    const double G = E / (2.0 * (1.0 + nu));
    const double eps_x = std::log(stretch);
    const double q_trial = 2.0 * G * eps_x;
    const double alpha_exact = (q_trial - sigma_y) / (3.0 * G + H);
    ASSERT_GT(alpha_exact, 0.0);

    // Repeated trial evaluations must return identical forces and preserve committed alpha == 0
    ChVectorDynamic<> F1 = fx.EvalForces();
    ChVectorDynamic<> F2 = fx.EvalForces();
    ChVectorDynamic<> F3 = fx.EvalForces();

    const double f_scale = F1.norm();
    EXPECT_GT(f_scale, 0.0);
    EXPECT_LT((F2 - F1).norm(), 1e-12 * f_scale);
    EXPECT_LT((F3 - F1).norm(), 1e-12 * f_scale);

    for (int ip = 0; ip < 8; ip++) {
        EXPECT_NEAR(fx.element->GetAlphaPlast()(ip), alpha_exact, 1e-12);
        EXPECT_DOUBLE_EQ(fx.element->GetAlphaPlastCommitted()(ip), 0.0);
    }

    // Overshoot to larger plastic trial strain, then revert to elastic regime: trial & committed return to zero
    fx.ApplyUniaxialStretch(1.06);
    fx.EvalForces();
    for (int ip = 0; ip < 8; ip++) {
        EXPECT_GT(fx.element->GetAlphaPlast()(ip), alpha_exact);
        EXPECT_DOUBLE_EQ(fx.element->GetAlphaPlastCommitted()(ip), 0.0);
    }

    fx.ApplyUniaxialStretch(1.0001);  // elastic (q_trial ~ 7.7e2 < sigma_y = 1e4)
    fx.EvalForces();
    for (int ip = 0; ip < 8; ip++) {
        EXPECT_DOUBLE_EQ(fx.element->GetAlphaPlast()(ip), 0.0);
        EXPECT_DOUBLE_EQ(fx.element->GetAlphaPlastCommitted()(ip), 0.0);
    }

    // Move back to stretch = 1.02 and commit end of step
    fx.ApplyUniaxialStretch(stretch);
    ChVectorDynamic<> F_before_commit = fx.EvalForces();
    fx.CommitStep(0.01);

    for (int ip = 0; ip < 8; ip++) {
        EXPECT_NEAR(fx.element->GetAlphaPlast()(ip), alpha_exact, 1e-12);
        EXPECT_NEAR(fx.element->GetAlphaPlastCommitted()(ip), alpha_exact, 1e-12);
    }

    // Evaluating again at the same deformation after commit yields no further flow and matches force
    ChVectorDynamic<> F_after_commit = fx.EvalForces();
    EXPECT_LT((F_after_commit - F_before_commit).norm(), 1e-10 * F_before_commit.norm());
    for (int ip = 0; ip < 8; ip++) {
        EXPECT_NEAR(fx.element->GetAlphaPlast()(ip), alpha_exact, 1e-12);
        EXPECT_NEAR(fx.element->GetAlphaPlastCommitted()(ip), alpha_exact, 1e-12);
    }
}

TEST(ChElementHexaANCF_3813_9, trial_evaluations_do_not_ratchet_drucker_prager) {
    Brick9PlasticFixture fx(2.6e4, 0.3);
    fx.element->SetPlasticity(true);
    fx.element->SetPlasticityFormulation(ChElementHexaANCF_3813_9::PlasticityFormulation::DruckerPrager);
    fx.element->SetYieldStress(100.0);
    fx.element->SetHardeningSlope(5e3);
    fx.element->SetFriction(20.0);
    fx.element->SetDilatancy(20.0);
    fx.element->SetDPType(3);

    fx.sys.Setup();
    fx.sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    fx.ApplyUniaxialStretch(1.03);

    ChVectorDynamic<> F1 = fx.EvalForces();
    ChVectorDynamic<> F2 = fx.EvalForces();
    ChVectorDynamic<> F3 = fx.EvalForces();

    const double f_scale = F1.norm();
    EXPECT_GT(f_scale, 0.0);
    EXPECT_LT((F2 - F1).norm(), 1e-12 * f_scale);
    EXPECT_LT((F3 - F1).norm(), 1e-12 * f_scale);
    for (int ip = 0; ip < 8; ip++) {
        EXPECT_GT(fx.element->GetAlphaPlast()(ip), 0.0);
        EXPECT_DOUBLE_EQ(fx.element->GetAlphaPlastCommitted()(ip), 0.0);
    }

    fx.CommitStep(0.01);
    for (int ip = 0; ip < 8; ip++) {
        EXPECT_GT(fx.element->GetAlphaPlastCommitted()(ip), 0.0);
        EXPECT_NEAR(fx.element->GetAlphaPlast()(ip), fx.element->GetAlphaPlastCommitted()(ip), 1e-14);
    }
}

TEST(ChElementHexaANCF_3813_9, standalone_jacobian_uses_current_coords_and_static_commit) {
    const double E = 1.0e7;
    const double nu = 0.3;
    Brick9PlasticFixture fx(E, nu);
    fx.element->SetPlasticity(true);
    fx.element->SetPlasticityFormulation(ChElementHexaANCF_3813_9::PlasticityFormulation::J2);
    fx.element->SetYieldStress(1.0e4);
    fx.element->SetHardeningSlope(3.0e6);

    fx.sys.Setup();
    fx.sys.Update(UpdateFlags::UPDATE_ALL_NO_VISUAL);

    // Rotate element rigidly before any ComputeInternalForces call to verify
    // standalone ComputeKRMmatricesGlobal uses current nodal coordinates m_d.
    ChQuaternion<> q_rot = QuatFromAngleAxis(0.7, ChVector3d(1.0, 1.0, 1.0).GetNormalized());
    for (int i = 0; i < 8; i++)
        fx.nodes[i]->SetPos(q_rot.Rotate(fx.nodes[i]->GetX0()));

    ChMatrixDynamic<> K(33, 33);
    K.setZero();
    static_cast<ChElementBase&>(*fx.element).ComputeKRMmatricesGlobal(K, 1.0, 0.0, 0.0);
    EXPECT_GT(K.norm(), 0.0);

    // Verify standalone Jacobian against central FD of internal forces at zero-strain rotated state
    const double h = 1e-7;
    ChMatrixDynamic<> K_fd(33, 33);
    for (int i = 0; i < 8; i++) {
        ChVector3d p0 = fx.nodes[i]->GetPos();
        for (int comp = 0; comp < 3; comp++) {
            ChVector3d inc(0, 0, 0);
            inc[comp] = h;
            fx.nodes[i]->SetPos(p0 + inc);
            ChVectorDynamic<> Fp = fx.EvalForces();
            fx.nodes[i]->SetPos(p0 - inc);
            ChVectorDynamic<> Fm = fx.EvalForces();
            fx.nodes[i]->SetPos(p0);
            K_fd.col(3 * i + comp) = -(Fp - Fm) / (2.0 * h);
        }
    }
    EXPECT_LT((K.block(0, 0, 24, 24) - K_fd.block(0, 0, 24, 24)).cwiseAbs().maxCoeff(), 1e-6 * K_fd.block(0, 0, 24, 24).cwiseAbs().maxCoeff());

    // Restore undeformed state before static load/unload cycle
    fx.ApplyUniaxialStretch(1.0);

    // Fix -x face and apply axial tensile load on +x face through DoStaticNonlinear load/unload cycle
    for (int i : {0, 3, 4, 7})
        fx.nodes[i]->SetFixed(true);

    const double F_load = 2.5e4;  // stress = 2.5e4 Pa > yield 1e4 Pa
    for (int i : {1, 2, 5, 6})
        fx.nodes[i]->SetForce(ChVector3d(0.25 * F_load, 0.0, 0.0));

    fx.sys.DoStaticNonlinear(100);

    ChVectorN<double, 8> alpha_loaded = fx.element->GetAlphaPlastCommitted();
    for (int ip = 0; ip < 8; ip++)
        EXPECT_GT(alpha_loaded(ip), 0.0);
    const double x_loaded = fx.nodes[1]->GetPos().x();
    EXPECT_GT(x_loaded, 0.5);

    // Unload elastically back to zero force: each integration point's committed alpha
    // must remain unchanged without reversing or ratcheting, and permanent elongation remains.
    for (int i : {1, 2, 5, 6})
        fx.nodes[i]->SetForce(VNULL);

    fx.sys.DoStaticNonlinear(100);

    for (int ip = 0; ip < 8; ip++) {
        EXPECT_NEAR(fx.element->GetAlphaPlastCommitted()(ip), alpha_loaded(ip), 1e-12);
    }
    EXPECT_GT(fx.nodes[1]->GetPos().x(), 0.5 + 1e-4);
}
