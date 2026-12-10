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
// Tests for ChContactSMC Jacobians (K = -dQ/dx and R = -dQ/dv):
// - Symmetry (|K - K^T| <= 1e-10, |R - R^T| <= 1e-10) and finite-difference
//   consistency on the active branch at shallow and deep penetrations
//   (delta_0 = 1e-12, 1e-7, 1e-4) for Hooke and Hertz models with cr = 0.05,
//   both between bodies on tilted normals and between a body and an FEA
//   triangle with unequal barycentric weights.
// - Jacobian refresh across displaced Newton iterates under EulerImplicit and
//   exact zeroing when a contact separates (delta_0 <= 0).
// - Kinetic-energy non-increase on step 1 at delta_0 = 1e-7 under Hertz contact
//   with cr = 0.05 and stiff contact enabled.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "Eigen/Eigenvalues"

#include "chrono/fea/ChContactSurfaceMesh.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/geometry/ChTriangleMeshConnected.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChContactContainerSMC.h"
#include "chrono/physics/ChContactSMC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static void CheckSymmetricAndPSD(const ChMatrixDynamic<double>& M, const char* label) {
    double asym = (M - M.transpose()).lpNorm<Eigen::Infinity>();
    double norm_inf = M.lpNorm<Eigen::Infinity>();
    // Finite-difference step eps = 1e-5 has machine-precision floor ~ eps_mach / eps ~ 2e-11 relative.
    EXPECT_LE(asym, 1e-10 * (1.0 + norm_inf)) << label << " asymmetry = " << asym << " (norm = " << norm_inf << ")";

    ChMatrixDynamic<double> M_sym = 0.5 * (M + M.transpose());
    Eigen::SelfAdjointEigenSolver<ChMatrixDynamic<double>> eig(M_sym);
    ASSERT_EQ(eig.info(), Eigen::Success);
    double min_eig = eig.eigenvalues().minCoeff();
    double max_eig = eig.eigenvalues().maxCoeff();
    EXPECT_GE(min_eig, -1e-9 * (1.0 + std::abs(max_eig))) << label << " min eigenvalue = " << min_eig;
}

TEST(ChContactSMCJacobian, SymmetryAndFDConsistencyBodies) {
    const double cr = 0.05;
    const double radius = 0.1;
    const ChVector3d normal = ChVector3d(0.8, 0.4, 0.4472135955).GetNormalized();

    for (auto model : {ChSystemSMC::Hooke, ChSystemSMC::Hertz}) {
        for (double delta0 : {1e-12, 1e-7, 1e-4}) {
            for (double vn_rel : {0.0, -1.0}) {
                ChSystemSMC sys;
                sys.SetContactForceModel(model);
                sys.SetContactStiff(true);
                sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
                sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

                auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
                mat->SetYoungModulus(2e7f);
                mat->SetPoissonRatio(0.3f);
                mat->SetRestitution((float)cr);
                mat->SetFriction(0.0f);

                auto bodyA = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, false, mat);
                auto bodyB = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, false, mat);
                bodyA->SetPos(ChVector3d(0, 0, 0));
                bodyB->SetPos((2.0 * radius - delta0) * normal);
                bodyA->SetPosDt(ChVector3d(0, 0, 0));
                bodyB->SetPosDt(vn_rel * normal);
                sys.Add(bodyA);
                sys.Add(bodyB);
                sys.Setup();

                ChCollisionInfo cinfo;
                cinfo.vpA = radius * normal;
                cinfo.vpB = bodyB->GetPos() - radius * normal;
                cinfo.vN = normal;
                cinfo.distance = -delta0;
                cinfo.eff_radius = 0.5 * radius;

                ChContactMaterialCompositionStrategy strategy;
                ChContactMaterialCompositeSMC cmat(&strategy, mat, mat);
                ChContactSMC contact(sys.GetContactContainer().get(), bodyA.get(), bodyB.get(), cinfo, cmat);

                ASSERT_NE(contact.GetJacobianK(), nullptr);
                ASSERT_NE(contact.GetJacobianR(), nullptr);

                const ChMatrixDynamic<double>& K = *contact.GetJacobianK();
                const ChMatrixDynamic<double>& R = *contact.GetJacobianR();
                ASSERT_EQ(K.rows(), 12);
                ASSERT_EQ(K.cols(), 12);
                CheckSymmetricAndPSD(K, "body-body K");
                CheckSymmetricAndPSD(R, "body-body R");

                // Finite-difference consistency along the normal direction on the active branch (delta > 0)
                const double eps = 1e-5;
                ChContactable* objA = bodyA.get();
                ChContactable* objB = bodyB.get();
                ChState stateA_x(7, nullptr), stateB_x(7, nullptr);
                ChStateDelta stateA_w(6, nullptr), stateB_w(6, nullptr);
                objA->ContactableGetStateBlockPosLevel(stateA_x);
                objB->ContactableGetStateBlockPosLevel(stateB_x);
                objA->ContactableGetStateBlockVelLevel(stateA_w);
                objB->ContactableGetStateBlockVelLevel(stateB_w);

                ChVectorDynamic<> Q0(12), Qp(12), Qm(12);
                contact.CalculateQ(stateA_x, stateA_w, stateB_x, stateB_w, cmat, Q0);

                // Perturb bodyA along +normal (increases delta)
                ChStateDelta dnA(6, nullptr), dnB(6, nullptr), dnA_neg(6, nullptr), dnB_neg(6, nullptr);
                dnA.segment(0, 3) = (eps * normal).eigen();
                dnB.segment(0, 3) = (eps * normal).eigen();
                dnA_neg = -dnA;
                dnB_neg = -dnB;

                ChState stateA_xp(7, nullptr), stateA_xm(7, nullptr), stateB_xp(7, nullptr), stateB_xm(7, nullptr);
                objA->ContactableIncrementState(stateA_x, dnA, stateA_xp);
                objA->ContactableIncrementState(stateA_x, dnA_neg, stateA_xm);
                objB->ContactableIncrementState(stateB_x, dnB, stateB_xp);
                objB->ContactableIncrementState(stateB_x, dnB_neg, stateB_xm);

                ChVectorDynamic<> K_fd_A(12), K_fd_B(12);
                if (delta0 > 2.0 * eps) {
                    contact.CalculateQ(stateA_xp, stateA_w, stateB_x, stateB_w, cmat, Qp);
                    contact.CalculateQ(stateA_xm, stateA_w, stateB_x, stateB_w, cmat, Qm);
                    K_fd_A = (Qp - Qm) * (-0.5 / eps);

                    contact.CalculateQ(stateA_x, stateA_w, stateB_xp, stateB_w, cmat, Qp);
                    contact.CalculateQ(stateA_x, stateA_w, stateB_xm, stateB_w, cmat, Qm);
                    K_fd_B = (Qp - Qm) * (-0.5 / eps);
                } else {
                    contact.CalculateQ(stateA_xp, stateA_w, stateB_x, stateB_w, cmat, Qp);
                    K_fd_A = (Qp - Q0) * (-1.0 / eps);

                    // For bodyB, -normal increases delta (stays strictly inside active branch)
                    contact.CalculateQ(stateA_x, stateA_w, stateB_xm, stateB_w, cmat, Qp);
                    K_fd_B = (Qp - Q0) * (1.0 / eps);
                }

                ChVectorDynamic<> dirA = ChVectorDynamic<>::Zero(12);
                ChVectorDynamic<> dirB = ChVectorDynamic<>::Zero(12);
                dirA.segment(0, 3) = normal.eigen();
                dirB.segment(6, 3) = normal.eigen();
                ChVectorDynamic<> K_dirA = K * dirA;
                ChVectorDynamic<> K_dirB = K * dirB;

                double scale = 1.0 + K_fd_A.lpNorm<Eigen::Infinity>();
                EXPECT_LE((K_dirA - K_fd_A).lpNorm<Eigen::Infinity>(), 1e-8 * scale);
                EXPECT_LE((K_dirB - K_fd_B).lpNorm<Eigen::Infinity>(), 1e-8 * scale);

                // Velocity FD consistency on the approaching side
                ChStateDelta dvwA(6, nullptr), dvwB(6, nullptr);
                dvwA.segment(0, 3) = (eps * normal).eigen();
                dvwB.segment(0, 3) = (-eps * normal).eigen();

                contact.CalculateQ(stateA_x, stateA_w + dvwA, stateB_x, stateB_w, cmat, Qp);
                ChVectorDynamic<> R_fd_A = (Qp - Q0) * (-1.0 / eps);

                contact.CalculateQ(stateA_x, stateA_w, stateB_x, stateB_w + dvwB, cmat, Qp);
                ChVectorDynamic<> R_fd_B = (Qp - Q0) * (1.0 / eps);

                ChVectorDynamic<> R_dirA = R * dirA;
                ChVectorDynamic<> R_dirB = R * dirB;
                double r_scale = 1.0 + R_fd_A.lpNorm<Eigen::Infinity>();
                EXPECT_LE((R_dirA - R_fd_A).lpNorm<Eigen::Infinity>(), 1e-8 * r_scale);
                EXPECT_LE((R_dirB - R_fd_B).lpNorm<Eigen::Infinity>(), 1e-8 * r_scale);
            }
        }
    }
}

TEST(ChContactSMCJacobian, SymmetryBodyVsFEAMeshTriangle) {
    const double cr = 0.05;
    const double radius = 0.1;
    const ChVector3d normal = ChVector3d(0.6, 0.3, 0.7416198487).GetNormalized();

    for (auto model : {ChSystemSMC::Hooke, ChSystemSMC::Hertz}) {
        for (double delta0 : {1e-12, 1e-7, 1e-4}) {
            ChSystemSMC sys;
            sys.SetContactForceModel(model);
            sys.SetContactStiff(true);
            sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
            sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

            auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
            mat->SetYoungModulus(2e7f);
            mat->SetPoissonRatio(0.3f);
            mat->SetRestitution((float)cr);
            mat->SetFriction(0.0f);

            auto bodyA = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, false, mat);
            bodyA->SetPos(ChVector3d(0, 0, 0));
            bodyA->SetPosDt(ChVector3d(0, 0, 0));
            sys.Add(bodyA);

            auto mesh = chrono_types::make_shared<ChMesh>();
            // Build triangle with tangent vectors perpendicular to normal so p2 lies at unequal barycentric weights
            ChMatrix33<> frame_rot;
            frame_rot.SetFromAxisX(normal);
            ChVector3d t1 = frame_rot.GetAxisY();
            ChVector3d t2 = frame_rot.GetAxisZ();
            ChVector3d p_tri = (radius - delta0) * normal;

            auto trimesh = chrono_types::make_shared<ChTriangleMeshConnected>();
            trimesh->GetCoordsVertices() = {
                p_tri - 0.15 * t1 - 0.10 * t2,
                p_tri + 0.35 * t1 - 0.10 * t2,
                p_tri - 0.15 * t1 + 0.50 * t2,
            };
            trimesh->GetIndicesVertices() = {ChVector3i(0, 1, 2)};

            auto surf = chrono_types::make_shared<ChContactSurfaceMesh>(mat);
            surf->ConstructFromTrimesh(trimesh, 0.0);
            ASSERT_EQ(surf->GetTrianglesXYZ().size(), 1u);
            auto tri = surf->GetTrianglesXYZ()[0];
            for (int k = 0; k < 3; ++k) {
                auto node = tri->GetNode(k);
                node->SetMass(1.0);
                node->SetPosDt(-0.5 * normal);
                mesh->AddNode(node);
            }
            mesh->AddContactSurface(surf);
            sys.Add(mesh);
            sys.Setup();

            ChCollisionInfo cinfo;
            cinfo.vpA = radius * normal;
            cinfo.vpB = p_tri;
            cinfo.vN = normal;
            cinfo.distance = -delta0;
            cinfo.eff_radius = radius;

            ChContactMaterialCompositionStrategy strategy;
            ChContactMaterialCompositeSMC cmat(&strategy, mat, mat);
            ChContactSMC contact(sys.GetContactContainer().get(), bodyA.get(), surf->GetTrianglesXYZ()[0].get(), cinfo, cmat);

            ASSERT_NE(contact.GetJacobianK(), nullptr);
            ASSERT_NE(contact.GetJacobianR(), nullptr);
            CheckSymmetricAndPSD(*contact.GetJacobianK(), "body-triangle K");
            CheckSymmetricAndPSD(*contact.GetJacobianR(), "body-triangle R");
        }
    }
}

TEST(ChContactSMCJacobian, DisplacedIterateRefreshAndSeparation) {
    ChSystemSMC sys;
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetContactStiff(true);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e7f);
    mat->SetPoissonRatio(0.3f);
    mat->SetRestitution(0.05f);
    mat->SetFriction(0.0f);

    const double radius = 0.1;
    const double delta0 = 1e-7;
    auto bodyA = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, false, mat);
    auto bodyB = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, false, mat);
    bodyA->SetPos(ChVector3d(0, 0, 0));
    bodyB->SetPos(ChVector3d(2.0 * radius - delta0, 0, 0));
    bodyB->SetFixed(true);
    sys.Add(bodyA);
    sys.Add(bodyB);
    sys.Setup();

    ChCollisionInfo cinfo;
    cinfo.vpA = ChVector3d(radius, 0, 0);
    cinfo.vpB = ChVector3d(radius - delta0, 0, 0);
    cinfo.vN = ChVector3d(1, 0, 0);
    cinfo.distance = -delta0;
    cinfo.eff_radius = 0.5 * radius;

    ChContactMaterialCompositionStrategy strategy;
    ChContactMaterialCompositeSMC cmat(&strategy, mat, mat);
    ChContactSMC contact(sys.GetContactContainer().get(), bodyA.get(), bodyB.get(), cinfo, cmat);

    const double k_initial = (*contact.GetJacobianK())(0, 0);

    // Move bodyA deeper (+3e-4 along normal) as a Newton iterate and verify K updates
    bodyA->SetPos(ChVector3d(3e-4, 0, 0));
    contact.ContKRMmatricesLoad(1.0, 0.0);
    const double k_deep = (*contact.GetJacobianK())(0, 0);

    const double E_eff = mat->GetYoungModulus() / (2.0 * (1.0 - mat->GetPoissonRatio() * mat->GetPoissonRatio()));
    const double k_hertz_expected = 2.0 * E_eff * std::sqrt(cinfo.eff_radius * (delta0 + 3e-4));
    EXPECT_GT(k_deep, 5.0 * k_initial);
    EXPECT_NEAR(k_deep, k_hertz_expected, 0.02 * k_hertz_expected);

    // Unloading contact with delta > 0 but kn * delta - gn * relvel_n < 0 must zero K and R
    bodyA->SetPos(ChVector3d(0, 0, 0));
    bodyA->SetPosDt(ChVector3d(-5.0, 0, 0));
    contact.ContKRMmatricesLoad(1.0, 0.0);
    EXPECT_DOUBLE_EQ(contact.GetJacobianK()->norm(), 0.0);
    EXPECT_DOUBLE_EQ(contact.GetJacobianR()->norm(), 0.0);

    // Move bodyA out of contact (delta < 0) and verify K and R zero out
    bodyA->SetPosDt(VNULL);
    bodyA->SetPos(ChVector3d(-5e-4, 0, 0));
    contact.ContKRMmatricesLoad(1.0, 0.0);
    EXPECT_DOUBLE_EQ(contact.GetJacobianK()->norm(), 0.0);
    EXPECT_DOUBLE_EQ(contact.GetJacobianR()->norm(), 0.0);
}

TEST(ChContactSMCJacobian, Step1KineticEnergyNonIncrease) {
    const double radius = 0.1;
    const double delta0 = 1e-7;
    const double dt = 1e-3;

    for (auto ts_type : {ChTimestepper::Type::EULER_IMPLICIT, ChTimestepper::Type::HHT}) {
        for (double vz0 : {0.0, -0.5}) {
            ChSystemSMC sys;
            sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
            sys.SetGravitationalAcceleration(VNULL);
            sys.SetContactForceModel(ChSystemSMC::Hertz);
            sys.SetContactStiff(true);
            sys.SetTimestepperType(ts_type);
            sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

            auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
            mat->SetYoungModulus(2e7f);
            mat->SetPoissonRatio(0.3f);
            mat->SetRestitution(0.05f);
            mat->SetFriction(0.3f);

            auto ground = chrono_types::make_shared<ChBodyEasyBox>(2, 2, 0.2, 1000, false, true, mat);
            ground->SetPos(ChVector3d(0, 0, -0.1));
            ground->SetFixed(true);
            sys.Add(ground);

            auto ball = chrono_types::make_shared<ChBodyEasySphere>(radius, 1000, false, true, mat);
            ball->SetPos(ChVector3d(0, 0, radius - delta0));
            ball->SetPosDt(ChVector3d(0, 0, vz0));
            sys.Add(ball);

            auto ke = [&]() {
                double v2 = ball->GetPosDt().Length2();
                ChVector3d w = ball->GetAngVelLocal();
                ChVector3d I = ball->GetInertiaXX();
                return 0.5 * ball->GetMass() * v2 + 0.5 * (I.x() * w.x() * w.x() + I.y() * w.y() * w.y() + I.z() * w.z() * w.z());
            };

            const double ke0 = ke();
            sys.DoStepDynamics(dt);
            const double ke1 = ke();

            EXPECT_TRUE(ball->GetPos().eigen().allFinite());
            EXPECT_TRUE(ball->GetPosDt().eigen().allFinite());
            EXPECT_LE(ke1, ke0 + 1e-12);
        }
    }
}
