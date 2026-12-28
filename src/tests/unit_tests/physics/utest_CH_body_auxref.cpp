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
// Author: Radu Serban
// =============================================================================
//
// Unit test for consistency of the REF and COM frames of a ChBodyAuxRef when
// setting body position, velocity, and acceleration, and after implicit steps.
//
// =============================================================================

#include "gtest/gtest.h"

#include "chrono/physics/ChBodyAuxRef.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

using namespace chrono;

static const double tol = 1e-10;

static void TestVector(const ChVector3d& v1, const ChVector3d& v2) {
    ASSERT_NEAR(v1.x(), v2.x(), tol);
    ASSERT_NEAR(v1.y(), v2.y(), tol);
    ASSERT_NEAR(v1.z(), v2.z(), tol);
}

// Check that the stored REF frame is consistent with the COM frame (i.e., what ChBodyAuxRef::Update would compute).
static void CheckRefFrame(const ChBodyAuxRef& body) {
    ChFrameMoving<> expected = body.TransformLocalToParent(ChFrameMoving<>(body.GetFrameRefToCOM()));
    const auto& ref = body.GetFrameRefToAbs();
    TestVector(ref.GetPos(), expected.GetPos());
    TestVector(ref.GetPosDt(), expected.GetPosDt());
    TestVector(ref.GetAngVelParent(), expected.GetAngVelParent());
    TestVector(ref.GetAngVelParent(), body.GetAngVelParent());
    TestVector(ref.GetPosDt2(), expected.GetPosDt2());
    TestVector(ref.GetAngAccParent(), expected.GetAngAccParent());
    TestVector(ref.GetAngAccParent(), body.GetAngAccParent());
    TestVector(ref.GetAngAccLocal(), expected.GetAngAccLocal());
}

// Check rigid-body acceleration kinematics for states whose quaternion second derivative satisfies
// dot(q, q_dtdt) + dot(q_dt, q_dt) = 0.
static void CheckRefAccelerationKinematics(const ChBodyAuxRef& body) {
    const auto& ref = body.GetFrameRefToAbs();
    const ChVector3d r = ref.GetPos() - body.GetPos();
    const ChVector3d w = body.GetAngVelParent();
    const ChVector3d alpha = body.GetAngAccParent();
    const ChVector3d a_ref_expected = body.GetPosDt2() + Vcross(alpha, r) + Vcross(w, Vcross(w, r));
    TestVector(ref.GetPosDt2(), a_ref_expected);
    TestVector(ref.GetAngAccLocal(), body.GetFrameRefToCOM().GetRotMat().transpose() * body.GetAngAccLocal());
}

// Test a case with REF at origin, COM offset along x, body spinning about z so that the REF point is at rest.
TEST(ChBodyAuxRef, velocity_setters) {
    ChSystemNSC sys;
    auto body = chrono_types::make_shared<ChBodyAuxRef>();
    sys.AddBody(body);

    body->SetFrameCOMToRef(ChFramed(ChVector3d(27.3, 0, 0)));
    body->SetFrameRefToAbs(ChFramed());
    body->SetLinVel(ChVector3d(0, 28.665, 0));
    body->SetAngVelParent(ChVector3d(0, 0, 1.05));

    CheckRefFrame(*body);
    TestVector(body->GetFrameRefToAbs().GetPosDt(), VNULL);

    sys.Setup();
    sys.Update(sys.GetChTime());
    CheckRefFrame(*body);
    TestVector(body->GetFrameRefToAbs().GetPosDt(), VNULL);
}

// Check that setting the body position after its velocity does not discard the REF frame velocity.
TEST(ChBodyAuxRef, position_after_velocity) {
    auto body = chrono_types::make_shared<ChBodyAuxRef>();
    body->SetFrameCOMToRef(ChFramed(ChVector3d(1, 2, 3), QuatFromAngleZ(0.3)));
    body->SetLinVel(ChVector3d(1, -2, 0.5));
    body->SetAngVelLocal(ChVector3d(0.2, -0.4, 1.1));
    CheckRefFrame(*body);

    body->SetFrameRefToAbs(ChFramed(ChVector3d(-1, 0, 4), QuatFromAngleX(0.7)));
    CheckRefFrame(*body);

    body->SetFrameCOMToAbs(ChFramed(ChVector3d(2, 1, 0), QuatFromAngleY(-0.2)));
    CheckRefFrame(*body);

    body->SetPos(ChVector3d(5, 5, 5));
    CheckRefFrame(*body);

    body->SetRot(QuatFromAngleZ(1.2));
    CheckRefFrame(*body);
}

// Check that acceleration setters immediately refresh ref_to_abs to match rigid-body kinematics.
TEST(ChBodyAuxRef, acceleration_setters) {
    auto body = chrono_types::make_shared<ChBodyAuxRef>();
    body->SetFrameCOMToRef(ChFramed(ChVector3d(1.5, -0.7, 0.4), QuatFromAngleZ(0.3)));
    body->SetFrameRefToAbs(ChFramed(ChVector3d(0.2, 0.3, -0.1), QuatFromAngleX(0.4)));
    body->SetLinVel(ChVector3d(0.5, -0.3, 0.2));
    body->SetAngVelParent(ChVector3d(1.5, -2.0, 0.8));

    // Initialize q_dtdt for zero angular acceleration so the centripetal term is active.
    body->SetAngAccLocal(VNULL);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);

    const ChVector3d a_com(1.2, -3.4, 2.1);
    body->SetPosDt2(a_com);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccLocal(), VNULL);

    const ChVector3d alpha_local(0.6, -1.1, 2.3);
    body->SetAngAccLocal(alpha_local);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccLocal(), body->GetFrameRefToCOM().GetRotMat().transpose() * alpha_local);

    const ChVector3d alpha_parent(-0.8, 1.4, -0.5);
    body->SetAngAccParent(alpha_parent);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccParent(), alpha_parent);
    TestVector(body->GetFrameRefToAbs().GetAngAccLocal(), body->GetFrameRefToAbs().GetRotMat().transpose() * alpha_parent);

    // Updating linear acceleration afterwards preserves angular acceleration in ref_to_abs.
    const ChVector3d a_com_next(-2.5, 0.7, 4.2);
    body->SetPosDt2(a_com_next);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccParent(), alpha_parent);

    // Consistent quaternion second derivative: q_dtdt = q_dt * q* * q_dt + 0.5 * (0, alpha_p) * q.
    const ChQuaterniond q = body->GetRot();
    const ChQuaterniond q_dt = body->GetRotDt();
    const ChQuaterniond q_centripetal = q_dt * q.GetConjugate() * q_dt;

    const ChVector3d alpha_parent2(2.0, -0.3, 1.7);
    const ChQuaterniond q_dtdt = q_centripetal + ChQuaterniond(0.0, alpha_parent2) * q * 0.5;
    body->SetRotDt2(q_dtdt);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccParent(), alpha_parent2);

    const ChVector3d a_com3(0.4, 2.8, -1.9);
    const ChVector3d alpha_parent3(-1.3, 0.9, 2.6);
    const ChQuaterniond q_dtdt2 = q_centripetal + ChQuaterniond(0.0, alpha_parent3) * q * 0.5;
    body->SetCoordsysDt2(ChCoordsysd(a_com3, q_dtdt2));
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
    TestVector(body->GetFrameRefToAbs().GetAngAccParent(), alpha_parent3);
    TestVector(body->GetFrameRefToAbs().GetAngAccLocal(), body->GetFrameRefToAbs().GetRotMat().transpose() * alpha_parent3);
}

static std::shared_ptr<ChBodyAuxRef> AddSpinningAuxRefBody(ChSystem& sys) {
    auto body = chrono_types::make_shared<ChBodyAuxRef>();
    body->SetMass(2.0);
    body->SetInertiaXX(ChVector3d(1.0, 2.0, 3.0));
    body->SetFrameCOMToRef(ChFramed(ChVector3d(1.5, -0.7, 0.4), QuatFromAngleZ(0.3)));
    body->SetFrameRefToAbs(ChFramed(ChVector3d(0.2, 0.3, -0.1), QuatFromAngleX(0.4)));
    body->SetLinVel(ChVector3d(0.5, -0.3, 0.2));
    body->SetAngVelLocal(ChVector3d(1.5, -2.0, 0.8));
    sys.AddBody(body);
    return body;
}

// Check that EulerImplicitLinearized produces current-step ref_to_abs acceleration with zero lag on step 1.
TEST(ChBodyAuxRef, acceleration_after_step_euler_implicit_linearized) {
    ChSystemNSC sys;
    const ChVector3d g(0.0, 0.0, -9.81);
    sys.SetGravitationalAcceleration(g);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);

    auto body = AddSpinningAuxRefBody(sys);

    const double dt = 1e-3;
    sys.DoStepDynamics(dt);
    ASSERT_GT(body->GetAngAccLocal().Length(), 0.5);
    TestVector(body->GetPosDt2(), g);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);

    sys.DoStepDynamics(dt);
    TestVector(body->GetPosDt2(), g);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
}

// Check that HHT produces current-step ref_to_abs acceleration with zero lag on step 1.
TEST(ChBodyAuxRef, acceleration_after_step_hht) {
    ChSystemSMC sys;
    const ChVector3d g(0.0, 0.0, -9.81);
    sys.SetGravitationalAcceleration(g);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetStepControl(false);
    hht->SetRelTolerance(1e-10);
    hht->SetAbsTolerances(1e-12);
    hht->SetMaxIters(20);
    sys.SetTimestepper(hht);

    auto body = AddSpinningAuxRefBody(sys);

    const double dt = 1e-3;
    sys.DoStepDynamics(dt);
    ASSERT_GT(body->GetAngAccLocal().Length(), 0.5);
    TestVector(body->GetPosDt2(), g);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);

    sys.DoStepDynamics(dt);
    TestVector(body->GetPosDt2(), g);
    CheckRefFrame(*body);
    CheckRefAccelerationKinematics(*body);
}
