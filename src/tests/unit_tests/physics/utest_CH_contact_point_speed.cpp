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
// Contact point position and speed of contactables evaluated from given states, as used for the finite-difference
// Jacobians of stiff SMC contacts:
// - ChBody and ChParticle: speed of a point given in the local frame, for a rotated and rotating object;
// - ChContactSegmentXYZRot: point, speed and generalized force of a segment between two nodes with rotations;
// - a sphere rolling on a plate with stiff SMC contact: the contact normal force stays equal to the weight.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChParticleCloud.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/ChContactSurfaceSegmentSet.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static const ChQuaterniond rot = QuatFromAngleAxis(0.7, ChVector3d(1, 2, 3).GetNormalized());
static const ChVector3d pos(0.3, -0.2, 0.5);
static const ChVector3d vel(1.0, -0.5, 0.25);
static const ChVector3d omg(2.0, -1.0, 3.0);  // angular velocity, expressed in the absolute frame
static const ChVector3d loc_point(0.1, 0.2, -0.3);

// Speed of the point fixed to a frame with the above motion
static ChVector3d ExpectedSpeed() {
    return vel + Vcross(omg, rot.Rotate(loc_point));
}

TEST(ContactPointSpeed, body) {
    auto body = chrono_types::make_shared<ChBody>();
    body->SetPos(pos);
    body->SetRot(rot);
    body->SetPosDt(vel);
    body->SetAngVelParent(omg);

    ChContactable* contactable = body.get();
    ChState state_x(7, nullptr);
    ChStateDelta state_w(6, nullptr);
    contactable->ContactableGetStateBlockPosLevel(state_x);
    contactable->ContactableGetStateBlockVelLevel(state_w);

    ChVector3d expected = ExpectedSpeed();
    ChVector3d speed = contactable->GetContactPointSpeed(loc_point, state_x, state_w);
    ASSERT_LT((body->PointSpeedLocalToParent(loc_point) - expected).Length(), 1e-12);
    ASSERT_LT((speed - expected).Length(), 1e-12);
    ASSERT_LT((contactable->GetContactPointSpeed(body->TransformPointLocalToParent(loc_point)) - expected).Length(), 1e-12);
}

TEST(ContactPointSpeed, particle) {
    ChParticleCloud cloud;
    cloud.SetMass(1);
    cloud.AddParticle(ChCoordsys<>(pos, rot));
    auto particle = cloud.GetParticles()[0];
    particle->SetPosDt(vel);
    particle->SetAngVelParent(omg);

    ChContactable* contactable = particle;
    ChState state_x(7, nullptr);
    ChStateDelta state_w(6, nullptr);
    contactable->ContactableGetStateBlockPosLevel(state_x);
    contactable->ContactableGetStateBlockVelLevel(state_w);

    ChVector3d expected = ExpectedSpeed();
    ChVector3d speed = contactable->GetContactPointSpeed(loc_point, state_x, state_w);
    ASSERT_LT((speed - expected).Length(), 1e-12);
}

TEST(ContactPointSpeed, segment_xyzrot) {
    // Segment between two rotated nodes, contact point at 1/4 of the length from node 1
    auto node1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(0, 0, 0), rot));
    auto node2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(ChVector3d(1, 0.5, 0), QUNIT));
    node1->SetPosDt(ChVector3d(1, 0, 0));
    node2->SetPosDt(ChVector3d(0, 2, 0));
    node1->SetAngVelParent(ChVector3d(0, 0, 5));
    node2->SetAngVelParent(ChVector3d(3, 0, 0));
    ChContactSegmentXYZRot segment(node1, node2);
    ChContactable* contactable = &segment;

    ChState state_x(14, nullptr);
    ChStateDelta state_w(12, nullptr);
    contactable->ContactableGetStateBlockPosLevel(state_x);
    contactable->ContactableGetStateBlockVelLevel(state_w);

    ChVector3d point = 0.75 * node1->GetPos() + 0.25 * node2->GetPos();
    ASSERT_LT((contactable->GetContactPoint(point, state_x) - point).Length(), 1e-12);
    ChVector3d speed = contactable->GetContactPointSpeed(point, state_x, state_w);
    ASSERT_LT((speed - (0.75 * node1->GetPosDt() + 0.25 * node2->GetPosDt())).Length(), 1e-12);

    // A force at the point is shared by the two nodes; there is no torque
    ChVector3d F(0, 0, 4);
    ChVectorDynamic<> Q(12);
    Q.setZero();
    contactable->ContactComputeQ(F, VNULL, point, state_x, Q, 0);
    ChVectorDynamic<> Q_expected(12);
    Q_expected.setZero();
    Q_expected.segment(0, 3) = (0.75 * F).eigen();
    Q_expected.segment(6, 3) = (0.25 * F).eigen();
    ASSERT_LT((Q - Q_expected).norm(), 1e-12);
}

// A sphere rolling freely on a plate with stiff SMC contact (contact Jacobians from finite differences of the contact
// forces): no force does work, so the speed must stay constant and the normal force equal to the weight. An erroneous
// point speed of the rotated sphere enters the damping Jacobian of the contact and slows the sphere down.
TEST(ContactPointSpeed, stiff_rolling_sphere) {
    double g = 9.81;
    double R = 0.5;
    double h = 1e-3;

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, -g, 0));
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetContactStiff(true);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);

    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    mat->SetYoungModulus(2e5f);
    mat->SetPoissonRatio(0.3f);
    mat->SetFriction(0.3f);
    mat->SetRestitution(0.0f);

    auto plate = chrono_types::make_shared<ChBodyEasyBox>(8, 1, 8, 1000, false, true, mat);
    plate->SetPos(ChVector3d(0, -0.5, 0));
    plate->SetFixed(true);
    sys.Add(plate);

    auto ball = chrono_types::make_shared<ChBodyEasySphere>(R, 1 / (CH_4_3 * CH_PI * R * R * R), false, true, mat);
    ball->SetPos(ChVector3d(0, R, 0));
    sys.Add(ball);
    while (sys.GetChTime() < 0.5)
        sys.DoStepDynamics(h);

    // Roll along +X at 1 m/s (the sphere turns by up to 2 rad in 1 s)
    ball->SetPosDt(ChVector3d(1, 0, 0));
    ball->SetAngVelParent(ChVector3d(0, 0, -1 / R));

    class NormalForce : public ChContactContainer::ReportContactCallback {
      public:
        virtual bool OnReportContact(const ChVector3d&,
                                     const ChVector3d&,
                                     const ChMatrix33<>&,
                                     double,
                                     double,
                                     const ChVector3d& force,
                                     const ChVector3d&,
                                     ChContactable*,
                                     ChContactable*,
                                     int) override {
            value += force.x();
            return true;
        }
        double value = 0;
    };

    // Normal force after the transient of the first 0.1 s
    double weight = ball->GetMass() * g;
    double max_error = 0;
    double t_end = sys.GetChTime() + 1;
    while (sys.GetChTime() < t_end) {
        sys.DoStepDynamics(h);
        if (sys.GetChTime() < t_end - 0.9)
            continue;
        auto reporter = chrono_types::make_shared<NormalForce>();
        sys.GetContactContainer()->ReportAllContacts(reporter);
        max_error = std::max(max_error, std::abs(reporter->value - weight));
    }

    double v = ball->GetPosDt().x();
    double wR = -ball->GetAngVelParent().z() * R;
    std::cout << "rolling sphere, stiff contact: speed " << v << "  w R " << wR << "  max |Fn - m g| = " << max_error << " N" << std::endl;
    ASSERT_NEAR(v, 1.0, 1e-8);
    ASSERT_NEAR(wR, 1.0, 1e-8);
    ASSERT_LT(max_error, 2e-4 * weight);
}
