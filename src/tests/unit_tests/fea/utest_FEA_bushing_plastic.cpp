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
// Tests for the elastic-perfectly-plastic bushings acting on FEA nodes with rotations,
// ChLoadNodeXYZRotNodeXYZRotBushingPlastic (node - node held by a joint) and ChLoadNodeXYZRotBodyBushingPlastic (node - fixed
// body). The plastic deformation must be committed only once per step (or static load step), so that the result
// does not depend on how many times the force is evaluated within a step (Newton iterations, finite-difference
// Jacobian). Bushing of stiffness k and yield force Y, u_y = Y/k.
//
// 1. Cyclic motion u(t) = a*sin(2*pi*t) of the node imposed by a linear motor, a = 3*u_y: the force follows the play
//    operator F = k*(u - p), p updated only where |k*(u - p_old)| > Y; at the peaks p = +/-(a - u_y).
// 2. Free node of mass m starting with speed v0 > w*u_y (w = sqrt(k/m)): residual offset
//    p = m*(v0^2 - w^2*u_y^2)/(2*Y), largest displacement p + u_y (energy balance).
// 3. Nonlinear static analyses, the node connected also through an elastic bushing of stiffness k2 = k to a driver
//    at u_d: u_d = 3.5*u_y gives p = 1.5*u_y, u = 2.5*u_y; back to u_d = 0: u = 0.75*u_y (elastic unloading);
//    u_d = -3.5*u_y: p = -1.5*u_y, u = -2.5*u_y; back to u_d = 0: u = -0.75*u_y.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>

#include "chrono/fea/ChLoadsNodeXYZRot.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/functions/ChFunctionSine.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChLinkMotorLinearPosition.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChStaticAnalysis.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

enum class BushingType { NODE_NODE, NODE_BODY };

// Model with a node connected by a plastic bushing to a node held by a joint or to a fixed body
struct NodeBushingModel {
    ChSystemNSC sys;
    std::shared_ptr<ChBody> ground;
    std::shared_ptr<ChNodeFEAxyzrot> node;
    std::shared_ptr<ChLoadContainer> loads;
    std::function<ChVector3d()> force;
    std::function<ChVector3d()> plastic_deformation;

    NodeBushingModel(BushingType type, ChTimestepper::Type integrator, double k, double Y) {
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
        switch (integrator) {
            case ChTimestepper::Type::EULER_IMPLICIT:
                sys.SetTimestepper(chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys));
                break;
            case ChTimestepper::Type::HHT: {
                auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
                hht->SetStepControl(false);
                sys.SetTimestepper(hht);
                break;
            }
            default:
                sys.SetTimestepper(chrono_types::make_shared<ChTimestepperEulerImplicitLinearized>(&sys));
                break;
        }
        if (auto implicit = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
            implicit->SetMaxIters(20);
            implicit->SetAbsTolerances(1e-10);
        }

        ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);
        node = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
        node->SetMass(1);
        mesh->AddNode(node);

        loads = chrono_types::make_shared<ChLoadContainer>();
        sys.Add(loads);
        if (type == BushingType::NODE_NODE) {
            // second node held in place by a joint to the ground
            auto fixed_node = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
            fixed_node->SetMass(1);
            mesh->AddNode(fixed_node);
            auto anchor = chrono_types::make_shared<ChLinkMateFix>();
            anchor->Initialize(fixed_node, ground, ChFrame<>());
            sys.AddLink(anchor);
            auto bushing = chrono_types::make_shared<ChLoadNodeXYZRotNodeXYZRotBushingPlastic>(node, fixed_node, ChFrame<>(), ChVector3d(k), ChVector3d(0), ChVector3d(Y));
            loads->Add(bushing);
            force = [bushing]() { return bushing->GetForce(); };
            plastic_deformation = [bushing]() { return bushing->GetPlasticDeformation(); };
        } else {
            auto bushing = chrono_types::make_shared<ChLoadNodeXYZRotBodyBushingPlastic>(node, ground, ChFrame<>(), ChVector3d(k), ChVector3d(0), ChVector3d(Y));
            loads->Add(bushing);
            force = [bushing]() { return bushing->GetForce(); };
            plastic_deformation = [bushing]() { return bushing->GetPlasticDeformation(); };
        }
    }
};

class NodeBushingPlasticTest : public ::testing::TestWithParam<std::tuple<BushingType, ChTimestepper::Type>> {};

// Cyclic imposed motion: hysteresis loop
TEST_P(NodeBushingPlasticTest, hysteresis_loop) {
    double k = 1e5;
    double Y = 100;
    double uy = Y / k;
    double a = 3 * uy;
    double h = 1e-3;  // the peaks of u(t) at t = 0.25 + 0.5*n are reached exactly

    NodeBushingModel model(std::get<0>(GetParam()), std::get<1>(GetParam()), k, Y);

    // motion along the z axis
    auto motor = chrono_types::make_shared<ChLinkMotorLinearPosition>();
    motor->Initialize(model.node, model.ground, ChFrame<>());
    motor->SetMotionFunction(chrono_types::make_shared<ChFunctionSine>(a, 1.0));
    model.sys.AddLink(motor);

    double p = 0;  // plastic deformation of the play operator
    double max_err = 0;
    double max_force = 0;
    double min_force = 0;
    while (model.sys.GetChTime() < 2 - h / 2) {
        model.sys.DoStepDynamics(h);

        // play operator on the displacement of the node (as reached by the integrator)
        double u = model.node->GetPos().z();
        double F = k * (u - p);
        if (F > Y) {
            F = Y;
            p = u - uy;
        } else if (F < -Y) {
            F = -Y;
            p = u + uy;
        }

        double F_bushing = model.force().z();
        max_err = std::max(max_err, std::abs(F_bushing - F));
        max_force = std::max(max_force, F_bushing);
        min_force = std::min(min_force, F_bushing);
        ASSERT_NEAR(model.plastic_deformation().z(), p, 1e-12);

        // residual offset at the peaks of the motion (to the accuracy of the imposed motion)
        double t = model.sys.GetChTime();
        if (std::abs(t - 0.25) < h / 2 || std::abs(t - 1.25) < h / 2)
            ASSERT_NEAR(model.plastic_deformation().z(), a - uy, 1e-3 * (a - uy));
        if (std::abs(t - 0.75) < h / 2 || std::abs(t - 1.75) < h / 2)
            ASSERT_NEAR(model.plastic_deformation().z(), -(a - uy), 1e-3 * (a - uy));
    }

    EXPECT_LT(max_err, 1e-7 * Y);
    EXPECT_NEAR(max_force, Y, 1e-7 * Y);
    EXPECT_NEAR(min_force, -Y, 1e-7 * Y);
}

// Free node with initial speed: residual plastic offset from the energy balance
TEST_P(NodeBushingPlasticTest, residual_offset) {
    double m = 1;
    double k = 1e4;
    double Y = 100;
    double uy = Y / k;
    double v0 = 2;
    double w = std::sqrt(k / m);
    double h = 2e-5;

    double p_exact = m * (v0 * v0 - w * w * uy * uy) / (2 * Y);  // 0.015
    double umax_exact = p_exact + uy;                            // 0.025

    NodeBushingModel model(std::get<0>(GetParam()), std::get<1>(GetParam()), k, Y);
    model.node->SetPosDt(ChVector3d(v0, 0, 0));

    double umax = 0;
    for (int n = 0; n < 5000; n++) {
        model.sys.DoStepDynamics(h);
        umax = std::max(umax, model.node->GetPos().x());
    }

    EXPECT_NEAR(model.plastic_deformation().x(), p_exact, 0.01 * p_exact);
    EXPECT_NEAR(umax, umax_exact, 0.01 * umax_exact);

    // the remaining motion is an elastic oscillation about the residual offset
    double F = model.force().x();
    EXPECT_NEAR(F, k * (model.node->GetPos().x() - model.plastic_deformation().x()), 1e-6 * Y);
    EXPECT_LE(std::abs(F), Y * (1 + 1e-9));
}

INSTANTIATE_TEST_SUITE_P(FEA,
                         NodeBushingPlasticTest,
                         ::testing::Combine(::testing::Values(BushingType::NODE_NODE, BushingType::NODE_BODY),
                                            ::testing::Values(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, ChTimestepper::Type::EULER_IMPLICIT, ChTimestepper::Type::HHT)));

// Loading and unloading in successive nonlinear static analyses
class NodeBushingStaticTest : public ::testing::TestWithParam<BushingType> {};

TEST_P(NodeBushingStaticTest, static_loading_unloading) {
    double k = 1e3;
    double k2 = 1e3;
    double Y = 10;
    double uy = Y / k;

    NodeBushingModel model(GetParam(), ChTimestepper::Type::EULER_IMPLICIT, k, Y);

    // node sliding along the z axis, connected through an elastic bushing to a fixed driver body
    auto guide = chrono_types::make_shared<ChLinkMatePrismatic>();
    guide->Initialize(model.node, model.ground, ChFrame<>());
    model.sys.AddLink(guide);

    auto driver = chrono_types::make_shared<ChBody>();
    driver->SetFixed(true);
    model.sys.AddBody(driver);
    model.loads->Add(chrono_types::make_shared<ChLoadNodeXYZRotBodyBushingSpherical>(model.node, driver, ChFrame<>(), ChVector3d(k2), ChVector3d(0)));

    // driver position, expected node position and plastic deformation
    double stages[4][3] = {{3.5 * uy, 2.5 * uy, 1.5 * uy}, {0, 0.75 * uy, 1.5 * uy}, {-3.5 * uy, -2.5 * uy, -1.5 * uy}, {0, -0.75 * uy, -1.5 * uy}};
    for (auto& stage : stages) {
        driver->SetPos(ChVector3d(0, 0, stage[0]));
        ChStaticNonLinearAnalysis analysis;
        analysis.SetMaxIterations(50);
        analysis.SetCorrectionTolerance(1e-12, 1e-14);
        model.sys.DoStaticAnalysis(analysis);
        EXPECT_NEAR(model.node->GetPos().z(), stage[1], 1e-10) << "driver at " << stage[0];
        EXPECT_NEAR(model.plastic_deformation().z(), stage[2], 1e-10) << "driver at " << stage[0];
        EXPECT_NEAR(model.force().z(), k2 * (stage[0] - stage[1]), 1e-6 * Y) << "driver at " << stage[0];
    }
}

INSTANTIATE_TEST_SUITE_P(FEA, NodeBushingStaticTest, ::testing::Values(BushingType::NODE_NODE, BushingType::NODE_BODY));

// Copies of the plastic bushings are plastic bushings with the same yield
TEST(FEA, bushing_plastic_clone) {
    auto nodeA = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
    auto nodeB = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
    auto body = chrono_types::make_shared<ChBody>();

    ChLoadNodeXYZRotNodeXYZRotBushingPlastic node_node(nodeA, nodeB, ChFrame<>(), ChVector3d(1), ChVector3d(0), ChVector3d(2, 3, 4));
    std::unique_ptr<ChLoadBase> copy1(node_node.Clone());
    auto plastic1 = dynamic_cast<ChLoadNodeXYZRotNodeXYZRotBushingPlastic*>(copy1.get());
    ASSERT_NE(plastic1, nullptr);
    EXPECT_EQ(plastic1->GetYield(), ChVector3d(2, 3, 4));

    ChLoadNodeXYZRotBodyBushingPlastic node_body(nodeA, body, ChFrame<>(), ChVector3d(1), ChVector3d(0), ChVector3d(2, 3, 4));
    std::unique_ptr<ChLoadBase> copy2(node_body.Clone());
    auto plastic2 = dynamic_cast<ChLoadNodeXYZRotBodyBushingPlastic*>(copy2.get());
    ASSERT_NE(plastic2, nullptr);
    EXPECT_EQ(plastic2->GetYield(), ChVector3d(2, 3, 4));
}

// A load between two FEA nodes with rotations evaluated from the node states (no state vectors) and from given state
// vectors: k*(relative displacement) + c*(relative speed) for a spherical bushing
TEST(FEA, node_node_load_without_state_vectors) {
    double k = 1000;
    double c = 10;

    auto nodeA = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
    auto nodeB = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>());
    ChLoadNodeXYZRotNodeXYZRotBushingSpherical bushing(nodeA, nodeB, ChFrame<>(), ChVector3d(k), ChVector3d(c));
    nodeB->SetPos(ChVector3d(0.01, -0.02, 0.03));
    nodeB->SetPosDt(ChVector3d(0.1, 0.2, -0.3));

    bushing.ComputeQ(nullptr, nullptr);
    ChVector3d force_nodes = bushing.GetForce();

    ChState state_x(bushing.LoadGetNumCoordsPosLevel(), nullptr);
    ChStateDelta state_w(bushing.LoadGetNumCoordsVelLevel(), nullptr);
    bushing.LoadGetStateBlock_x(state_x);
    bushing.LoadGetStateBlock_w(state_w);
    bushing.ComputeQ(&state_x, &state_w);
    ChVector3d force_states = bushing.GetForce();

    // A relative to B: -(0.01, -0.02, 0.03), relative speed -(0.1, 0.2, -0.3)
    ChVector3d expected = k * ChVector3d(-0.01, 0.02, -0.03) + c * ChVector3d(-0.1, -0.2, 0.3);
    EXPECT_NEAR((force_states - expected).Length(), 0, 1e-12);
    EXPECT_NEAR((force_nodes - force_states).Length(), 0, 1e-12);
}
