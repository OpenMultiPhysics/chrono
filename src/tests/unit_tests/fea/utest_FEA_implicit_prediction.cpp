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
// Unit test for the velocity prediction of the implicit integrators on FEA meshes.
//
// The implicit integrators (Euler implicit, trapezoidal, Newmark, HHT) start the Newton iteration from a linearized
// step, whose matrix is set up at the explicit guess x0 + h*v. Some elements compute their stiffness and damping
// matrices from data cached in their force evaluation (ChElementShellANCF_3423: nodal coordinates, ANS strains and EAS
// Jacobians), so the forces must be evaluated at that state before the matrix is loaded. Otherwise, in the first step
// of Euler implicit and Newmark (no force evaluation before the prediction), the EAS Jacobians of the ANCF shell are
// still zero, their inverse is infinite, and the factorization of the matrix fails.
//
// Test: a free 2x2 plate of ChElementShellANCF_3423 elements in uniform translation, without gravity. The exact
// solution is x(t) = x0 + v0*t, v(t) = v0 (no strain, no internal forces), which every one of these integrators
// reproduces exactly.
//
// The velocities of the state at which the matrix is set up must be consistent with its positions. With the
// velocities v of the beginning of the step at the positions x0 + h*v, a body that rotates at w is seen stretching at
// the rate h*w^2 (for any two points, (dx + h*dv).dv = h*|dv|^2 = h*w^2*|dx|^2), and elements whose stiffness depends
// on the velocities (structural damping) give a matrix that slows down the modified Newton iteration reusing it. The
// velocities of the guess are therefore extrapolated with the step-averaged velocity rate (Vnew - V)/dt of the last
// accepted step.
//
// Test: the same plate (steel, structural damping) spinning in its plane at w = 20 rad/s about its center node. The
// first solver setup of every step after the first (when a previous step's velocity rate is available) is inspected:
// the stretch rate (dx.dv)/|dx|^2 of every node relative to the center node, in units of h*w^2, is 1 with the
// velocities of the beginning of the step, and of order (h*w)^2 = 4e-4 for a consistent second-order state (Backward
// Euler's first-order position update x_new = x + h*v_new approaches 0.5 in steady circular motion and is exempted from
// the < 0.05 bound).
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <functional>

#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static void TranslatingPlate(ChTimestepper::Type type) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto solver = chrono_types::make_shared<ChSolverSparseLU>();
    sys.SetSolver(solver);

    sys.SetTimestepperType(type);
    auto integrator = std::static_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());
    integrator->SetMaxIters(10);
    integrator->SetAbsTolerances(1e-10);
    integrator->SetStepControl(false);

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);

    const int n = 2;         // elements per side
    const double L = 0.5;    // plate side
    const double t = 0.01;   // plate thickness
    const double d = L / n;  // element side
    const ChVector3d v0(1.0, 0.5, -0.2);

    std::vector<std::shared_ptr<ChNodeFEAxyzD>> nodes;
    for (int j = 0; j <= n; j++) {
        for (int i = 0; i <= n; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAxyzD>(ChVector3d(i * d, j * d, 0), ChVector3d(0, 0, 1));
            node->SetPosDt(v0);
            mesh->AddNode(node);
            nodes.push_back(node);
        }
    }

    auto mat = chrono_types::make_shared<ChMaterialShellANCF>(1000, 1e7, 0.3);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            auto element = chrono_types::make_shared<ChElementShellANCF_3423>();
            element->SetNodes(nodes[j * (n + 1) + i], nodes[j * (n + 1) + i + 1], nodes[(j + 1) * (n + 1) + i + 1], nodes[(j + 1) * (n + 1) + i]);
            element->SetDimensions(d, d);
            element->AddLayer(t, 0, mat);
            element->SetAlphaDamp(0.01);
            mesh->AddElement(element);
        }
    }

    sys.Add(mesh);

    std::vector<ChVector3d> x0;
    for (auto& node : nodes)
        x0.push_back(node->GetPos());

    const double h = 1e-3;
    for (int k = 0; k < 5; k++)
        sys.DoStepDynamics(h);

    const double time = sys.GetChTime();
    for (size_t i = 0; i < nodes.size(); i++) {
        ChVector3d x_exact = x0[i] + v0 * time;
        ASSERT_TRUE(std::isfinite(nodes[i]->GetPos().Length()));
        EXPECT_NEAR((nodes[i]->GetPos() - x_exact).Length(), 0.0, 1e-10);
        EXPECT_NEAR((nodes[i]->GetPosDt() - v0).Length(), 0.0, 1e-10);
        EXPECT_NEAR((nodes[i]->GetSlope1() - ChVector3d(0, 0, 1)).Length(), 0.0, 1e-10);
    }
}

TEST(ImplicitPrediction, ANCFshell_euler_implicit) {
    TranslatingPlate(ChTimestepper::Type::EULER_IMPLICIT);
}

TEST(ImplicitPrediction, ANCFshell_trapezoidal) {
    TranslatingPlate(ChTimestepper::Type::TRAPEZOIDAL);
}

TEST(ImplicitPrediction, ANCFshell_newmark) {
    TranslatingPlate(ChTimestepper::Type::NEWMARK);
}

TEST(ImplicitPrediction, ANCFshell_hht) {
    TranslatingPlate(ChTimestepper::Type::HHT);
}

// Direct sparse solver that calls a function at its next setup (the system holds the state at which the matrix is
// evaluated).
class SetupInspector : public ChSolverSparseLU {
  public:
    virtual bool Setup(ChSystemDescriptor& sysd, bool analyze) override {
        if (inspect) {
            callback();
            inspect = false;
        }
        return ChSolverSparseLU::Setup(sysd, analyze);
    }

    bool inspect = false;
    std::function<void()> callback;
};

static void SpinningPlate(ChTimestepper::Type type) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto solver = chrono_types::make_shared<SetupInspector>();
    sys.SetSolver(solver);

    sys.SetTimestepperType(type);
    auto integrator = std::static_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());
    integrator->SetMaxIters(10);
    integrator->SetAbsTolerances(1e-8);
    integrator->SetStepControl(false);

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);

    const int n = 2;         // elements per side
    const double L = 0.5;    // plate side
    const double t = 0.01;   // plate thickness
    const double d = L / n;  // element side
    const double w = 20;     // spin rate about the plate normal
    const ChVector3d center(L / 2, L / 2, 0);

    std::vector<std::shared_ptr<ChNodeFEAxyzD>> nodes;
    for (int j = 0; j <= n; j++) {
        for (int i = 0; i <= n; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAxyzD>(ChVector3d(i * d, j * d, 0), ChVector3d(0, 0, 1));
            node->SetPosDt(Vcross(ChVector3d(0, 0, w), node->GetPos() - center));
            mesh->AddNode(node);
            nodes.push_back(node);
        }
    }
    auto node_c = nodes[(n / 2) * (n + 1) + n / 2];

    auto mat = chrono_types::make_shared<ChMaterialShellANCF>(7800, 2e11, 0.3);
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            auto element = chrono_types::make_shared<ChElementShellANCF_3423>();
            element->SetNodes(nodes[j * (n + 1) + i], nodes[j * (n + 1) + i + 1], nodes[(j + 1) * (n + 1) + i + 1], nodes[(j + 1) * (n + 1) + i]);
            element->SetDimensions(d, d);
            element->AddLayer(t, 0, mat);
            element->SetAlphaDamp(0.01);
            mesh->AddElement(element);
        }
    }

    sys.Add(mesh);

    const double h = 1e-3;

    // Largest stretch rate between a node and the center node at the setup, in units of h*w^2
    double stretch_rate = 0;
    solver->callback = [&]() {
        stretch_rate = 0;
        for (auto& node : nodes) {
            if (node == node_c)
                continue;
            ChVector3d dx = node->GetPos() - node_c->GetPos();
            ChVector3d dv = node->GetPosDt() - node_c->GetPosDt();
            stretch_rate = std::max(stretch_rate, std::abs(Vdot(dx, dv)) / (dx.Length2() * h * w * w));
        }
    };

    for (int k = 0; k < 5; k++) {
        solver->inspect = true;
        sys.DoStepDynamics(h);
        ASSERT_FALSE(solver->inspect);  // the matrix was set up in this step
        // Backward Euler's position update x_new = x + h*v_new is first order, so a circle-preserving steady step
        // (|dx_new| = |dx|) satisfies dx_new.dv_new = 0.5*h*|dv_new|^2, a stretch rate of 0.5 in units of h*w^2.
        if (k > 0 && type != ChTimestepper::Type::EULER_IMPLICIT)
            EXPECT_LT(stretch_rate, 0.05) << "step " << k;
    }

    // The plate keeps spinning rigidly
    for (auto& node : nodes) {
        ChVector3d dx = node->GetPos() - node_c->GetPos();
        ChVector3d dv = node->GetPosDt() - node_c->GetPosDt();
        EXPECT_NEAR(dv.Length(), w * dx.Length(), 1e-2 * w * L);
    }
}

TEST(ImplicitPrediction, ANCFshell_spin_euler_implicit) {
    SpinningPlate(ChTimestepper::Type::EULER_IMPLICIT);
}

TEST(ImplicitPrediction, ANCFshell_spin_trapezoidal) {
    SpinningPlate(ChTimestepper::Type::TRAPEZOIDAL);
}

TEST(ImplicitPrediction, ANCFshell_spin_newmark) {
    SpinningPlate(ChTimestepper::Type::NEWMARK);
}

TEST(ImplicitPrediction, ANCFshell_spin_hht) {
    SpinningPlate(ChTimestepper::Type::HHT);
}
