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
// Unit test for explicit integration with diagonal mass lumping
// (ChTimestepperExplicit::SetDiagonalLumpingON).
//
// - Constraint penalty damping: a node of mass m is held to the ground by a
//   ChLinkNodeFrame, enforced by the penalty force -Cq'*(k*C + r*dC/dt), and
//   starts with velocity v0. The motion is a damped oscillation with
//   w = sqrt(k/m), zeta = r/(2*sqrt(k*m)) and amplitude (v0/w)*exp(-zeta*w*t);
//   with r = 0 it is undamped.
// - Approximate lumping: a free ANCF brick with a consistent (non-diagonal) mass
//   matrix translates rigidly with a 4th order Runge-Kutta integrator. The
//   lumping error is reported by GetLumpingError() and does not stop the motion.
//
// =============================================================================

#include <algorithm>
#include <cmath>

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaANCF_3813.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChSolverLumped.h"
#include "chrono/timestepper/ChTimestepperExplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Largest displacement of the node in [t1, t2], for a penalty stiffness k and damping r.
static double PenaltyOscillation(double m, double k, double r, double v0, double dt, double t1, double t2) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);
    auto node = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, 0, 0));
    node->SetMass(m);
    node->SetPosDt(ChVector3d(v0, 0, 0));
    mesh->AddNode(node);

    auto link = chrono_types::make_shared<ChLinkNodeFrame>();
    link->Initialize(node, ground);
    sys.Add(link);

    auto stepper = chrono_types::make_shared<ChTimestepperEulerSemiImplicit>(&sys);
    stepper->SetConstraintsAsPenaltyON(k, r);
    sys.SetSolver(chrono_types::make_shared<ChSolverLumped>());
    sys.SetTimestepper(stepper);

    double amplitude = 0;
    while (sys.GetChTime() < t2 - dt / 2) {
        sys.DoStepDynamics(dt);
        if (sys.GetChTime() > t1)
            amplitude = std::max(amplitude, std::abs(node->GetPos().x()));
    }
    return amplitude;
}

TEST(ExplicitLumping, ConstraintPenaltyDamping) {
    const double m = 1;
    const double k = 1e4;
    const double v0 = 1;
    const double dt = 1e-4;
    const double t1 = 0.4;
    const double t2 = 0.5;

    const double w = std::sqrt(k / m);  // 100 rad/s, period 0.063 s
    const double A0 = v0 / w;

    // no damping: the amplitude is kept
    double A_undamped = PenaltyOscillation(m, k, 0, v0, dt, t1, t2);
    EXPECT_NEAR(A_undamped, A0, 0.02 * A0);

    // damping ratio 0.1: the amplitude decays as exp(-zeta*w*t)
    const double zeta = 0.1;
    const double r = 2 * zeta * std::sqrt(k * m);
    const double wd = w * std::sqrt(1 - zeta * zeta);
    double A_damped = PenaltyOscillation(m, k, r, v0, dt, t1, t2);
    EXPECT_LT(A_damped, 1.05 * (v0 / wd) * std::exp(-zeta * w * t1));
    EXPECT_GT(A_damped, 0.95 * (v0 / wd) * std::exp(-zeta * w * t2));
}

TEST(ExplicitLumping, ApproximateLumpingRungeKutta) {
    const double a = 0.2;
    const double v0 = 0.5;
    const double dt = 1e-4;
    const int num_steps = 10;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetDensity(1000);
    material->SetYoungModulus(1e6);
    material->SetPoissonRatio(0.3);

    // node order of the trilinear shape functions
    const double corners[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes;
    for (const auto& corner : corners) {
        auto node = chrono_types::make_shared<ChNodeFEAxyz>(a * ChVector3d(corner[0], corner[1], corner[2]));
        node->SetPosDt(ChVector3d(v0, 0, 0));
        mesh->AddNode(node);
        nodes.push_back(node);
    }

    auto element = chrono_types::make_shared<ChElementHexaANCF_3813>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]);
    element->SetInertFlexVec(ChVector3d(a, a, a));
    element->SetMaterial(material);
    element->SetElemNum(0);
    element->SetMooneyRivlin(false);
    element->SetStockAlpha(0, 0, 0, 0, 0, 0, 0, 0, 0);
    mesh->AddElement(element);

    auto solver = chrono_types::make_shared<ChSolverLumped>();
    auto stepper = chrono_types::make_shared<ChTimestepperRungeKutta>(&sys);
    stepper->SetConstraintsAsPenaltyON();
    sys.SetSolver(solver);
    sys.SetTimestepper(stepper);

    for (int i = 0; i < num_steps; i++)
        sys.DoStepDynamics(dt);

    // rigid translation with the initial velocity
    const double dx = v0 * num_steps * dt;
    for (int i = 0; i < 8; i++) {
        EXPECT_NEAR(nodes[i]->GetPos().x(), a * corners[i][0] + dx, 1e-9);
        EXPECT_NEAR(nodes[i]->GetPosDt().x(), v0, 1e-9);
    }

    // the consistent mass matrix of the brick is not diagonal
    EXPECT_GT(solver->GetLumpingError(), 0);
}
