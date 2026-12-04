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
// Test for the HHT integrator with an iterative solver stopped at its iteration limit.
//
// A chain of N links connected by revolute joints, the first one pinned to the ground, falls under gravity from a
// horizontal configuration at rest. The Schur complement of the chain constraints is poorly conditioned, so an
// iterative solver with a few iterations resolves its low modes only in part, and the Newton iteration of HHT does not
// converge within a step. The integration must nevertheless remain stable:
// - the mechanism conserves energy and HHT (alpha < 0) dissipates it, so the total energy must not exceed the initial
//   one (up to a small tolerance for the inexact solves);
// - the motion must agree with the one obtained with a direct solver (converged Newton iteration).
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverPSOR.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "gtest/gtest.h"

using namespace chrono;

enum class SolverType { BB, PSOR, SPARSE_QR };

struct ChainResult {
    double max_energy_gain;  // max over the steps of E(t) - E(0)
    ChVector3d tip;          // position of the free end at the final time
};

static ChainResult SimulateChain(SolverType solver_type) {
    const int num_links = 20;
    const double length = 0.1;
    const double mass = 1;
    const double g = 9.81;
    const double h = 1e-3;
    const double t_end = 1;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    // Links along x, rotating about y
    std::vector<std::shared_ptr<ChBody>> links;
    std::shared_ptr<ChBody> prev = ground;
    for (int i = 0; i < num_links; i++) {
        auto link = chrono_types::make_shared<ChBody>();
        link->SetMass(mass);
        link->SetInertiaXX(ChVector3d(1e-4, mass * length * length / 12, mass * length * length / 12));
        link->SetPos(ChVector3d((i + 0.5) * length, 0, 0));
        sys.AddBody(link);

        auto joint = chrono_types::make_shared<ChLinkLockRevolute>();
        joint->Initialize(prev, link, ChFrame<>(ChVector3d(i * length, 0, 0), QuatFromAngleX(CH_PI_2)));
        sys.AddLink(joint);

        links.push_back(link);
        prev = link;
    }

    switch (solver_type) {
        case SolverType::BB: {
            auto solver = chrono_types::make_shared<ChSolverBB>();
            solver->SetMaxIterations(30);
            solver->SetTolerance(0);
            sys.SetSolver(solver);
            break;
        }
        case SolverType::PSOR: {
            auto solver = chrono_types::make_shared<ChSolverPSOR>();
            solver->SetMaxIterations(30);
            solver->SetTolerance(0);
            sys.SetSolver(solver);
            break;
        }
        case SolverType::SPARSE_QR:
            sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
            break;
    }

    auto hht = chrono_types::make_shared<ChTimestepperHHT>(&sys);
    hht->SetAlpha(-0.2);
    hht->SetMaxIters(10);
    hht->SetStepControl(false);
    sys.SetTimestepper(hht);

    auto energy = [&]() {
        double e = 0;
        for (const auto& link : links) {
            ChVector3d w = link->GetAngVelLocal();
            e += 0.5 * link->GetMass() * link->GetPosDt().Length2() + 0.5 * w.Dot(link->GetInertia() * w) + link->GetMass() * g * link->GetPos().z();
        }
        return e;
    };

    double e0 = energy();
    ChainResult result{0, VNULL};
    int num_steps = (int)std::lround(t_end / h);
    for (int k = 0; k < num_steps; k++) {
        sys.DoStepDynamics(h);
        double e = energy();
        if (!std::isfinite(e)) {
            result.max_energy_gain = e;
            break;
        }
        result.max_energy_gain = std::max(result.max_energy_gain, e - e0);
    }
    result.tip = links.back()->TransformPointLocalToParent(ChVector3d(length / 2, 0, 0));

    return result;
}

class HHTIterativeSolverTest : public ::testing::TestWithParam<SolverType> {};

TEST_P(HHTIterativeSolverTest, falling_chain) {
    ChainResult ref = SimulateChain(SolverType::SPARSE_QR);
    ChainResult res = SimulateChain(GetParam());

    // Converged Newton iteration: no energy gain
    EXPECT_LT(ref.max_energy_gain, 1e-6);

    // Iterative solver: bounded energy (the chain, of mass 20 kg, can release up to 20*g*1 m = 196 J) and the same
    // motion (measured: energy gain below 0.07 J, tip within 0.4 mm of the direct solution)
    ASSERT_TRUE(std::isfinite(res.max_energy_gain));
    EXPECT_LT(res.max_energy_gain, 0.5);
    EXPECT_LT((res.tip - ref.tip).Length(), 5e-3);
}

INSTANTIATE_TEST_SUITE_P(ChronoSolver, HHTIterativeSolverTest, ::testing::Values(SolverType::BB, SolverType::PSOR));
