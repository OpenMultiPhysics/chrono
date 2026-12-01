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
// Rolling and spinning friction of NSC contacts with the iterative VI solvers.
//
// A solid sphere (radius R, I = 2/5 m R^2) on a fixed box, with rolling friction mu_r (a length: the rolling torque is
// at most mu_r * Fn):
// - rolling without slipping, it decelerates at a = 5/7 g mu_r / R;
// - spinning about the vertical, with spinning friction mu_s, it slows down at alpha = 5/2 g mu_s / R^2.
// The deceleration and the contact normal force (= m g) are checked for PSOR, PJacobi, APGD and Barzilai-Borwein.
// The projection onto the rolling friction cone also changes the normal contact multiplier; PSOR and PJacobi must
// apply that change to the velocities, otherwise the normal multiplier grows with every iteration and so does the
// rolling resistance.
//
// =============================================================================

#include <string>
#include <tuple>

#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChSolverAPGD.h"
#include "chrono/solver/ChSolverBB.h"
#include "chrono/solver/ChSolverPJacobi.h"
#include "chrono/solver/ChSolverPSOR.h"

#include "gtest/gtest.h"

using namespace chrono;

enum class SolverKind { PSOR, PJACOBI, APGD, BB };

static std::string SolverName(SolverKind kind) {
    switch (kind) {
        case SolverKind::PSOR:
            return "PSOR";
        case SolverKind::PJACOBI:
            return "PJacobi";
        case SolverKind::APGD:
            return "APGD";
        case SolverKind::BB:
            return "BB";
    }
    return "";
}

// Parameters: solver, rolling (true) or spinning (false)
class NSCRollingFriction : public ::testing::TestWithParam<std::tuple<SolverKind, bool>> {};

TEST_P(NSCRollingFriction, deceleration) {
    SolverKind kind = std::get<0>(GetParam());
    bool rolling = std::get<1>(GetParam());

    const double R = 0.1;
    const double rho = 1000;
    const double g = 9.81;
    const double mu = 0.005;
    const double h = 1e-3;

    ChSystemNSC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

    std::shared_ptr<ChIterativeSolverVI> solver;
    switch (kind) {
        case SolverKind::PSOR:
            solver = chrono_types::make_shared<ChSolverPSOR>();
            break;
        case SolverKind::PJACOBI:
            solver = chrono_types::make_shared<ChSolverPJacobi>();
            break;
        case SolverKind::APGD:
            solver = chrono_types::make_shared<ChSolverAPGD>();
            break;
        case SolverKind::BB:
            solver = chrono_types::make_shared<ChSolverBB>();
            break;
    }
    // Each step starts from the multipliers of the previous one (warm start), and the sphere is in a steady contact,
    // so a few iterations reach the solution; 30 iterations are used for all solvers.
    solver->SetMaxIterations(30);
    solver->SetTolerance(0);
    solver->EnableWarmStart(true);
    sys.SetSolver(solver);

    auto mat = chrono_types::make_shared<ChContactMaterialNSC>();
    mat->SetFriction(0.5f);
    mat->SetRestitution(0);
    if (rolling)
        mat->SetRollingFriction((float)mu);
    else
        mat->SetSpinningFriction((float)mu);

    auto ground = chrono_types::make_shared<ChBodyEasyBox>(10, 10, 0.2, 1000, false, true, mat);
    ground->SetPos(ChVector3d(0, 0, -0.1));
    ground->SetFixed(true);
    sys.Add(ground);

    auto ball = chrono_types::make_shared<ChBodyEasySphere>(R, rho, false, true, mat);
    ball->SetPos(ChVector3d(0, 0, R));
    sys.Add(ball);

    while (sys.GetChTime() < 0.2 - h / 2)
        sys.DoStepDynamics(h);

    // Rolling without slipping along +X at 1 m/s, or spinning at 10 rad/s about the vertical
    if (rolling) {
        ball->SetPosDt(ChVector3d(1, 0, 0));
        ball->SetAngVelParent(ChVector3d(0, 1 / R, 0));
    } else {
        ball->SetAngVelParent(ChVector3d(0, 0, 10));
    }
    auto speed = [&]() { return rolling ? ball->GetPosDt().x() : ball->GetAngVelParent().z(); };
    double rate = rolling ? 5.0 / 7.0 * g * mu / R : 2.5 * g * mu / (R * R);

    double t0 = sys.GetChTime();
    while (sys.GetChTime() < t0 + 0.1 - h / 2)
        sys.DoStepDynamics(h);
    double v1 = speed();
    while (sys.GetChTime() < t0 + 0.3 - h / 2)
        sys.DoStepDynamics(h);
    double v2 = speed();

    // Contact normal force
    class ContactReporter : public ChContactContainer::ReportContactCallback {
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
            normal_force += force.x();
            return true;
        }
        double normal_force = 0;
    };
    auto reporter = chrono_types::make_shared<ContactReporter>();
    sys.GetContactContainer()->ReportAllContacts(reporter);
    double weight = ball->GetMass() * g;

    std::cout << SolverName(kind) << (rolling ? " rolling" : " spinning") << ": deceleration " << (v1 - v2) / 0.2 << " (" << rate << ")  normal force " << reporter->normal_force
              << " (" << weight << ")" << std::endl;
    ASSERT_NEAR((v1 - v2) / 0.2, rate, 0.01 * rate);
    ASSERT_NEAR(reporter->normal_force, weight, 0.01 * weight);
}

INSTANTIATE_TEST_SUITE_P(NSC,
                         NSCRollingFriction,
                         ::testing::Combine(::testing::Values(SolverKind::PSOR, SolverKind::PJACOBI, SolverKind::APGD, SolverKind::BB), ::testing::Bool()));
