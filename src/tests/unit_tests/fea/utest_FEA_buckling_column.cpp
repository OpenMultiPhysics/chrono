// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Linear buckling analysis (ChBucklingAnalysis) of Euler columns of ChElementBeamEuler elements with a rectangular
// section, against the Euler critical loads P_cr = pi^2 E I / (K L)^2:
// - cantilever (K = 2): P_n = (2n - 1)^2 pi^2 E I / (4 L^2), so the lowest load factors per unit compressive tip load
//   are 1, 4, 9, 25 times P_cr of the weak axis (I_strong = 4 I_weak for a 1:2 section);
// - pinned-pinned (K = 1): P_1 = pi^2 E I / L^2.
//
// =============================================================================

#include <cmath>
#include <memory>

#include "gtest/gtest.h"

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChBucklingAnalysis.h"
#include "chrono/physics/ChLinkMate.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/utils/ChConstants.h"

#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChMesh.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

const double length = 1.0;
const double E_mod = 210e9;
const double width_y = 0.01;
const double width_z = 0.02;
const double I_weak = width_z * std::pow(width_y, 3) / 12;  // bending in the y direction
const int num_elements = 10;

// Column along x, loaded by a unit compressive force at its free end, supported at its first node by a link to a
// fixed body with the given constrained coordinates, and at its last node by a second link if requested.
int SolveColumn(bool pinned, int num_modes, ChVectorDynamic<>& load_factors, ChMatrixDynamic<>& modes) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto section = chrono_types::make_shared<ChBeamSectionEulerEasyRectangular>(width_y, width_z, E_mod, E_mod / 2.6, 7800);

    ChBuilderBeamEuler builder;
    builder.BuildBeam(mesh, section, num_elements, ChVector3d(0, 0, 0), ChVector3d(length, 0, 0), ChVector3d(0, 1, 0));
    auto node_A = builder.GetLastBeamNodes().front();
    auto node_B = builder.GetLastBeamNodes().back();

    if (pinned) {
        // Pin at A (rotation about the axis held, against the torsional rigid motion), roller along x at B
        auto pin = chrono_types::make_shared<ChLinkMateGeneric>(true, true, true, true, false, false);
        pin->Initialize(node_A, ground, ChFrame<>(node_A->GetPos()));
        sys.Add(pin);
        auto roller = chrono_types::make_shared<ChLinkMateGeneric>(false, true, true, false, false, false);
        roller->Initialize(node_B, ground, ChFrame<>(node_B->GetPos()));
        sys.Add(roller);
    } else {
        // Clamped at A
        auto clamp = chrono_types::make_shared<ChLinkMateGeneric>(true, true, true, true, true, true);
        clamp->Initialize(node_A, ground, ChFrame<>(node_A->GetPos()));
        sys.Add(clamp);
    }

    // Reference load: unit compressive force at the free end
    node_B->SetForce(ChVector3d(-1, 0, 0));

    ChBucklingAnalysis buckling(num_modes);
    return buckling.Solve(sys, modes, load_factors);
}

}  // end namespace

TEST(ChBucklingAnalysis, cantilever) {
    const double P_cr = CH_PI * CH_PI * E_mod * I_weak / (4 * length * length);  // 863.59 N

    ChVectorDynamic<> load_factors;
    ChMatrixDynamic<> modes;
    int found = SolveColumn(false, 4, load_factors, modes);
    ASSERT_EQ(found, 4);

    // Weak axis n = 1, strong axis n = 1, weak axis n = 2, weak axis n = 3
    EXPECT_NEAR(load_factors(0) / P_cr, 1.0, 1e-5);
    EXPECT_NEAR(load_factors(1) / P_cr, 4.0, 4e-5);
    EXPECT_NEAR(load_factors(2) / P_cr, 9.0, 9e-3);
    EXPECT_NEAR(load_factors(3) / P_cr, 25.0, 25e-2);

    // The first mode bends in y (weak axis): its tip displacement is along y, not z
    ASSERT_EQ(modes.rows(), 6 * (num_elements + 1));
    int tip = 6 * num_elements;
    EXPECT_GT(std::abs(modes(tip + 1, 0)), 0.5);
    EXPECT_LT(std::abs(modes(tip + 2, 0)), 1e-6);
}

TEST(ChBucklingAnalysis, pinned_pinned) {
    const double P_cr = CH_PI * CH_PI * E_mod * I_weak / (length * length);  // 3454.4 N

    ChVectorDynamic<> load_factors;
    ChMatrixDynamic<> modes;
    int found = SolveColumn(true, 1, load_factors, modes);
    ASSERT_GE(found, 1);
    EXPECT_NEAR(load_factors(0) / P_cr, 1.0, 1e-4);
}
