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
// Unit test for ChSystemDescriptor::ConstraintsProject across mixed constraint
// modes (LOCK, FREE, UNILATERAL, FRICTION) and LOCK subclasses overriding
// Project() (ChConstraintTwoGenericBoxed).
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/solver/ChConstraintContactNormal.h"
#include "chrono/solver/ChConstraintContactTangential.h"
#include "chrono/solver/ChConstraintRollingNormal.h"
#include "chrono/solver/ChConstraintRollingTangential.h"
#include "chrono/solver/ChConstraintTwoBodies.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/solver/ChConstraintTwoGenericBoxed.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/solver/ChVariablesBodyOwnMass.h"
#include "chrono/solver/ChVariablesGeneric.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChSystemDescriptor, constraints_project_mixed_modes_and_boxed_lock) {
    ChVariablesBodyOwnMass bodyA;
    ChVariablesBodyOwnMass bodyB;
    ChVariablesGeneric genA(2);
    ChVariablesGeneric genB(2);

    ChConstraintContactNormal c_norm;
    ChConstraintContactTangential c_tu;
    ChConstraintContactTangential c_tv;
    c_norm.SetFrictionCoefficient(0.5);
    c_norm.SetCohesion(0.0);
    c_norm.SetTangentialConstraintU(&c_tu);
    c_norm.SetTangentialConstraintV(&c_tv);
    c_norm.SetValid(true);
    c_tu.SetValid(true);
    c_tv.SetValid(true);

    ChConstraintTwoBodies c_lock_body(&bodyA, &bodyB);
    c_lock_body.SetMode(ChConstraint::Mode::LOCK);

    ChConstraintTwoGeneric c_lock_gen(&genA, &genB);
    c_lock_gen.SetMode(ChConstraint::Mode::LOCK);

    ChConstraintTwoGeneric c_inactive(&genA, &genB);
    c_inactive.SetDisabled(true);

    ChConstraintTwoGeneric c_free(&genA, &genB);
    c_free.SetMode(ChConstraint::Mode::FREE);

    // Boxed constraints inherit Mode::LOCK yet override Project() to clamp onto [l_min, l_max].
    ChConstraintTwoGenericBoxed c_boxed_hi(&genA, &genB);
    c_boxed_hi.SetBoxedMinMax(-5.0, 8.0);
    ChConstraintTwoGenericBoxed c_boxed_lo(&genA, &genB);
    c_boxed_lo.SetBoxedMinMax(-5.0, 8.0);

    ChConstraintTwoGeneric c_uni_neg(&genA, &genB);
    c_uni_neg.SetMode(ChConstraint::Mode::UNILATERAL);
    ChConstraintTwoGeneric c_uni_pos(&genA, &genB);
    c_uni_pos.SetMode(ChConstraint::Mode::UNILATERAL);

    // Place rolling normal AFTER intervening LOCK constraints and referencing c_norm BEFORE them,
    // exercising cross-constraint FRICTION ordering.
    ChConstraintRollingNormal c_rnorm;
    ChConstraintRollingTangential c_ru;
    ChConstraintRollingTangential c_rv;
    c_rnorm.SetRollingFrictionCoefficient(0.2f);
    c_rnorm.SetSpinningFrictionCoefficient(0.1f);
    c_rnorm.SetNormalConstraint(&c_norm);
    c_rnorm.SetRollingConstraintU(&c_ru);
    c_rnorm.SetRollingConstraintV(&c_rv);
    c_rnorm.SetValid(true);
    c_ru.SetValid(true);
    c_rv.SetValid(true);

    ChSystemDescriptor sysd;
    sysd.BeginInsertion();
    sysd.InsertVariables(&bodyA);
    sysd.InsertVariables(&bodyB);
    sysd.InsertVariables(&genA);
    sysd.InsertVariables(&genB);
    sysd.InsertConstraint(&c_lock_body);
    sysd.InsertConstraint(&c_norm);
    sysd.InsertConstraint(&c_tu);
    sysd.InsertConstraint(&c_tv);
    sysd.InsertConstraint(&c_inactive);
    sysd.InsertConstraint(&c_free);
    sysd.InsertConstraint(&c_boxed_hi);
    sysd.InsertConstraint(&c_lock_gen);
    sysd.InsertConstraint(&c_uni_neg);
    sysd.InsertConstraint(&c_boxed_lo);
    sysd.InsertConstraint(&c_uni_pos);
    sysd.InsertConstraint(&c_ru);
    sysd.InsertConstraint(&c_rv);
    sysd.InsertConstraint(&c_rnorm);
    sysd.EndInsertion();

    const unsigned int nc = sysd.CountActiveConstraints();
    ASSERT_EQ(nc, 12u);

    // Initial multipliers: [lock_body, c_norm, c_tu, c_tv, boxed_hi, lock_gen, uni_neg, boxed_lo, uni_pos, c_ru, c_rv, c_rnorm]
    ChVectorDynamic<> l_init(nc);
    l_init << -12.3, 10.0, 6.0, 8.0, 14.0, 45.6, -3.5, -9.0, 4.2, 3.0, 4.0, 5.0;

    // Reference 3-pass projection on a clean copy.
    ChVectorDynamic<> l_ref = l_init;
    sysd.FromVectorToConstraints(l_ref);
    for (const auto& constr : sysd.GetConstraints()) {
        if (constr->IsActive())
            constr->Project();
    }
    sysd.FromConstraintsToVector(l_ref, false);

    // Reset internal multipliers to sentinel values before calling ConstraintsProject(), ensuring LOCK multipliers do
    // not depend on unprojected internal state.
    for (const auto& constr : sysd.GetConstraints()) {
        constr->SetLagrangeMultiplier(-999.0);
    }

    ChVectorDynamic<> l_proj = l_init;
    sysd.ConstraintsProject(l_proj);

    for (unsigned int i = 0; i < nc; ++i) {
        EXPECT_NEAR(l_proj(i), l_ref(i), 1e-15) << "mismatch at active index " << i;
    }

    // Analytic checks on individual modes
    EXPECT_DOUBLE_EQ(l_proj(0), -12.3);
    EXPECT_DOUBLE_EQ(l_proj(4), 8.0);
    EXPECT_DOUBLE_EQ(l_proj(5), 45.6);
    EXPECT_DOUBLE_EQ(l_proj(6), 0.0);
    EXPECT_DOUBLE_EQ(l_proj(7), -5.0);
    EXPECT_DOUBLE_EQ(l_proj(8), 4.2);

    // Friction cone check after contact normal + rolling projection
    const double fn = l_proj(1);
    const double ft = std::hypot(l_proj(2), l_proj(3));
    EXPECT_GT(fn, 0.0);
    EXPECT_LE(ft, 0.5 * fn + 1e-12);

    const double tr = std::hypot(l_proj(9), l_proj(10));
    EXPECT_LE(tr, 0.2 * fn + 1e-6);
    EXPECT_LE(std::abs(l_proj(11)), 0.1 * fn + 1e-6);
}
