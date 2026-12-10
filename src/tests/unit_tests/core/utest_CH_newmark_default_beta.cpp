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
// Test that ChTimestepperNewmark default parameters satisfy the unconditional
// stability condition with numerical damping: beta > (gamma + 0.5)^2 / 4.
//
// =============================================================================

#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChTimestepperNewmark, default_parameters_unconditionally_stable) {
    ChTimestepperNewmark stepper;
    const double gamma = stepper.GetGamma();
    const double beta = stepper.GetBeta();
    EXPECT_DOUBLE_EQ(gamma, 0.6);
    EXPECT_DOUBLE_EQ(beta, 0.32);
    EXPECT_GT(beta, 0.25 * (gamma + 0.5) * (gamma + 0.5));
}
