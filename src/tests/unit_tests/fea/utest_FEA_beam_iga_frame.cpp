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
// Unit test for ChLinkBeamIGAFrame in nonlinear static equilibrium.
//
// =============================================================================

#include <cmath>
#include <vector>

#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChLinkBeamIGAFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

TEST(IGA_Beam_Frame, NonlinearStaticReactionIndependentOfMesh) {
    const double L = 1.0;
    const double w = 0.02;
    const double rho = 7800.0;
    const double g = 9.81;
    const double weight = rho * w * w * L * g;

    for (int nspans : {3, 6, 8}) {
        ChSystemNSC sys;
        sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

        auto solver = chrono_types::make_shared<ChSolverSparseLU>();
        sys.SetSolver(solver);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.Add(ground);

        auto mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);

        auto section = chrono_types::make_shared<ChBeamSectionCosseratEasyRectangular>(w, w, 2e11, 1e11, rho);
        ChBuilderBeamIGA builder;
        builder.BuildBeam(mesh, section, nspans, ChVector3d(-0.5 * L, 0, 0), ChVector3d(0.5 * L, 0, 0), VECT_Y, 3);

        std::vector<std::shared_ptr<ChElementBeamIGA>> elems;
        for (auto& el : builder.GetLastBeamElements()) {
            if (auto iga = std::dynamic_pointer_cast<ChElementBeamIGA>(el))
                elems.push_back(iga);
        }

        auto sleeve = chrono_types::make_shared<ChLinkBeamIGAFrame>();
        ChVector3d origin(0, 0, 0);
        sleeve->Initialize(elems, ground, &origin);
        sys.Add(sleeve);

        ASSERT_TRUE(sys.DoStaticNonlinear(20));

        ChVector3d f_body = sleeve->GetFrameBodyAbs().TransformDirectionLocalToParent(sleeve->GetReactionOnBody());

        EXPECT_NEAR(f_body.x(), 0.0, 1e-4 * weight) << "nspans=" << nspans;
        EXPECT_NEAR(f_body.y(), 0.0, 1e-4 * weight) << "nspans=" << nspans;
        EXPECT_NEAR(f_body.z(), -weight, 1e-3 * weight) << "nspans=" << nspans;
    }
}
