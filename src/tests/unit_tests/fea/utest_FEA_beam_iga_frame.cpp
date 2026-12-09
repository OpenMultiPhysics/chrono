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
// Unit test for ChLinkBeamIGAFrame: propped cantilever under self weight.
//
// An IGA beam of length L along X is clamped at x = 0 and supported at x = a by
// a ChLinkBeamIGAFrame attached to the fixed ground (the link constrains the Y
// and Z displacements of the beam centerline at the projection of the attachment
// point). For a uniform load q and Euler-Bernoulli theory, compatibility of the
// cantilever deflection at x = a gives the support reaction
//
//   R = q (6 L^2 - 4 L a + a^2) / (8 a)
//
// (R = 3/8 q L for a = L). The support is placed between the points at which the
// link samples the spline before refining the projection, so the reaction checks
// the projection, and it is checked after both a linear and a nonlinear static
// analysis; the latter needs the constraint residual and the constraint Jacobian
// at every Newton iteration.
//
// =============================================================================

#include <vector>

#include "chrono/fea/ChBuilderBeam.h"
#include "chrono/fea/ChLinkBeamIGAFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/geometry/ChBasisToolsBSpline.h"
#include "chrono/geometry/ChLineBSpline.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

enum class StaticAnalysis { LINEAR, NONLINEAR };

// Solve the propped cantilever and return the reaction force on the ground body, in absolute frame.
ChVector3d ProppedCantileverReaction(int nspans, double a, double L, double w, double rho, double g, StaticAnalysis type) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    auto mesh = chrono_types::make_shared<ChMesh>();
    sys.Add(mesh);

    auto section = chrono_types::make_shared<ChBeamSectionCosseratEasyRectangular>(w, w, 2e11, 1e11, rho);

    // Cubic B-spline centerline with uniform clamped knots and control points at the Greville abscissae
    // x_i = L (t_(i+1) + t_(i+2) + t_(i+3)) / 3, so that the parametrization is linear in x and the lumped
    // nodal weights equal the integrals of the basis functions (work-equivalent self weight).
    const int order = 3;
    const int npoints = nspans + order;
    ChVectorDynamic<> knots(npoints + order + 1);
    ChBasisToolsBSpline::ComputeKnotUniformMultipleEnds(knots, order);
    std::vector<ChVector3d> points;
    for (int i = 0; i < npoints; ++i)
        points.push_back(ChVector3d(L * (knots(i + 1) + knots(i + 2) + knots(i + 3)) / 3, 0, 0));
    ChLineBSpline centerline(order, points, &knots);

    ChBuilderBeamIGA builder;
    builder.BuildBeam(mesh, section, centerline, VECT_Y);

    // Clamp the root: the first control point carries the end position and the end section rotation.
    builder.GetLastBeamNodes().front()->SetFixed(true);

    std::vector<std::shared_ptr<ChElementBeamIGA>> elements = builder.GetLastBeamElements();

    auto support = chrono_types::make_shared<ChLinkBeamIGAFrame>();
    ChVector3d support_pos(a, 0, 0);
    support->Initialize(elements, ground, &support_pos);
    sys.Add(support);

    if (type == StaticAnalysis::LINEAR)
        sys.DoStaticLinear();
    else
        sys.DoStaticNonlinear(20);

    return support->GetFrameBodyAbs().TransformDirectionLocalToParent(support->GetReactionOnBody());
}

}  // namespace

TEST(ChLinkBeamIGAFrame, propped_cantilever_reaction) {
    const double L = 1.0;
    const double w = 0.02;
    const double rho = 7800.0;
    const double g = 9.81;
    const double q = rho * w * w * g;  // self weight per unit length

    // Support position between the points at which the link samples each element (6 per span) before
    // refining the projection: the nearest sample is x = 0.75 for both meshes, which changes R by 1.6%.
    const double a = 0.742;
    const double R = q * (6 * L * L - 4 * L * a + a * a) / (8 * a);

    for (int nspans : {8, 12}) {
        for (auto type : {StaticAnalysis::LINEAR, StaticAnalysis::NONLINEAR}) {
            ChVector3d f_body = ProppedCantileverReaction(nspans, a, L, w, rho, g, type);
            const char* name = (type == StaticAnalysis::LINEAR) ? "linear" : "nonlinear";

            // The beam pushes the support down with force R.
            EXPECT_NEAR(f_body.x(), 0.0, 1e-6 * R) << "nspans=" << nspans << " " << name;
            EXPECT_NEAR(f_body.y(), 0.0, 1e-6 * R) << "nspans=" << nspans << " " << name;
            EXPECT_NEAR(f_body.z(), -R, 2e-3 * R) << "nspans=" << nspans << " " << name;
        }
    }
}
