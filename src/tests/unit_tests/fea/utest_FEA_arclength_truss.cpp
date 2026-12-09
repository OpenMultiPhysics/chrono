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
// Arc-length static analysis (ChStaticArcLengthAnalysis) of the snap-through of a shallow two-bar (von Mises) truss
// of ChElementBar elements: supports at (-a, 0) and (a, 0), apex at (0, h), vertical load P at the apex. With the
// apex deflection w, the bar length L = sqrt(a^2 + (h - w)^2) and the axial force N = EA (L - L0) / L0, equilibrium is
//   P(w) = 2 EA (h - w) (1 / L - 1 / L0).
// P(w) has a limit point at L^3 = a^2 L0 (dP/dw = 0), falls to -P_lim, and passes 0 again at w = 2h (the inverted
// truss). Load control cannot pass the limit point; the arc-length analysis follows the whole path.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChStaticArcLengthAnalysis.h"

#include "chrono/fea/ChElementBar.h"
#include "chrono/fea/ChLinkNodeFrame.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

const double half_span = 1.0;  // a
const double rise = 0.1;       // h
const double EA = 1e6;
const double P_ref = 100;  // reference load at the apex (downwards)

double L0() {
    return std::sqrt(half_span * half_span + rise * rise);
}

// Load P(w) of the analytic equilibrium path
double LoadAtDeflection(double w) {
    double L = std::sqrt(half_span * half_span + (rise - w) * (rise - w));
    return 2 * EA * (rise - w) * (1 / L - 1 / L0());
}

// Apex load scaled by the load factor; records the converged points of the path
class TrussLoad : public ChStaticArcLengthAnalysis::LoadCallback {
  public:
    TrussLoad(std::shared_ptr<ChNodeFEAxyz> apex) : m_apex(apex) {}

    virtual void OnLoadScaling(double load_factor) override { m_apex->SetForce(ChVector3d(0, -load_factor * P_ref, 0)); }

    virtual void OnStepConverged(double load_factor, int step, ChStaticArcLengthAnalysis* analysis) override {
        m_load_factors.push_back(load_factor);
        m_deflections.push_back(rise - m_apex->GetPos().y());
        m_lateral.push_back(m_apex->GetPos().x());
    }

    std::shared_ptr<ChNodeFEAxyz> m_apex;
    std::vector<double> m_load_factors;
    std::vector<double> m_deflections;
    std::vector<double> m_lateral;
};

}  // end namespace

TEST(ChStaticArcLengthAnalysis, snap_through_truss) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.Add(ground);

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto support_1 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(-half_span, 0, 0));
    auto support_2 = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(half_span, 0, 0));
    auto apex = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0, rise, 0));
    support_1->SetFixed(true);
    support_2->SetFixed(true);
    mesh->AddNode(support_1);
    mesh->AddNode(support_2);
    mesh->AddNode(apex);

    for (auto support : {support_1, support_2}) {
        auto bar = chrono_types::make_shared<ChElementBar>();
        bar->SetNodes(support, apex);
        bar->SetArea(1e-4);
        bar->SetYoungModulus(EA / 1e-4);
        bar->SetDensity(0);
        mesh->AddElement(bar);
    }

    // The apex moves in the plane of the truss: hold it in z (no stiffness out of the plane) and, by symmetry, in x
    auto guide = chrono_types::make_shared<ChLinkNodeFrameGeneric>(true, false, true);
    guide->Initialize(apex, ground);
    sys.Add(guide);

    auto load = chrono_types::make_shared<TrussLoad>(apex);

    ChStaticArcLengthAnalysis analysis;
    analysis.SetLoadCallback(load);
    analysis.SetFinalLoadFactor(5.0);
    analysis.SetInitialLoadFactorIncrement(0.5);
    analysis.SetArcLengthBounds(1e-4, 2);  // apex steps of at most about 5 mm, to sample the limit points closely
    analysis.SetMaxSteps(200);
    analysis.SetResidualTolerance(1e-6);
    sys.DoStaticAnalysis(analysis);

    // Limit load: L^3 = a^2 L0
    double L_lim = std::cbrt(half_span * half_span * L0());
    double w_lim = rise - std::sqrt(L_lim * L_lim - half_span * half_span);
    double lambda_lim = LoadAtDeflection(w_lim) / P_ref;  // 3.8109

    ASSERT_TRUE(analysis.IsFinalLoadFactorReached());
    EXPECT_DOUBLE_EQ(analysis.GetLoadFactor(), 5.0);
    ASSERT_GE(load->m_load_factors.size(), 10);

    double lambda_max = -1e30;
    double lambda_min = 1e30;
    for (size_t i = 0; i < load->m_load_factors.size(); i++) {
        double lambda = load->m_load_factors[i];
        double w = load->m_deflections[i];
        // every converged point lies on the analytic path
        EXPECT_NEAR(lambda * P_ref, LoadAtDeflection(w), 1e-5) << "point " << i << ", w = " << w;
        EXPECT_NEAR(load->m_lateral[i], 0.0, 1e-12);
        // the deflection grows monotonically along the path (it passes the limit points)
        if (i > 0)
            EXPECT_GT(w, load->m_deflections[i - 1]) << "point " << i;
        if (w < 2 * rise) {
            lambda_max = std::max(lambda_max, lambda);
            lambda_min = std::min(lambda_min, lambda);
        }
    }

    // The path passed the limit point and the unstable branch (negative loads) before the inverted truss
    EXPECT_LE(lambda_max, lambda_lim * (1 + 1e-9));
    EXPECT_GT(lambda_max, 0.98 * lambda_lim);
    EXPECT_LT(lambda_min, -0.98 * lambda_lim);
    EXPECT_GT(load->m_deflections.back(), 2 * rise);
    EXPECT_NEAR(load->m_load_factors.back() * P_ref, LoadAtDeflection(load->m_deflections.back()), 1e-5);
}
