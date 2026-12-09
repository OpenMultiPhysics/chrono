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
// Default settings of the Drucker-Prager plasticity in ChElementHexaANCF_3813_9.
//
// A unit cube element is given the homogeneous, isochoric stretch F = diag(lambda, 1/lambda, 1). The trial Hencky
// strain is eps = (ln lambda, -ln lambda, 0), with zero pressure and sqrt(J2) = 2 G ln lambda. With perfect plasticity
// (H = 0), the Drucker-Prager return mapping onto the smooth cone
//   f = sqrt(J2) + eta p - xi sigma_y = 0,   eta = tan(phi) / sqrt(3), eta_bar = tan(psi) / sqrt(3)
// is linear in the plastic multiplier:
//   dgamma = (2 G ln lambda - xi sigma_y) / (G + K eta eta_bar)
// and the Kirchhoff stress along the stretch is
//   tau_xx = 2 G ln lambda - (G + K eta_bar) dgamma.
// The resultant of the generalized internal forces on the four nodes of the face x = +1/2 is -tau_xx * b * c / lambda.
//
// The element is used with the default return-mapping settings (no call to SetDPIterationNo or SetDPYieldTol) and
// must give the closed-form stress, the same forces as an element with explicitly set 50 iterations and 1e-8
// tolerance, and forces different from the elastic ones. The Drucker-Prager-Cap formulation without a hardening table
// must throw instead of reading outside the table.
//
// =============================================================================

#include <cmath>
#include <stdexcept>

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAcurv.h"
#include "chrono/fea/ChElementHexaANCF_3813_9.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

const double E = 2.6e4;        // Young's modulus
const double nu = 0.3;         // Poisson's ratio
const double sigma_y = 100.0;  // yield stress (cohesion)
const double phi = 20.0;       // friction angle [deg]
const double psi = 20.0;       // dilatancy angle [deg]
const double lambda = 1.01;    // stretch along x

// Unit cube element in a mesh of its own. The element is initialized in the reference configuration, then its corner
// nodes are moved to the stretched configuration.
class Brick9Fixture {
  public:
    Brick9Fixture() {
        mesh = chrono_types::make_shared<ChMesh>();
        sys.Add(mesh);

        // Corner nodes in the order of the element shape functions
        const double sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1};
        const double sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
        const double sz[8] = {-1, -1, -1, -1, 1, 1, 1, 1};
        for (int i = 0; i < 8; i++) {
            nodes[i] = chrono_types::make_shared<ChNodeFEAxyz>(ChVector3d(0.5 * sx[i], 0.5 * sy[i], 0.5 * sz[i]));
            mesh->AddNode(nodes[i]);
        }
        auto nodeC = chrono_types::make_shared<ChNodeFEAcurv>(VNULL, VNULL, VNULL);
        mesh->AddNode(nodeC);

        element = chrono_types::make_shared<ChElementHexaANCF_3813_9>();
        element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7], nodeC);
        element->SetDimensions(ChVector3d(1, 1, 1));
        element->SetMaterial(chrono_types::make_shared<ChContinuumElastic>(E, nu, 1000.0));
        element->SetStrainFormulation(ChElementHexaANCF_3813_9::StrainFormulation::Hencky);
        mesh->AddElement(element);
    }

    void SetDruckerPrager() {
        element->SetPlasticity(true);
        element->SetPlasticityFormulation(ChElementHexaANCF_3813_9::PlasticityFormulation::DruckerPrager);
        element->SetYieldStress(sigma_y);
        element->SetHardeningSlope(0.0);
        element->SetFriction(phi);
        element->SetDilatancy(psi);
        element->SetDPType(3);
    }

    // Initialize, stretch the element and return its generalized internal forces
    ChVectorDynamic<> StretchedForces() {
        sys.Update(UpdateFlags::UPDATE_ALL & ~UpdateFlags::VISUAL_ASSETS);
        for (int i = 0; i < 8; i++) {
            ChVector3d pos = nodes[i]->GetPos();
            nodes[i]->SetPos(ChVector3d(lambda * pos.x(), pos.y() / lambda, pos.z()));
        }
        ChVectorDynamic<> Fi(33);
        static_cast<ChElementBase&>(*element).ComputeInternalForces(Fi);
        return Fi;
    }

    ChSystemSMC sys;
    std::shared_ptr<ChMesh> mesh;
    std::shared_ptr<ChNodeFEAxyz> nodes[8];
    std::shared_ptr<ChElementHexaANCF_3813_9> element;
};

// Sum of the x components of the internal forces on the nodes of the face x = +1/2
static double FaceForceX(const ChVectorDynamic<>& Fi) {
    const int face_nodes[4] = {1, 2, 5, 6};
    double fx = 0;
    for (int i : face_nodes)
        fx += Fi(3 * i);
    return fx;
}

TEST(ChElementHexaANCF_3813_9, DruckerPragerDefaultSettings) {
    const double G = E / (2 * (1 + nu));
    const double K = E / (3 * (1 - 2 * nu));
    const double eta = std::tan(phi * CH_DEG_TO_RAD) / std::sqrt(3.0);
    const double eta_bar = std::tan(psi * CH_DEG_TO_RAD) / std::sqrt(3.0);
    const double xi = 1 / std::sqrt(3.0);  // shear match (DP type 3)

    const double sqrtJ2_trial = 2 * G * std::log(lambda);
    ASSERT_GT(sqrtJ2_trial, xi * sigma_y);  // the trial state is outside the yield surface
    const double dgamma = (sqrtJ2_trial - xi * sigma_y) / (G + K * eta * eta_bar);
    ASSERT_GT(sqrtJ2_trial - G * dgamma, 0.0);  // return onto the smooth part of the cone
    const double tau_xx_elastic = sqrtJ2_trial;
    const double tau_xx_plastic = sqrtJ2_trial - (G + K * eta_bar) * dgamma;

    // Elastic reference
    Brick9Fixture elastic;
    double fx_elastic = FaceForceX(elastic.StretchedForces());
    EXPECT_NEAR(fx_elastic, -tau_xx_elastic / lambda, 1e-6 * tau_xx_elastic);

    // Drucker-Prager with the default return-mapping settings
    Brick9Fixture dp_default;
    dp_default.SetDruckerPrager();
    EXPECT_EQ(dp_default.element->GetDPIterationNo(), 50);
    EXPECT_EQ(dp_default.element->GetDPYieldTol(), 1e-8);
    ChVectorDynamic<> Fi_default = dp_default.StretchedForces();
    double fx_default = FaceForceX(Fi_default);
    EXPECT_NEAR(fx_default, -tau_xx_plastic / lambda, 1e-6 * tau_xx_elastic);
    EXPECT_GT(std::abs(fx_default - fx_elastic), 0.5 * (tau_xx_elastic - tau_xx_plastic) / lambda);

    // Drucker-Prager with the same settings given explicitly
    Brick9Fixture dp_explicit;
    dp_explicit.SetDruckerPrager();
    dp_explicit.element->SetDPIterationNo(50);
    dp_explicit.element->SetDPYieldTol(1e-8);
    ChVectorDynamic<> Fi_explicit = dp_explicit.StretchedForces();
    EXPECT_EQ((Fi_default - Fi_explicit).cwiseAbs().maxCoeff(), 0.0);
}

TEST(ChElementHexaANCF_3813_9, DruckerPragerCapWithoutTable) {
    Brick9Fixture cap;
    cap.SetDruckerPrager();
    cap.element->SetPlasticityFormulation(ChElementHexaANCF_3813_9::PlasticityFormulation::DruckerPrager_Cap);
    cap.element->SetDPCapBeta(1.0);
    EXPECT_THROW(cap.StretchedForces(), std::invalid_argument);
}
