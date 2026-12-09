// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All right reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Test of the default contact force of ChTrackCustomContact (used for idler, road-wheel and ground contacts with
// track shoes when a derived class overrides these contacts without providing its own force calculation):
// - static overlap: Hertz normal force F = 4/3 E* sqrt(R) delta^(3/2), with the effective modulus
//   1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2 (K.L. Johnson, Contact Mechanics, Cambridge University Press, 1985, Sec. 4.2)
// - approaching bodies: viscous normal damping of Tsuji et al. (Powder Technology 71, 1992, 239-250),
//   F = kn delta + 2 sqrt(5/6) |beta| sqrt(Sn m*) vn_approach, beta = ln(e) / sqrt(ln(e)^2 + pi^2), Sn = 2 E* sqrt(R delta)
// - sliding: tangential force opposite to the sliding velocity, limited to mu Fn (Coulomb)
// - separated shapes or separating bodies with a net tensile force: no force
//
// =============================================================================

#include <cmath>

#include "gtest/gtest.h"

#include "chrono/collision/ChCollisionShapeSphere.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChContactMaterialNSC.h"
#include "chrono/physics/ChContactMaterialSMC.h"

#include "chrono_vehicle/tracked_vehicle/ChTrackContactManager.h"

using namespace chrono;
using namespace chrono::vehicle;

// Access to the default contact force calculation.
class TestTrackContact : public ChTrackCustomContact {
  public:
    using ChTrackCustomContact::ComputeDefaultContactForce;
};

class TrackContactHertz : public ::testing::Test {
  protected:
    TrackContactHertz() {
        // Steel wheel on a rubber-padded shoe
        matA = chrono_types::make_shared<ChContactMaterialSMC>();
        matA->SetYoungModulus(2.0e11f);
        matA->SetPoissonRatio(0.3f);
        matA->SetFriction(0.8f);
        matA->SetRestitution(0.5f);
        matB = chrono_types::make_shared<ChContactMaterialSMC>();
        matB->SetYoungModulus(1.0e8f);
        matB->SetPoissonRatio(0.45f);
        matB->SetFriction(0.6f);
        matB->SetRestitution(0.3f);
        shapeA = chrono_types::make_shared<ChCollisionShapeSphere>(matA, 0.3);
        shapeB = chrono_types::make_shared<ChCollisionShapeSphere>(matB, 0.1);

        bodyA.SetMass(200);
        bodyB.SetMass(20);
        bodyA.SetPos(ChVector3d(0, 0, 0));
        bodyB.SetPos(ChVector3d(0, 0, 0.5));

        // Contact along the Z axis, normal from A to B
        cinfo.shapeA = shapeA.get();
        cinfo.shapeB = shapeB.get();
        cinfo.vN = ChVector3d(0, 0, 1);
        cinfo.vpA = ChVector3d(0, 0, 0.3);
        cinfo.vpB = ChVector3d(0, 0, 0.3 - delta);
        cinfo.distance = -delta;
        cinfo.eff_radius = R;
    }

    // Effective modulus and Hertz normal force for the current materials
    double Estar() const {
        double E1 = matA->GetYoungModulus(), nu1 = matA->GetPoissonRatio();
        double E2 = matB->GetYoungModulus(), nu2 = matB->GetPoissonRatio();
        return 1 / ((1 - nu1 * nu1) / E1 + (1 - nu2 * nu2) / E2);
    }
    double HertzForce() const { return (4.0 / 3.0) * Estar() * std::sqrt(R) * std::pow(delta, 1.5); }

    const double delta = 1e-3;  // overlap
    const double R = 0.075;     // effective radius (0.3 * 0.1 / (0.3 + 0.1))
    std::shared_ptr<ChContactMaterialSMC> matA;
    std::shared_ptr<ChContactMaterialSMC> matB;
    std::shared_ptr<ChCollisionShapeSphere> shapeA;
    std::shared_ptr<ChCollisionShapeSphere> shapeB;
    ChBody bodyA;
    ChBody bodyB;
    ChCollisionInfo cinfo;
};

TEST_F(TrackContactHertz, static_overlap) {
    ChVector3d F = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);
    double Fh = HertzForce();
    EXPECT_NEAR(F.z(), Fh, 1e-10 * Fh);
    EXPECT_NEAR(F.x(), 0, 1e-10 * Fh);
    EXPECT_NEAR(F.y(), 0, 1e-10 * Fh);

    // Hertz scaling: doubling the overlap multiplies the force by 2^(3/2)
    cinfo.distance = -2 * delta;
    ChVector3d F2 = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);
    EXPECT_NEAR(F2.z() / F.z(), std::pow(2.0, 1.5), 1e-10);
}

TEST_F(TrackContactHertz, normal_damping) {
    // B approaches A with speed v (relative normal velocity -v)
    const double v = 0.2;
    bodyB.SetPosDt(ChVector3d(0, 0, -v));
    ChVector3d F = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);

    double e = std::min(matA->GetRestitution(), matB->GetRestitution());
    double beta = std::log(e) / std::sqrt(std::log(e) * std::log(e) + CH_PI * CH_PI);
    double m_eff = 200.0 * 20.0 / 220.0;
    double Sn = 2 * Estar() * std::sqrt(R * delta);
    double damping = 2 * std::sqrt(5.0 / 6.0) * std::abs(beta) * std::sqrt(Sn * m_eff) * v;
    double expected = HertzForce() + damping;
    EXPECT_NEAR(F.z(), expected, 1e-10 * expected);
    EXPECT_GT(damping, 0.05 * HertzForce());  // the damping term is significant in this check

    // Fixed body A: the effective mass is that of B
    bodyA.SetFixed(true);
    F = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);
    damping = 2 * std::sqrt(5.0 / 6.0) * std::abs(beta) * std::sqrt(Sn * 20.0) * v;
    EXPECT_NEAR(F.z(), HertzForce() + damping, 1e-10 * (HertzForce() + damping));
}

TEST_F(TrackContactHertz, coulomb_limit) {
    // B slides along +X at 1 m/s: the tangential force opposes the sliding and is limited to mu Fn
    bodyB.SetPosDt(ChVector3d(1, 0, 0));
    ChVector3d F = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);
    double mu = std::min(matA->GetStaticFriction(), matB->GetStaticFriction());
    double Fh = HertzForce();
    EXPECT_NEAR(F.z(), Fh, 1e-10 * Fh);
    EXPECT_NEAR(F.x(), -mu * Fh, 1e-10 * Fh);
    EXPECT_NEAR(F.y(), 0, 1e-10 * Fh);
}

TEST_F(TrackContactHertz, no_force) {
    // Separated shapes
    cinfo.distance = 1e-4;
    EXPECT_EQ(TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB), VNULL);

    // Overlapping, but separating fast enough that the damped normal force would be tensile
    cinfo.distance = -delta;
    bodyB.SetPosDt(ChVector3d(0, 0, 100));
    EXPECT_EQ(TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB), VNULL);
}

TEST_F(TrackContactHertz, nsc_materials) {
    // NSC materials have no elastic properties: the default SMC modulus and Poisson ratio are used, with the friction
    // coefficient of the NSC materials
    auto nscA = chrono_types::make_shared<ChContactMaterialNSC>();
    auto nscB = chrono_types::make_shared<ChContactMaterialNSC>();
    nscA->SetFriction(0.3f);
    nscB->SetFriction(0.5f);
    auto sA = chrono_types::make_shared<ChCollisionShapeSphere>(nscA, 0.3);
    auto sB = chrono_types::make_shared<ChCollisionShapeSphere>(nscB, 0.1);
    cinfo.shapeA = sA.get();
    cinfo.shapeB = sB.get();

    ChContactMaterialSMC def;
    double E = def.GetYoungModulus(), nu = def.GetPoissonRatio();
    double Estar = 1 / (2 * (1 - nu * nu) / E);
    double Fh = (4.0 / 3.0) * Estar * std::sqrt(R) * std::pow(delta, 1.5);

    bodyB.SetPosDt(ChVector3d(0, 1, 0));
    ChVector3d F = TestTrackContact::ComputeDefaultContactForce(cinfo, bodyA, bodyB);
    EXPECT_NEAR(F.z(), Fh, 1e-10 * Fh);
    EXPECT_NEAR(F.y(), -0.3 * Fh, 1e-6 * Fh);
}
