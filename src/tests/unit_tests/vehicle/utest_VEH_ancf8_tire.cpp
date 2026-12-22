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
// Unit test for 8-node ANCF shell tire mesh topology and linear-system
// solvability.
//
// ChANCFTire::CreateMeshANCF8 must not add the unused interior center nodes of
// each 8-node serendipity element (odd circumferential index and odd width
// index). Previously those zero-mass, zero-stiffness nodes were added to the
// mesh without any element or constraint attached, making the assembled system
// matrix singular.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <string>
#include <unordered_set>

#include "gtest/gtest.h"

#include "chrono/fea/ChElementShellANCF_3833.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono_vehicle/ChVehicleDataPath.h"
#include "chrono_vehicle/wheeled_vehicle/ChSpindle.h"
#include "chrono_vehicle/wheeled_vehicle/tire/ANCFTire.h"
#include "chrono_vehicle/wheeled_vehicle/wheel/Wheel.h"

using namespace chrono;
using namespace chrono::fea;
using namespace chrono::vehicle;

namespace {

struct Ancf8Spec {
    const char* tire_json;
    int div_circ;
    int div_width;
    double rim_radius;
};

void CheckAncf8Mesh(const Ancf8Spec& spec, bool take_step) {
    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -9.81));
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    sys.SetSolverType(ChSolver::Type::SPARSE_LU);

    auto spindle = chrono_types::make_shared<ChSpindle>();
    spindle->SetMass(15.0);
    spindle->SetInertiaXX(ChVector3d(1.0, 1.0, 1.0));
    spindle->SetPos(ChVector3d(0, 0, 1.0));
    spindle->SetFixed(true);
    sys.AddBody(spindle);

    auto wheel = chrono_types::make_shared<Wheel>(GetVehicleDataFile("hmmwv/wheel/HMMWV_Wheel.json"));
    wheel->Initialize(nullptr, spindle, LEFT);

    auto tire = chrono_types::make_shared<ANCFTire>(GetVehicleDataFile(spec.tire_json));
    tire->EnableContact(false);
    tire->EnablePressure(false);
    tire->EnableRimConnection(true);
    wheel->SetTire(tire);
    std::static_pointer_cast<ChTire>(tire)->Initialize(wheel);

    auto mesh = tire->GetMesh();
    ASSERT_TRUE(mesh);

    const unsigned int expected_nodes = static_cast<unsigned int>(spec.div_circ * (3 * spec.div_width + 2));
    const unsigned int expected_elems = static_cast<unsigned int>(spec.div_circ * spec.div_width);
    EXPECT_EQ(mesh->GetNumNodes(), expected_nodes);
    EXPECT_EQ(mesh->GetNumElements(), expected_elems);

    // Every mesh node must belong to at least one 8-node shell element (no orphaned zero-mass DOFs).
    std::unordered_set<ChNodeFEAbase*> referenced;
    for (const auto& elem_base : mesh->GetElements()) {
        auto elem = std::dynamic_pointer_cast<ChElementShellANCF_3833>(elem_base);
        ASSERT_TRUE(elem);
        for (unsigned int k = 0; k < elem->GetNumNodes(); ++k) {
            referenced.insert(elem->GetNode(k).get());
        }
    }
    EXPECT_EQ(referenced.size(), mesh->GetNumNodes());

    // All bead nodes (4 per circumferential division) must be unique and lie on the rim circle.
    auto rim_nodes = tire->GetConnectedNodes();
    EXPECT_EQ(rim_nodes.size(), static_cast<size_t>(4 * spec.div_circ));
    std::unordered_set<ChNodeFEAbase*> unique_rim;
    for (const auto& n : rim_nodes) {
        ASSERT_TRUE(n);
        unique_rim.insert(n.get());
        auto xyz = std::dynamic_pointer_cast<ChNodeFEAxyz>(n);
        ASSERT_TRUE(xyz);
        const ChVector3d rel = xyz->GetPos() - spindle->GetPos();
        const double r = std::hypot(rel.x(), rel.z());
        EXPECT_NEAR(r, spec.rim_radius, 1e-6);
    }
    EXPECT_EQ(unique_rim.size(), rim_nodes.size());

    if (take_step) {
        const double dt = 5e-4;
        ASSERT_NO_THROW(sys.DoStepDynamics(dt));
        double free_vz_sum = 0.0;
        int free_count = 0;
        for (const auto& n : mesh->GetNodes()) {
            auto xyz = std::dynamic_pointer_cast<ChNodeFEAxyz>(n);
            ASSERT_TRUE(xyz);
            EXPECT_TRUE(std::isfinite(xyz->GetPos().x()));
            EXPECT_TRUE(std::isfinite(xyz->GetPos().y()));
            EXPECT_TRUE(std::isfinite(xyz->GetPos().z()));
            EXPECT_TRUE(std::isfinite(xyz->GetPosDt().Length()));
            if (unique_rim.count(n.get()) == 0) {
                free_vz_sum += xyz->GetPosDt().z();
                ++free_count;
            } else {
                const ChVector3d rel = xyz->GetPos() - spindle->GetPos();
                EXPECT_NEAR(std::hypot(rel.x(), rel.z()), spec.rim_radius, 1e-6);
            }
        }
        // Starting stress-free under gravity -g*z, the unrestrained nodes must accelerate downward.
        // With structural Kelvin-Voigt damping alpha = 0.15 and dt = 5e-4 s on the clamped orthotropic carcass
        // (E up to 6.9 GPa, bending frequencies ~470-580 rad/s), 1 / (1 + alpha*dt*w^2 + dt^2*w^2) attenuates
        // the single-step implicit Euler response to ~4-6% of free fall (-g*dt).
        ASSERT_GT(free_count, 0);
        const double mean_vz = free_vz_sum / free_count;
        EXPECT_LT(mean_vz, -0.01 * 9.81 * dt);
        EXPECT_GT(mean_vz, -9.81 * dt);
    }
}

}  // namespace

TEST(ANCFTire8, PolarisLumpedTopologyAndStep) {
    CheckAncf8Mesh({"Polaris/Polaris_ANCF8Tire_Lumped.json", 20, 8, 0.13}, true);
}

TEST(ANCFTire8, HMMWVTopology) {
    CheckAncf8Mesh({"hmmwv/tire/HMMWV_ANCF8Tire.json", 40, 12, 0.2683}, false);
    CheckAncf8Mesh({"hmmwv/tire/HMMWV_ANCF8Tire_Lumped.json", 40, 12, 0.2683}, false);
}
