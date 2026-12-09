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
// Unit tests for peridynamics nodes and bonds:
// - ChPeridynamics with a fixed and a free node: accelerations are scattered to, the lumped mass is loaded for, and
//   contact forces are applied to the free node only. The fixed node is added first, so that it shares the state
//   offset of the free node.
// - ChNodePeri::GetCollisionModelFrame returns a frame with a unit quaternion.
// - ChNodePeri::SetCollisionRadius and SetHorizonRadius update the radius of the collision sphere, the safe margin
//   and the envelope (h/2 - r, at least 0) of the node collision model, and the sphere of its Bullet implementation,
//   whose bounding box has half size r + envelope.
// - ChMatterPeriSpringsBreakable applies the spring force k * (l - l0) (a force, as ChMatterPeriSprings, not a force
//   density), keeps the forces of the other bonds when a bond breaks, and removes the broken bond.
// - ChMatterPeriLinearElastic and ChMatterPeriBBimplicit remove the broken bonds and keep the others.
// - ChMatterPeriLiquid (SPH): two particles of different mass. Density with self contribution
//   rho_i = m_i W(0) + m_j W(d), pressure p_i = k (rho_i - rho_0), volume V_i = m_i / rho_i, and equal and opposite
//   pair forces F_A = -V_A V_B (p_A + p_B)/2 grad_A W_spiky + mu V_A V_B (v_B - v_A) lap W_visc (forces, not
//   force densities).
//
// =============================================================================

#include <cmath>
#include <memory>

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/collision/ChCollisionShapeSphere.h"

#include "chrono_peridynamics/ChPeridynamics.h"
#include "chrono_peridynamics/ChMatterPeriSprings.h"
#include "chrono_peridynamics/ChMatterPeriLinearElastic.h"
#include "chrono_peridynamics/ChMatterPeriBBimplicit.h"
#include "chrono_peridynamics/ChMatterPeriLiquid.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::peridynamics;

static std::shared_ptr<ChNodePeri> MakeNode(const ChVector3d& pos, double mass, double horizon) {
    auto node = chrono_types::make_shared<ChNodePeri>();
    node->SetX0(pos);
    node->SetPos(pos);
    node->SetMass(mass);
    node->h_rad = horizon;
    return node;
}

static void ExpectVector(const ChVector3d& actual, const ChVector3d& expected, double tol) {
    EXPECT_NEAR(actual.x(), expected.x(), tol);
    EXPECT_NEAR(actual.y(), expected.y(), tol);
    EXPECT_NEAR(actual.z(), expected.z(), tol);
}

TEST(PERI_nodes_and_bonds, fixed_node) {
    ChSystemSMC sys;
    auto peri = chrono_types::make_shared<ChPeridynamics>();
    sys.Add(peri);

    auto n0 = MakeNode(ChVector3d(0, 0, 0), 2.0, 0.1);
    auto n1 = MakeNode(ChVector3d(0.01, 0, 0), 5.0, 0.1);
    n0->SetFixed(true);
    peri->AddNode(n0);
    peri->AddNode(n1);

    sys.Setup();
    const unsigned int n = sys.GetNumCoordsVelLevel();
    ASSERT_EQ(n, 3);
    const unsigned int off = peri->GetOffset_w();
    ASSERT_EQ(n1->NodeGetOffsetVelLevel(), off);

    // Accelerations: only the free node takes its block of the state vector
    ChStateDelta a(n, nullptr);
    a.setZero(n, nullptr);
    a.segment(off, 3) = ChVector3d(1, 2, 3).eigen();
    peri->IntStateScatterAcceleration(off, a);
    ExpectVector(n1->GetPosDt2(), ChVector3d(1, 2, 3), 0);
    ExpectVector(n0->GetPosDt2(), VNULL, 0);

    // Lumped mass: the mass of the free node
    ChVectorDynamic<> Md(n);
    Md.setZero();
    double err = 0;
    peri->IntLoadLumpedMass_Md(off, Md, err, 1.0);
    for (unsigned int i = 0; i < n; i++)
        EXPECT_DOUBLE_EQ(Md(i), 5.0);

    // Contact forces: nothing for the fixed node, F for the free node
    const ChVector3d F(1, -2, 3);
    const int padding = 6;
    ChVectorDynamic<> R(n + padding);
    R.setZero();
    n0->ContactForceLoadResidual_F(F, VNULL, n0->GetPos(), R);
    EXPECT_DOUBLE_EQ(R.norm(), 0.0);
    n1->ContactForceLoadResidual_F(F, VNULL, n1->GetPos(), R);
    for (int i = 0; i < R.size(); i++)
        EXPECT_DOUBLE_EQ(R(i), (i >= (int)off && i < (int)off + 3) ? F[i - off] : 0.0) << "row " << i;
}

TEST(PERI_nodes_and_bonds, collision_model_frame) {
    auto node = MakeNode(ChVector3d(1, 2, 3), 1.0, 0.1);
    ChFrame<> frame = node->GetCollisionModelFrame();
    ExpectVector(frame.GetPos(), ChVector3d(1, 2, 3), 0);
    EXPECT_DOUBLE_EQ(frame.GetRot().e0(), 1.0);
    EXPECT_DOUBLE_EQ(frame.GetRot().e1(), 0.0);
    EXPECT_DOUBLE_EQ(frame.GetRot().e2(), 0.0);
    EXPECT_DOUBLE_EQ(frame.GetRot().e3(), 0.0);
}

TEST(PERI_nodes_and_bonds, collision_radius) {
    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);

    // Node with a sphere collision shape (as created for boundary nodes), bound to the Bullet collision system
    const ChVector3d pos(0.1, 0.2, 0.3);
    const double r0 = 0.005;
    auto node = MakeNode(pos, 1.0, 0.04);
    node->coll_rad = r0;
    auto mat = chrono_types::make_shared<ChContactMaterialSMC>();
    node->AddCollisionShape(chrono_types::make_shared<ChCollisionShapeSphere>(mat, r0));
    auto model = node->GetCollisionModel();
    ASSERT_TRUE(model);
    sys.GetCollisionSystem()->Add(model);
    ASSERT_TRUE(model->HasImplementation());

    auto sphere = std::dynamic_pointer_cast<ChCollisionShapeSphere>(model->GetShapeInstance(0).shape);
    ASSERT_TRUE(sphere);

    // Bounding box half size of the Bullet sphere: radius + envelope (single precision in Bullet)
    auto half_size = [&]() { return model->GetBoundingBox(false).Size() / 2; };
    const double tol = 1e-6;

    // Larger collision radius, horizon h = 0.04: envelope h/2 - r = 0.012
    const double r1 = 0.008;
    node->SetCollisionRadius(r1);
    EXPECT_DOUBLE_EQ(node->GetCollisionRadius(), r1);
    EXPECT_DOUBLE_EQ(sphere->GetRadius(), r1);
    EXPECT_NEAR(model->GetSafeMargin(), r1, tol);
    EXPECT_NEAR(model->GetEnvelope(), 0.04 / 2 - r1, tol);
    ExpectVector(half_size(), ChVector3d(0.04 / 2), tol);

    // Smaller horizon h = 0.01: h/2 < r, so the envelope is 0 and the box is the sphere itself
    node->SetHorizonRadius(0.01);
    EXPECT_DOUBLE_EQ(node->GetHorizonRadius(), 0.01);
    EXPECT_DOUBLE_EQ(sphere->GetRadius(), r1);
    EXPECT_NEAR(model->GetSafeMargin(), r1, tol);
    EXPECT_NEAR(model->GetEnvelope(), 0.0, tol);
    ExpectVector(half_size(), ChVector3d(r1), tol);
}

TEST(PERI_nodes_and_bonds, springs_breakable) {
    // Nodes C - A - B on the x axis, spacing L. Bond A-B is stretched by 5% (below max_stretch), bond A-C by 20%
    // (above max_stretch, so it breaks).
    const double L = 0.01;
    const double k = 100;
    auto A = MakeNode(ChVector3d(0, 0, 0), 1.0, 3 * L);
    auto B = MakeNode(ChVector3d(L, 0, 0), 1.0, 3 * L);
    auto C = MakeNode(ChVector3d(-L, 0, 0), 1.0, 3 * L);

    auto matter = chrono_types::make_shared<ChMatterPeriSpringsBreakable>();
    matter->k = k;
    matter->r = 0;
    matter->max_stretch = 0.08;
    for (auto node : {A, B, C})
        matter->AddNode(node);
    ASSERT_TRUE(matter->AddProximity(A.get(), B.get()));
    ASSERT_TRUE(matter->AddProximity(A.get(), C.get()));
    ASSERT_EQ(matter->GetNbonds(), 2);

    B->SetPos(ChVector3d(1.05 * L, 0, 0));
    C->SetPos(ChVector3d(-1.20 * L, 0, 0));
    const double f_AB = k * 0.05 * L;  // pulls A and B together
    const double f_AC = k * 0.20 * L;  // pulls A and C together

    // Step in which A-C breaks: both bonds act (the broken bond for the last time), the node volumes do not enter
    matter->ComputeForcesReset();
    matter->ComputeForces();
    const double tol = 1e-12;
    ExpectVector(A->F_peridyn, ChVector3d(f_AB - f_AC, 0, 0), tol);
    ExpectVector(B->F_peridyn, ChVector3d(-f_AB, 0, 0), tol);
    ExpectVector(C->F_peridyn, ChVector3d(f_AC, 0, 0), tol);

    // Next evaluation: the broken bond is removed, the intact one still acts
    matter->ComputeForcesReset();
    matter->ComputeForces();
    EXPECT_EQ(matter->GetNbonds(), 1);
    ExpectVector(A->F_peridyn, ChVector3d(f_AB, 0, 0), tol);
    ExpectVector(B->F_peridyn, ChVector3d(-f_AB, 0, 0), tol);
    ExpectVector(C->F_peridyn, VNULL, tol);
}

TEST(PERI_nodes_and_bonds, linear_elastic_broken_bonds) {
    // Four nodes on a line, all bonded to each other, at rest. Two broken bonds must be removed.
    const double L = 0.01;
    std::vector<std::shared_ptr<ChNodePeri>> nodes;
    auto matter = chrono_types::make_shared<ChMatterPeriLinearElastic>();
    for (int i = 0; i < 4; i++) {
        nodes.push_back(MakeNode(ChVector3d(i * L, 0, 0), 1.0, 4 * L));
        matter->AddNode(nodes.back());
    }
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            ASSERT_TRUE(matter->AddProximity(nodes[i].get(), nodes[j].get()));
    ASSERT_EQ(matter->GetNbonds(), 6);

    int n_broken = 0;
    for (auto& bond : matter->GetMapOfBonds()) {
        if (n_broken < 2) {
            bond.second.broken = true;
            n_broken++;
        }
    }

    matter->ComputeForcesReset();
    matter->ComputeForces();
    EXPECT_EQ(matter->GetNbonds(), 4);
    for (auto& bond : matter->GetMapOfBonds())
        EXPECT_FALSE(bond.second.broken);
    for (auto& node : nodes)
        ExpectVector(node->F_peridyn, VNULL, 1e-12);
}

TEST(PERI_nodes_and_bonds, bb_implicit_broken_bonds) {
    // Four nodes on a line, all bonded to each other. Two broken bonds must be removed at setup.
    const double L = 0.01;
    std::vector<std::shared_ptr<ChNodePeri>> nodes;
    auto matter = chrono_types::make_shared<ChMatterPeriBBimplicit>();
    for (int i = 0; i < 4; i++) {
        nodes.push_back(MakeNode(ChVector3d(i * L, 0, 0), 1.0, 4 * L));
        matter->AddNode(nodes.back());
    }
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            ASSERT_TRUE(matter->AddProximity(nodes[i].get(), nodes[j].get()));
    ASSERT_EQ(matter->GetNbonds(), 6);

    int n_broken = 0;
    for (auto& bond : matter->GetMapOfBonds()) {
        if (n_broken < 2) {
            bond.second.state = ChMatterDataPerBondBBimplicit::bond_state::BROKEN;
            n_broken++;
        }
    }

    matter->Setup();
    EXPECT_EQ(matter->GetNbonds(), 4);
    EXPECT_EQ(matter->GetNumConstraints(), 4);
    for (auto& bond : matter->GetMapOfBonds())
        EXPECT_NE(bond.second.state, ChMatterDataPerBondBBimplicit::bond_state::BROKEN);
}

TEST(PERI_nodes_and_bonds, liquid_pair_forces) {
    const double h = 0.1;   // horizon
    const double d = 0.05;  // distance A-B, along x
    const double mA = 0.1, mB = 0.2;
    const double vA = 0.3, vB = -0.1;  // velocities along x
    const double k = 50, rho0 = 100, mu = 0.01;

    auto A = MakeNode(ChVector3d(0, 0, 0), mA, h);
    auto B = MakeNode(ChVector3d(d, 0, 0), mB, h);
    A->SetPosDt(ChVector3d(vA, 0, 0));
    B->SetPosDt(ChVector3d(vB, 0, 0));

    auto matter = chrono_types::make_shared<ChMatterPeriLiquid>();
    matter->pressure_stiffness = k;
    matter->density = rho0;
    matter->viscosity = mu;
    matter->AddNode(A);
    matter->AddNode(B);
    ASSERT_TRUE(matter->AddProximity(A.get(), B.get()));

    matter->ComputeForcesReset();
    matter->ComputeForces();

    // Kernels (poly6 for the density, spiky gradient for the pressure, viscosity laplacian)
    const double W0 = 315.0 / (64.0 * CH_PI * std::pow(h, 3));
    const double Wd = 315.0 / (64.0 * CH_PI * std::pow(h, 9)) * std::pow(h * h - d * d, 3);
    const double K = 45.0 / (CH_PI * std::pow(h, 6));
    const double gradA_W = K * (h - d) * (h - d);  // x component of grad_A W(|x_A - x_B|), B at +x
    const double lap_W = K * (h - d);

    const double rhoA = mA * W0 + mB * Wd;
    const double rhoB = mB * W0 + mA * Wd;
    const double VA = mA / rhoA, VB = mB / rhoB;
    const double p_avg = 0.5 * (k * (rhoA - rho0) + k * (rhoB - rho0));
    const double FA = -VA * VB * p_avg * gradA_W + mu * VA * VB * (vB - vA) * lap_W;

    EXPECT_NEAR(A->volume, VA, 1e-12 * VA);
    EXPECT_NEAR(B->volume, VB, 1e-12 * VB);
    const double tol = 1e-12 * std::abs(FA);
    ExpectVector(A->F_peridyn, ChVector3d(FA, 0, 0), tol);
    ExpectVector(B->F_peridyn, ChVector3d(-FA, 0, 0), tol);
}
