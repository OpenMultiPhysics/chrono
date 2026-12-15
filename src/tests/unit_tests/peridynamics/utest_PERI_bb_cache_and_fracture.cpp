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
// Unit tests for ChMatterPeriBB and ChMatterPeriBBimplicit contiguous bond caches:
// - Analytic Ganzenmueller PMB force density, incremental horizon volume
//   decrements when broken bonds are removed, and cache invalidation on
//   AddProximity() / copy construction.
// - Determinism and accuracy across single-threaded and OpenMP execution
//   when nbonds >= 256.
// - ChMatterPeriBBimplicit active -> fractured -> broken state transitions,
//   constraint injection/residual evaluation, and Setup() cleanup.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono_peridynamics/ChPeridynamics.h"
#include "chrono_peridynamics/ChMatterPeriBB.h"
#include "chrono_peridynamics/ChMatterPeriBBimplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::peridynamics;

namespace {

std::shared_ptr<ChNodePeri> MakePeriNode(const ChVector3d& pos, double mass, double volume, double horizon) {
    auto node = chrono_types::make_shared<ChNodePeri>();
    node->SetX0(pos);
    node->SetPos(pos);
    node->SetMass(mass);
    node->volume = volume;
    node->h_rad = horizon;
    node->is_requiring_bonds = true;
    return node;
}

}  // namespace

TEST(PERI_bb_cache, analytic_force_break_and_volume_decrement) {
    const double L = 0.1;
    const double V = 1e-3;
    const double K = 2.0e5;

    // Horizon 1.5*L connects A-B and A-C, leaving B and C unbonded:
    //   V_acc(A) = 3*V, V_acc(B) = 2*V, V_acc(C) = 2*V.
    auto A = MakePeriNode(ChVector3d(0.0, 0.0, 0.0), 1.0, V, 1.5 * L);
    auto B = MakePeriNode(ChVector3d(L, 0.0, 0.0), 1.0, V, 1.5 * L);
    auto C = MakePeriNode(ChVector3d(-L, 0.0, 0.0), 1.0, V, 1.5 * L);

    auto matter = chrono_types::make_shared<ChMatterPeriBB>();
    matter->k_bulk = K;
    matter->damping = 0.0;
    matter->max_stretch = 0.08;
    matter->AddNode(A);
    matter->AddNode(B);
    matter->AddNode(C);
    ASSERT_TRUE(matter->AddProximity(A.get(), B.get()));
    ASSERT_TRUE(matter->AddProximity(A.get(), C.get()));
    ASSERT_FALSE(matter->AddProximity(B.get(), C.get()));
    ASSERT_EQ(matter->GetNbonds(), 2u);

    // Step 1: A-B stretched by 5% (intact), A-C stretched by 20% (> max_stretch, breaks after contributing step 1 force)
    B->SetPos(ChVector3d(1.05 * L, 0.0, 0.0));
    C->SetPos(ChVector3d(-1.20 * L, 0.0, 0.0));

    const double c_step1 = 0.5 * (18.0 * K / (3.0 * V) + 18.0 * K / (2.0 * V));
    const double f_AB_1 = (c_step1 / L) * 0.05 * (V * V);
    const double f_AC_1 = (c_step1 / L) * 0.20 * (V * V);

    matter->ComputeForcesReset();
    matter->ComputeForces();
    EXPECT_NEAR(A->F_peridyn.x(), f_AB_1 - f_AC_1, 1e-10);
    EXPECT_NEAR(B->F_peridyn.x(), -f_AB_1, 1e-10);
    EXPECT_NEAR(C->F_peridyn.x(), f_AC_1, 1e-10);
    EXPECT_TRUE(A->is_boundary);
    EXPECT_TRUE(C->is_boundary);
    EXPECT_FALSE(B->is_boundary);

    // Step 2: A-C is erased and A/C horizon volumes decrement (V_acc(A) drops from 3*V to 2*V),
    // raising the effective Ganzenmueller pair stiffness on A-B to 9*K/V + 9*K/V = 18*K/(2*V).
    matter->ComputeForcesReset();
    matter->ComputeForces();
    EXPECT_EQ(matter->GetNbonds(), 1u);
    EXPECT_NEAR(A->vol_accumulator, 2.0 * V, 1e-15);
    EXPECT_NEAR(B->vol_accumulator, 2.0 * V, 1e-15);
    EXPECT_NEAR(C->vol_accumulator, 1.0 * V, 1e-15);

    const double c_step2 = 0.5 * (18.0 * K / (2.0 * V) + 18.0 * K / (2.0 * V));
    const double f_AB_2 = (c_step2 / L) * 0.05 * (V * V);
    EXPECT_NEAR(A->F_peridyn.x(), f_AB_2, 1e-10);
    EXPECT_NEAR(B->F_peridyn.x(), -f_AB_2, 1e-10);
    EXPECT_DOUBLE_EQ(C->F_peridyn.Length(), 0.0);

    // Verify copy construction invalidates and safely rebuilds an independent bond cache.
    ChMatterPeriBB copy_matter(*matter);
    EXPECT_EQ(copy_matter.GetNbonds(), 1u);
    A->is_requiring_bonds = true;
    auto D = MakePeriNode(ChVector3d(0.0, 0.5 * L, 0.0), 1.0, V, 1.5 * L);
    D->SetPos(ChVector3d(0.0, 0.52 * L, 0.0));
    copy_matter.AddNode(D);
    ASSERT_TRUE(copy_matter.AddProximity(A.get(), D.get()));
    copy_matter.ComputeForcesReset();
    copy_matter.ComputeForces();
    EXPECT_EQ(copy_matter.GetNbonds(), 2u);
    EXPECT_EQ(matter->GetNbonds(), 1u);
}

TEST(PERI_bb_cache, openmp_parallel_matches_single_thread_and_momentum_conservation) {
    const double L = 0.2;
    const double horizon = 1.6 * L;
    const double V = L * L * L;

    auto run_grid = [&](int nthreads) -> std::vector<ChVector3d> {
        ChSystemSMC sys;
        sys.SetNumThreads(nthreads, 0, 1);

        auto peri = chrono_types::make_shared<ChPeridynamics>();
        sys.Add(peri);

        auto matter = chrono_types::make_shared<ChMatterPeriBB>();
        matter->k_bulk = 1.5e6;
        matter->damping = 0.002;
        matter->max_stretch = 10.0;
        peri->AddMatter(matter);

        std::vector<std::shared_ptr<ChNodePeri>> nodes;
        for (int ix = 0; ix < 6; ++ix) {
            for (int iy = 0; iy < 6; ++iy) {
                for (int iz = 0; iz < 4; ++iz) {
                    ChVector3d x0(ix * L, iy * L, iz * L);
                    auto n = MakePeriNode(x0, 1.0, V, horizon);
                    peri->AddNode(n);
                    matter->AddNode(n);
                    nodes.push_back(n);
                }
            }
        }

        for (size_t i = 0; i < nodes.size(); ++i) {
            for (size_t j = i + 1; j < nodes.size(); ++j) {
                matter->AddProximity(nodes[i].get(), nodes[j].get());
            }
        }
        EXPECT_GT(matter->GetNbonds(), 500u);

        // Apply uniform uniaxial stretch + velocity gradient
        for (const auto& n : nodes) {
            const ChVector3d x0 = n->GetX0();
            n->SetPos(ChVector3d(1.01 * x0.x(), x0.y(), x0.z()));
            n->SetPosDt(ChVector3d(0.2 * x0.x(), -0.05 * x0.y(), 0.0));
        }

        matter->ComputeForcesReset();
        matter->ComputeForces();

        ChVector3d total_force = VNULL;
        std::vector<ChVector3d> forces;
        forces.reserve(nodes.size());
        for (const auto& n : nodes) {
            total_force += n->F_peridyn;
            forces.push_back(n->F_peridyn);
        }
        EXPECT_LT(total_force.Length(), 1e-8);
        return forces;
    };

    const auto f1 = run_grid(1);
    const auto f4 = run_grid(4);
    ASSERT_EQ(f1.size(), f4.size());
    for (size_t i = 0; i < f1.size(); ++i) {
        EXPECT_NEAR(f4[i].x(), f1[i].x(), 1e-10) << "node " << i;
        EXPECT_NEAR(f4[i].y(), f1[i].y(), 1e-10) << "node " << i;
        EXPECT_NEAR(f4[i].z(), f1[i].z(), 1e-10) << "node " << i;
    }
}

TEST(PERI_bb_cache, implicit_bb_fracture_break_and_descriptor) {
    const double L = 0.1;
    const double V = 1e-3;
    const double K = 3.0e5;

    auto A = MakePeriNode(ChVector3d(0.0, 0.0, 0.0), 1.0, V, 1.5 * L);
    auto B = MakePeriNode(ChVector3d(L, 0.0, 0.0), 1.0, V, 1.5 * L);
    auto C = MakePeriNode(ChVector3d(-L, 0.0, 0.0), 1.0, V, 1.5 * L);

    auto matter = chrono_types::make_shared<ChMatterPeriBBimplicit>();
    matter->k_bulk = K;
    matter->damping = 0.001;
    matter->max_stretch_fracture = 0.05;
    matter->max_stretch_break = 0.15;
    matter->AddNode(A);
    matter->AddNode(B);
    matter->AddNode(C);
    ASSERT_TRUE(matter->AddProximity(A.get(), B.get()));
    ASSERT_TRUE(matter->AddProximity(A.get(), C.get()));
    ASSERT_EQ(matter->GetNumConstraints(), 2u);

    // Step 1: A-B stays active (2% < 5%), A-C exceeds fracture (8% in (5%, 15%])
    B->SetPos(ChVector3d(1.02 * L, 0.0, 0.0));
    C->SetPos(ChVector3d(-1.08 * L, 0.0, 0.0));
    matter->ComputeForces();
    matter->Setup();
    EXPECT_EQ(matter->GetNbonds(), 2u);

    ChSystemDescriptor sysd;
    sysd.BeginInsertion();
    sysd.InsertVariables(&A->Variables());
    sysd.InsertVariables(&B->Variables());
    sysd.InsertVariables(&C->Variables());
    matter->InjectConstraints(sysd);
    sysd.EndInsertion();
    EXPECT_EQ(sysd.CountActiveConstraints(), 2u);

    // Step 2: A-C transitions to BROKEN (> 15%), then Setup() removes it and reduces horizon volume.
    C->SetPos(ChVector3d(-1.20 * L, 0.0, 0.0));
    matter->ComputeForces();
    EXPECT_TRUE(A->is_boundary);
    EXPECT_TRUE(C->is_boundary);
    matter->Setup();
    EXPECT_EQ(matter->GetNbonds(), 1u);
    EXPECT_EQ(matter->GetNumConstraints(), 1u);

    // Next step: remaining active bond A-B has V_acc(A) = 2*V, V_acc(B) = 2*V => Km = 18*K/(2*V)/L^2 * V^2 = 9*K*V/L^2.
    matter->ComputeForces();
    ChVectorDynamic<> Qc = ChVectorDynamic<>::Zero(1);
    const double h = 0.01;
    matter->IntLoadConstraint_C(0, Qc, 1.0 / h, 1.0, false, 0.0);
    EXPECT_NEAR(Qc(0), (0.02 * L) / (h + matter->damping), 1e-12);
}
