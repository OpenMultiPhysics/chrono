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
// Unit tests for OpenMP parallel bond-breakage and damage consistency in
// ChMatterPeriBB and ChMatterPeriBBimplicit:
//  - Verifies that when nbonds >= 256 and multiple threads break bonds
//    concurrently (exercising the atomic update on any_broken), the broken
//    bond count, boundary-node flags, horizon volume decrements, remaining
//    active bond counts, and nodal forces/positions match between 1 thread
//    and multiple OpenMP threads, and match the analytic stretch threshold.
//  - Verifies both ChMatterPeriBB (via ChSystem::SetNumThreads and standalone
//    ChOMP::SetNumThreads) and ChMatterPeriBBimplicit (FRACTURED and BROKEN
//    state transitions across ComputeForces() and Setup()).
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/utils/ChOpenMP.h"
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

struct ExplicitFractureSnapshot {
    unsigned int initial_bonds = 0;
    unsigned int marked_broken_step1 = 0;
    unsigned int remaining_bonds_step2 = 0;
    std::vector<bool> is_boundary;
    std::vector<double> vol_accum;
    std::vector<ChVector3d> forces_step1;
    std::vector<ChVector3d> forces_step2;
    std::vector<ChVector3d> final_pos;
};

struct ImplicitFractureSnapshot {
    unsigned int initial_bonds = 0;
    unsigned int active_after_compute = 0;
    unsigned int fractured_after_compute = 0;
    unsigned int broken_after_compute = 0;
    unsigned int remaining_bonds_after_setup = 0;
    unsigned int remaining_constraints_after_setup = 0;
    std::vector<bool> is_boundary;
    std::vector<double> vol_accum;
    ChVectorDynamic<> Qc;
};

// Piecewise-smooth axial displacement that breaks bonds near x = 2.5*L (creating an internal crack)
// while keeping the left and right halves intact so only a subset of threads experience breakage.
ChVector3d PrescribedStretchPosition(const ChVector3d& x0, double L) {
    const double crack_x = 2.5 * L;
    const double jump = (x0.x() > crack_x) ? 0.14 * L : 0.0;
    return ChVector3d(1.01 * x0.x() + jump, x0.y(), x0.z());
}

ExplicitFractureSnapshot RunExplicitFracture(int nthreads, bool use_system, unsigned int& out_expected_broken, unsigned int& out_expected_remaining) {
    const double L = 0.2;
    const double horizon = 1.6 * L;
    const double V = L * L * L;
    const double max_stretch = 0.06;

    ChSystemSMC sys;
    if (use_system)
        sys.SetNumThreads(nthreads, 1, 1);

    auto peri = chrono_types::make_shared<ChPeridynamics>();
    if (use_system)
        sys.Add(peri);

    auto matter = chrono_types::make_shared<ChMatterPeriBB>();
    matter->k_bulk = 1.5e6;
    matter->damping = 0.002;
    matter->max_stretch = max_stretch;
    if (use_system)
        peri->AddMatter(matter);

    std::vector<std::shared_ptr<ChNodePeri>> nodes;
    for (int ix = 0; ix < 6; ++ix) {
        for (int iy = 0; iy < 6; ++iy) {
            for (int iz = 0; iz < 4; ++iz) {
                const ChVector3d x0(ix * L, iy * L, iz * L);
                auto n = MakePeriNode(x0, 1.0, V, horizon);
                if (use_system)
                    peri->AddNode(n);
                matter->AddNode(n);
                nodes.push_back(n);
            }
        }
    }

    unsigned int analytic_broken = 0;
    unsigned int analytic_total = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (size_t j = i + 1; j < nodes.size(); ++j) {
            if (matter->AddProximity(nodes[i].get(), nodes[j].get())) {
                ++analytic_total;
                const double L0 = (nodes[j]->GetX0() - nodes[i]->GetX0()).Length();
                const double L1 = (PrescribedStretchPosition(nodes[j]->GetX0(), L) - PrescribedStretchPosition(nodes[i]->GetX0(), L)).Length();
                if ((L1 - L0) / L0 > max_stretch)
                    ++analytic_broken;
            }
        }
    }
    out_expected_broken = analytic_broken;
    out_expected_remaining = analytic_total - analytic_broken;

    for (const auto& n : nodes) {
        const ChVector3d x0 = n->GetX0();
        n->SetPos(PrescribedStretchPosition(x0, L));
        n->SetPosDt(ChVector3d(0.15 * x0.x(), -0.05 * x0.y(), 0.02 * x0.z()));
    }

    ExplicitFractureSnapshot snap;
    snap.initial_bonds = matter->GetNbonds();

    // Step 1: evaluate forces; bonds exceeding max_stretch are flagged broken and their endpoints marked is_boundary.
    matter->ComputeForcesReset();
    matter->ComputeForces();

    for (const auto& kv : matter->GetMapOfBonds()) {
        if (kv.second.broken)
            ++snap.marked_broken_step1;
    }
    snap.forces_step1.reserve(nodes.size());
    for (const auto& n : nodes)
        snap.forces_step1.push_back(n->F_peridyn);

    // Step 2: erase broken bonds from the cache, decrement vol_accumulator, and recompute forces on intact bonds.
    matter->ComputeForcesReset();
    matter->ComputeForces();

    snap.remaining_bonds_step2 = matter->GetNbonds();
    snap.is_boundary.reserve(nodes.size());
    snap.vol_accum.reserve(nodes.size());
    snap.forces_step2.reserve(nodes.size());
    for (const auto& n : nodes) {
        snap.is_boundary.push_back(n->is_boundary);
        snap.vol_accum.push_back(n->vol_accumulator);
        snap.forces_step2.push_back(n->F_peridyn);
    }

    if (use_system) {
        // Dynamic pull over several steps to verify integrated damage evolution.
        for (int ix = 0; ix < 6; ++ix) {
            for (int iy = 0; iy < 6; ++iy) {
                for (int iz = 0; iz < 4; ++iz) {
                    auto& n = nodes[(ix * 6 + iy) * 4 + iz];
                    if (ix == 0) {
                        n->SetFixed(true);
                        n->SetPosDt(VNULL);
                    } else if (ix == 5) {
                        n->SetFixed(true);
                        n->SetPosDt(ChVector3d(0.5, 0.0, 0.0));
                    }
                }
            }
        }
        for (int step = 0; step < 5; ++step)
            sys.DoStepDynamics(2e-4);

        snap.final_pos.reserve(nodes.size());
        for (const auto& n : nodes)
            snap.final_pos.push_back(n->GetPos());
    }

    return snap;
}

ImplicitFractureSnapshot RunImplicitFracture(int nthreads) {
    const double L = 0.2;
    const double horizon = 1.6 * L;
    const double V = L * L * L;

    ChSystemSMC sys;
    sys.SetNumThreads(nthreads, 1, 1);

    auto peri = chrono_types::make_shared<ChPeridynamics>();
    sys.Add(peri);

    auto matter = chrono_types::make_shared<ChMatterPeriBBimplicit>();
    matter->k_bulk = 1.5e6;
    matter->damping = 0.002;
    matter->max_stretch_fracture = 0.03;
    matter->max_stretch_break = 0.08;
    peri->AddMatter(matter);

    std::vector<std::shared_ptr<ChNodePeri>> nodes;
    for (int ix = 0; ix < 6; ++ix) {
        for (int iy = 0; iy < 6; ++iy) {
            for (int iz = 0; iz < 4; ++iz) {
                const ChVector3d x0(ix * L, iy * L, iz * L);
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

    // Apply two stretch zones: one crossing max_stretch_fracture (unilateral), another crossing max_stretch_break.
    for (const auto& n : nodes) {
        const ChVector3d x0 = n->GetX0();
        double shift = 0.0;
        if (x0.x() > 1.5 * L)
            shift += 0.05 * L;
        if (x0.x() > 3.5 * L)
            shift += 0.14 * L;
        n->SetPos(ChVector3d(1.01 * x0.x() + shift, x0.y(), x0.z()));
    }

    ImplicitFractureSnapshot snap;
    snap.initial_bonds = matter->GetNbonds();

    matter->ComputeForces();
    for (const auto& kv : matter->GetMapOfBonds()) {
        switch (kv.second.state) {
            case ChMatterDataPerBondBBimplicit::bond_state::ACTIVE:
                ++snap.active_after_compute;
                break;
            case ChMatterDataPerBondBBimplicit::bond_state::FRACTURED:
                ++snap.fractured_after_compute;
                break;
            case ChMatterDataPerBondBBimplicit::bond_state::BROKEN:
                ++snap.broken_after_compute;
                break;
        }
    }

    matter->Setup();
    snap.remaining_bonds_after_setup = matter->GetNbonds();
    snap.remaining_constraints_after_setup = matter->GetNumConstraints();

    for (const auto& n : nodes) {
        snap.is_boundary.push_back(n->is_boundary);
        snap.vol_accum.push_back(n->vol_accumulator);
    }

    // Evaluate constraint residual vector after Setup() removes broken bonds.
    matter->ComputeForces();
    const unsigned int ncons = matter->GetNumConstraints();
    snap.Qc = ChVectorDynamic<>::Zero(ncons);
    matter->IntLoadConstraint_C(0, snap.Qc, 1.0 / 0.01, 1.0, false, 0.0);
    return snap;
}

void ExpectExplicitSnapshotsMatch(const ExplicitFractureSnapshot& s1, const ExplicitFractureSnapshot& sn, bool check_pos) {
    EXPECT_EQ(s1.initial_bonds, sn.initial_bonds);
    EXPECT_EQ(s1.marked_broken_step1, sn.marked_broken_step1);
    EXPECT_EQ(s1.remaining_bonds_step2, sn.remaining_bonds_step2);

    ASSERT_EQ(s1.is_boundary.size(), sn.is_boundary.size());
    for (size_t i = 0; i < s1.is_boundary.size(); ++i) {
        EXPECT_EQ(s1.is_boundary[i], sn.is_boundary[i]) << "node " << i;
        EXPECT_NEAR(s1.vol_accum[i], sn.vol_accum[i], 1e-14) << "node " << i;
        EXPECT_NEAR(s1.forces_step1[i].x(), sn.forces_step1[i].x(), 1e-10) << "step1 node " << i;
        EXPECT_NEAR(s1.forces_step1[i].y(), sn.forces_step1[i].y(), 1e-10) << "step1 node " << i;
        EXPECT_NEAR(s1.forces_step1[i].z(), sn.forces_step1[i].z(), 1e-10) << "step1 node " << i;
        EXPECT_NEAR(s1.forces_step2[i].x(), sn.forces_step2[i].x(), 1e-10) << "step2 node " << i;
        EXPECT_NEAR(s1.forces_step2[i].y(), sn.forces_step2[i].y(), 1e-10) << "step2 node " << i;
        EXPECT_NEAR(s1.forces_step2[i].z(), sn.forces_step2[i].z(), 1e-10) << "step2 node " << i;
        if (check_pos) {
            EXPECT_NEAR(s1.final_pos[i].x(), sn.final_pos[i].x(), 1e-10) << "final node " << i;
            EXPECT_NEAR(s1.final_pos[i].y(), sn.final_pos[i].y(), 1e-10) << "final node " << i;
            EXPECT_NEAR(s1.final_pos[i].z(), sn.final_pos[i].z(), 1e-10) << "final node " << i;
        }
    }
}

}  // namespace

TEST(PERI_bb_parallel_fracture, ExplicitBondBreakageMatchesAcrossThreads) {
    unsigned int expected_broken = 0, expected_remaining = 0;
    const ExplicitFractureSnapshot s1 = RunExplicitFracture(1, true, expected_broken, expected_remaining);

    ASSERT_GT(s1.initial_bonds, 500u);
    ASSERT_GT(expected_broken, 0u);
    ASSERT_GT(expected_remaining, 0u);
    EXPECT_EQ(s1.marked_broken_step1, expected_broken);
    EXPECT_EQ(s1.remaining_bonds_step2, expected_remaining);

    // Linear momentum conservation: sum of internal bond forces must vanish both during and after fracture.
    ChVector3d sum_f1 = VNULL;
    ChVector3d sum_f2 = VNULL;
    for (size_t i = 0; i < s1.forces_step1.size(); ++i) {
        sum_f1 += s1.forces_step1[i];
        sum_f2 += s1.forces_step2[i];
    }
    EXPECT_LT(sum_f1.Length(), 1e-8);
    EXPECT_LT(sum_f2.Length(), 1e-8);

#ifdef _OPENMP
    const int nthreads = 4;
#else
    const int nthreads = 2;
#endif
    unsigned int exp_broken_n = 0, exp_rem_n = 0;
    const ExplicitFractureSnapshot sn = RunExplicitFracture(nthreads, true, exp_broken_n, exp_rem_n);
    ExpectExplicitSnapshotsMatch(s1, sn, true);
}

#ifdef _OPENMP
TEST(PERI_bb_parallel_fracture, StandaloneChOMPSetNumThreadsBreakageMatches) {
    const int prev_threads = ChOMP::GetMaxThreads();

    ChOMP::SetNumThreads(1);
    unsigned int exp_broken_1 = 0, exp_rem_1 = 0;
    const ExplicitFractureSnapshot s1 = RunExplicitFracture(1, false, exp_broken_1, exp_rem_1);

    ChOMP::SetNumThreads(4);
    unsigned int exp_broken_4 = 0, exp_rem_4 = 0;
    const ExplicitFractureSnapshot s4 = RunExplicitFracture(4, false, exp_broken_4, exp_rem_4);

    ChOMP::SetNumThreads(prev_threads);

    EXPECT_GT(s1.initial_bonds, 500u);
    EXPECT_GT(s1.marked_broken_step1, 0u);
    ExpectExplicitSnapshotsMatch(s1, s4, false);
}
#endif

TEST(PERI_bb_parallel_fracture, ImplicitFractureAndBreakMatchesAcrossThreads) {
    const ImplicitFractureSnapshot s1 = RunImplicitFracture(1);

    ASSERT_GT(s1.initial_bonds, 500u);
    ASSERT_GT(s1.active_after_compute, 0u);
    ASSERT_GT(s1.fractured_after_compute, 0u);
    ASSERT_GT(s1.broken_after_compute, 0u);
    EXPECT_EQ(s1.active_after_compute + s1.fractured_after_compute + s1.broken_after_compute, s1.initial_bonds);
    EXPECT_EQ(s1.remaining_bonds_after_setup, s1.initial_bonds - s1.broken_after_compute);
    EXPECT_EQ(s1.remaining_constraints_after_setup, s1.remaining_bonds_after_setup);

#ifdef _OPENMP
    const int nthreads = 4;
#else
    const int nthreads = 2;
#endif
    const ImplicitFractureSnapshot sn = RunImplicitFracture(nthreads);

    EXPECT_EQ(s1.initial_bonds, sn.initial_bonds);
    EXPECT_EQ(s1.active_after_compute, sn.active_after_compute);
    EXPECT_EQ(s1.fractured_after_compute, sn.fractured_after_compute);
    EXPECT_EQ(s1.broken_after_compute, sn.broken_after_compute);
    EXPECT_EQ(s1.remaining_bonds_after_setup, sn.remaining_bonds_after_setup);
    EXPECT_EQ(s1.remaining_constraints_after_setup, sn.remaining_constraints_after_setup);

    ASSERT_EQ(s1.is_boundary.size(), sn.is_boundary.size());
    for (size_t i = 0; i < s1.is_boundary.size(); ++i) {
        EXPECT_EQ(s1.is_boundary[i], sn.is_boundary[i]) << "node " << i;
        EXPECT_NEAR(s1.vol_accum[i], sn.vol_accum[i], 1e-14) << "node " << i;
    }

    // Compare sorted constraint residuals (unordered_map iteration order is independent of thread count,
    // but sorting makes the comparison robust against hash bucket layout across independent runs).
    ASSERT_EQ(s1.Qc.size(), sn.Qc.size());
    std::vector<double> qc1(s1.Qc.data(), s1.Qc.data() + s1.Qc.size());
    std::vector<double> qcn(sn.Qc.data(), sn.Qc.data() + sn.Qc.size());
    std::sort(qc1.begin(), qc1.end());
    std::sort(qcn.begin(), qcn.end());
    for (size_t i = 0; i < qc1.size(); ++i) {
        EXPECT_NEAR(qc1[i], qcn[i], 1e-12) << "sorted constraint " << i;
    }
}
