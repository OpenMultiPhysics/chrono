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
// Authors: Alessandro Tasora, Radu Serban
// =============================================================================

#include <algorithm>
#include <cstdlib>
#include <unordered_map>

#ifdef _OPENMP
    #include <omp.h>
#endif

#include "chrono/physics/ChSystem.h"
#include "chrono/utils/ChOpenMP.h"
#include "chrono_peridynamics/ChPeridynamics.h"
#include "chrono_peridynamics/ChMatterPeriBBimplicit.h"

namespace chrono {

using namespace fea;
using namespace peridynamics;

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChMatterPeriBBimplicit)

ChMatterPeriBBimplicit::ChMatterPeriBBimplicit(const ChMatterPeriBBimplicit& other)
    : ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBBimplicit>(other),
      k_bulk(other.k_bulk),
      damping(other.damping),
      max_stretch_fracture(other.max_stretch_fracture),
      max_stretch_break(other.max_stretch_break) {}

ChMatterPeriBBimplicit& ChMatterPeriBBimplicit::operator=(const ChMatterPeriBBimplicit& other) {
    if (this == &other)
        return *this;

    ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBBimplicit>::operator=(other);
    k_bulk = other.k_bulk;
    damping = other.damping;
    max_stretch_fracture = other.max_stretch_fracture;
    max_stretch_break = other.max_stretch_break;
    InvalidateBondCache();
    return *this;
}

std::shared_ptr<ChNodePeri> ChMatterPeriBBimplicit::AddNode(std::shared_ptr<ChNodePeri> node) {
    InvalidateBondCache();
    return ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBBimplicit>::AddNode(node);
}

bool ChMatterPeriBBimplicit::RemoveNode(std::shared_ptr<ChNodePeri> node) {
    InvalidateBondCache();
    return ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBBimplicit>::RemoveNode(node);
}

bool ChMatterPeriBBimplicit::AddProximity(ChNodePeri* nodeA, ChNodePeri* nodeB) {
    if (ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBBimplicit>::AddProximity(nodeA, nodeB)) {
        InvalidateBondCache();
        return true;
    }
    return false;
}

void ChMatterPeriBBimplicit::SetupInitial() {
    InvalidateBondCache();
}

void ChMatterPeriBBimplicit::InvalidateBondCache() {
    m_cache_valid = false;
    m_vol_dirty = true;
}

void ChMatterPeriBBimplicit::EnsureBondCache() {
    if (!m_cache_valid || bonds.size() != m_cached_bonds_size || nodes.size() != m_cached_nodes_size)
        RebuildBondCache();
}

void ChMatterPeriBBimplicit::RebuildBondCache() {
    const size_t n_nodes = nodes.size();
    m_cached_nodes.clear();
    m_cached_nodes.reserve(n_nodes);
    for (const auto& entry : nodes) {
        entry.first->vol_accumulator = entry.first->volume;
        m_cached_nodes.push_back(entry.first);
    }
    std::sort(m_cached_nodes.begin(), m_cached_nodes.end());

    std::unordered_map<ChNodePeri*, unsigned int> node_indices;
    node_indices.reserve(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i)
        node_indices.emplace(m_cached_nodes[i], static_cast<unsigned int>(i));

    m_cached_bonds.clear();
    m_cached_bonds.reserve(bonds.size());

    for (auto it = bonds.begin(); it != bonds.end(); ++it) {
        ChMatterDataPerBondBBimplicit& mbond = it->second;
        auto itA = node_indices.find(mbond.nodeA);
        auto itB = node_indices.find(mbond.nodeB);
        if (itA == node_indices.end() || itB == node_indices.end())
            continue;

        const bool active = (mbond.state == ChMatterDataPerBondBBimplicit::bond_state::ACTIVE);
        if (active) {
            mbond.nodeA->vol_accumulator += mbond.nodeB->volume;
            mbond.nodeB->vol_accumulator += mbond.nodeA->volume;
        }

        const double old_sdist = (mbond.nodeB->GetX0() - mbond.nodeA->GetX0()).Length();
        const double inv_old_sdist = (old_sdist > 0.0) ? (1.0 / old_sdist) : 0.0;

        CachedBond cb;
        cb.map_it = it;
        cb.bond = &mbond;
        cb.nodeA = mbond.nodeA;
        cb.nodeB = mbond.nodeB;
        cb.idxA = itA->second;
        cb.idxB = itB->second;
        cb.old_sdist = old_sdist;
        cb.inv_old_sdist = inv_old_sdist;
        cb.inv_old_sdist2 = inv_old_sdist * inv_old_sdist;
        cb.wVV_jk = mbond.nodeA->volume * mbond.nodeB->volume;
        cb.in_vol_accum = active ? 1 : 0;
        cb.broke_this_step = 0;
        m_cached_bonds.push_back(cb);
    }

    std::sort(m_cached_bonds.begin(), m_cached_bonds.end(), [](const CachedBond& a, const CachedBond& b) { return (a.idxA != b.idxA) ? (a.idxA < b.idxA) : (a.idxB < b.idxB); });

    m_node_half_c.resize(n_nodes);
    m_node_pos.resize(n_nodes);

    m_cached_nodes_size = nodes.size();
    m_cached_bonds_size = bonds.size();
    m_cache_valid = true;
    m_vol_dirty = true;
}

void ChMatterDataPerBondBBimplicit::Initialize(ChNodePeri* mA, ChNodePeri* mB) {
    ChMatterDataPerBond::Initialize(mA, mB);
    constraint.SetVariables(&mA->Variables(), &mB->Variables());
    constraint.SetBoxedMinMax(-1e30, 1e30);  // unlimited forces by default
}

void ChMatterPeriBBimplicit::SetYoungModulus(double mE) {
    // bulk stiffness  K=E/(3(1-2mu)) , with mu=1/4 -> K=E*(2/3)
    this->k_bulk = (mE * (2. / 3.));
}

double ChMatterPeriBBimplicit::VolumeCorrection(double dist, double horizon, double vol_size) {
    if (dist < (horizon - vol_size))
        return 1.0;
    else if (dist < horizon)
        return 1.0 - (dist - (horizon - vol_size)) / (vol_size);
    else
        return 0.0;
}

void ChMatterPeriBBimplicit::ComputeForces() {
    EnsureBondCache();

    // Reconcile any active <-> fractured/broken transitions that occurred since the last force evaluation
    // (including direct state changes via GetMapOfBonds()) so vol_accumulator stays incrementally exact.
    for (CachedBond& cb : m_cached_bonds) {
        const uint8_t want_vol = (cb.bond->state == ChMatterDataPerBondBBimplicit::bond_state::ACTIVE) ? 1 : 0;
        if (want_vol != cb.in_vol_accum) {
            if (want_vol) {
                cb.nodeA->vol_accumulator += cb.nodeB->volume;
                cb.nodeB->vol_accumulator += cb.nodeA->volume;
            } else {
                cb.nodeA->vol_accumulator -= cb.nodeB->volume;
                cb.nodeB->vol_accumulator -= cb.nodeA->volume;
            }
            cb.in_vol_accum = want_vol;
            m_vol_dirty = true;
        }
    }

    const size_t n_nodes = m_cached_nodes.size();
    const size_t n_bonds = m_cached_bonds.size();
    if (n_nodes == 0 || n_bonds == 0)
        return;

    if (m_vol_dirty || m_cached_k_bulk != k_bulk) {
        const double nine_k = 9.0 * k_bulk;
        for (size_t i = 0; i < n_nodes; ++i)
            m_node_half_c[i] = nine_k / m_cached_nodes[i]->vol_accumulator;
        m_cached_k_bulk = k_bulk;
        m_vol_dirty = false;
    }

    for (size_t i = 0; i < n_nodes; ++i)
        m_node_pos[i] = m_cached_nodes[i]->GetPos();

    auto eval_bond = [&](CachedBond& cb, bool& local_broke) {
        ChMatterDataPerBondBBimplicit& mbond = *cb.bond;
        if (mbond.state == ChMatterDataPerBondBBimplicit::bond_state::BROKEN)
            return;

        const ChVector3d vdist = m_node_pos[cb.idxB] - m_node_pos[cb.idxA];
        const double sdist = vdist.Length();
        const ChVector3d vdir = (sdist > 0.0) ? (vdist / sdist) : VNULL;
        const double stretch = (sdist - cb.old_sdist) * cb.inv_old_sdist;

        // Modified PMB (Ganzenmueller et al.): 0.5 * (18 K / V_i + 18 K / V_j) = 9 K / V_i + 9 K / V_j.
        const double c_gmuller = m_node_half_c[cb.idxA] + m_node_half_c[cb.idxB];

        mbond.d_zeta = sdist - cb.old_sdist;
        mbond.Km = (c_gmuller * cb.inv_old_sdist2) * cb.wVV_jk;

        mbond.constraint.Get_Cq_a()(0) = -vdir.x();
        mbond.constraint.Get_Cq_a()(1) = -vdir.y();
        mbond.constraint.Get_Cq_a()(2) = -vdir.z();
        mbond.constraint.Get_Cq_b()(0) = vdir.x();
        mbond.constraint.Get_Cq_b()(1) = vdir.y();
        mbond.constraint.Get_Cq_b()(2) = vdir.z();

        if (stretch > max_stretch_fracture) {
            mbond.force_density_val = 0;
            mbond.state = ChMatterDataPerBondBBimplicit::bond_state::FRACTURED;
            mbond.constraint.SetBoxedMinMax(0, 1e30);
        }

        if (stretch > max_stretch_break) {
            mbond.force_density_val = 0;
            mbond.state = ChMatterDataPerBondBBimplicit::bond_state::BROKEN;
            cb.broke_this_step = 1;
            local_broke = true;
        }
    };

    int nthreads = (container && container->GetSystem()) ? static_cast<int>(container->GetSystem()->GetNumThreadsChrono()) : ChOMP::GetMaxThreads();
    if (nthreads < 1)
        nthreads = 1;

    const int n_bonds_int = static_cast<int>(n_bonds);
    int any_broken = 0;

    if (nthreads > 1 && n_bonds >= 256) {
#pragma omp parallel num_threads(nthreads)
        {
            bool local_broke = false;

#pragma omp for schedule(static)
            for (int bi = 0; bi < n_bonds_int; ++bi) {
                eval_bond(m_cached_bonds[bi], local_broke);
            }

            if (local_broke) {
#pragma omp atomic write
                any_broken = 1;
            }
        }
    } else {
        bool local_broke = false;
        for (int bi = 0; bi < n_bonds_int; ++bi)
            eval_bond(m_cached_bonds[bi], local_broke);
        any_broken = local_broke ? 1 : 0;
    }

    if (any_broken) {
        for (CachedBond& cb : m_cached_bonds) {
            if (cb.broke_this_step) {
                cb.nodeA->is_boundary = true;
                cb.nodeB->is_boundary = true;
                cb.broke_this_step = 0;
            }
        }
    }
}

void ChMatterPeriBBimplicit::Setup() {
    if (!m_cache_valid || bonds.size() != m_cached_bonds_size || nodes.size() != m_cached_nodes_size) {
        for (auto it = bonds.begin(); it != bonds.end();) {
            if (it->second.state == ChMatterDataPerBondBBimplicit::bond_state::BROKEN)
                it = bonds.erase(it);
            else
                ++it;
        }
        InvalidateBondCache();
        return;
    }

    size_t write_idx = 0;
    bool any_erased = false;
    for (size_t read_idx = 0; read_idx < m_cached_bonds.size(); ++read_idx) {
        CachedBond& cb = m_cached_bonds[read_idx];
        if (cb.bond->state == ChMatterDataPerBondBBimplicit::bond_state::BROKEN) {
            if (cb.in_vol_accum) {
                cb.nodeA->vol_accumulator -= cb.nodeB->volume;
                cb.nodeB->vol_accumulator -= cb.nodeA->volume;
            }
            bonds.erase(cb.map_it);
            any_erased = true;
            continue;
        }
        if (write_idx != read_idx)
            m_cached_bonds[write_idx] = cb;
        ++write_idx;
    }
    if (any_erased) {
        m_cached_bonds.resize(write_idx);
        m_cached_bonds_size = bonds.size();
        m_vol_dirty = true;
    }
}

void ChMatterPeriBBimplicit::IntLoadResidual_CqL(const unsigned int off_L,
                                                 ChVectorDynamic<>& R,
                                                 const ChVectorDynamic<>& L,
                                                 const double c) {
    EnsureBondCache();
    int boff = 0;
    for (CachedBond& cb : m_cached_bonds) {
        cb.bond->constraint.AddJacobianTransposedTimesScalarInto(R, L(off_L + boff) * c);
        ++boff;
    }
}

void ChMatterPeriBBimplicit::IntLoadConstraint_C(const unsigned int off, ChVectorDynamic<>& Qc, const double c, const double c_vel, bool do_clamp, double recovery_clamp) {
    EnsureBondCache();
    int boff = 0;

    double h = 1.0 / c;
    double alpha = this->damping;
    double inv_hpa = 1.0 / (h + alpha);         // 1/(h+a)
    double inv_hhpa = 1.0 / (h * (h + alpha));  // 1/(h*(h+a))

    for (CachedBond& cb : m_cached_bonds) {
        cb.bond->constraint.SetComplianceTerm(inv_hhpa / cb.bond->Km);
        Qc(off + boff) += inv_hpa * cb.bond->d_zeta;
        ++boff;
    }
}

void ChMatterPeriBBimplicit::InjectConstraints(ChSystemDescriptor& descriptor) {
    EnsureBondCache();
    for (CachedBond& cb : m_cached_bonds) {
        descriptor.InsertConstraint(&cb.bond->constraint);
    }
}

void ChMatterPeriBBimplicit::LoadConstraintJacobians() {
    // not needed because already done in ComputeForces() for simplicity
}

void ChMatterPeriBBimplicit::IntToDescriptor(const unsigned int off_v,
                                             const ChStateDelta& v,
                                             const ChVectorDynamic<>& R,
                                             const unsigned int off_L,
                                             const ChVectorDynamic<>& L,
                                             const ChVectorDynamic<>& Qc) {
    EnsureBondCache();
    int boff = 0;
    for (CachedBond& cb : m_cached_bonds) {
        cb.bond->constraint.SetLagrangeMultiplier(L(off_L + boff));
        cb.bond->constraint.SetRightHandSide(Qc(off_L + boff));
        ++boff;
    }
}

void ChMatterPeriBBimplicit::IntFromDescriptor(const unsigned int off_v,
                                               ChStateDelta& v,
                                               const unsigned int off_L,
                                               ChVectorDynamic<>& L) {
    EnsureBondCache();
    int boff = 0;
    for (CachedBond& cb : m_cached_bonds) {
        L(off_L + boff) = cb.bond->constraint.GetLagrangeMultiplier();
        ++boff;
    }
}

}  // end namespace chrono
