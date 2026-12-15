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
#include "chrono_peridynamics/ChMatterPeriBB.h"

namespace chrono {

using namespace fea;
using namespace peridynamics;

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChMatterPeriBB)

ChMatterPeriBB::ChMatterPeriBB(const ChMatterPeriBB& other)
    : ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB>(other), k_bulk(other.k_bulk), damping(other.damping), max_stretch(other.max_stretch) {}

ChMatterPeriBB& ChMatterPeriBB::operator=(const ChMatterPeriBB& other) {
    if (this == &other)
        return *this;

    ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB>::operator=(other);
    k_bulk = other.k_bulk;
    damping = other.damping;
    max_stretch = other.max_stretch;
    InvalidateBondCache();
    return *this;
}

std::shared_ptr<ChNodePeri> ChMatterPeriBB::AddNode(std::shared_ptr<ChNodePeri> node) {
    InvalidateBondCache();
    return ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB>::AddNode(node);
}

bool ChMatterPeriBB::RemoveNode(std::shared_ptr<ChNodePeri> node) {
    InvalidateBondCache();
    return ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB>::RemoveNode(node);
}

bool ChMatterPeriBB::AddProximity(ChNodePeri* nodeA, ChNodePeri* nodeB) {
    if (ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB>::AddProximity(nodeA, nodeB)) {
        InvalidateBondCache();
        return true;
    }
    return false;
}

void ChMatterPeriBB::InvalidateBondCache() {
    m_cache_valid = false;
    m_vol_dirty = true;
}

void ChMatterPeriBB::RebuildBondCache() {
    // Discard bonds already marked broken (including direct mutations through GetMapOfBonds()).
    for (auto it = bonds.begin(); it != bonds.end();) {
        if (it->second.broken)
            it = bonds.erase(it);
        else
            ++it;
    }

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
        ChMatterDataPerBondBB& mbond = it->second;
        auto itA = node_indices.find(mbond.nodeA);
        auto itB = node_indices.find(mbond.nodeB);
        if (itA == node_indices.end() || itB == node_indices.end())
            continue;

        mbond.nodeA->vol_accumulator += mbond.nodeB->volume;
        mbond.nodeB->vol_accumulator += mbond.nodeA->volume;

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
        cb.wVV_ji = mbond.nodeA->volume * mbond.nodeB->volume;
        cb.broke_this_step = 0;
        m_cached_bonds.push_back(cb);
    }

    std::sort(m_cached_bonds.begin(), m_cached_bonds.end(), [](const CachedBond& a, const CachedBond& b) { return (a.idxA != b.idxA) ? (a.idxA < b.idxA) : (a.idxB < b.idxB); });

    m_node_half_c.resize(n_nodes);
    m_node_pos.resize(n_nodes);
    m_node_vel.resize(n_nodes);
    m_node_force.resize(n_nodes);

    m_cached_nodes_size = nodes.size();
    m_cached_bonds_size = bonds.size();
    m_cache_valid = true;
    m_vol_dirty = true;
}

void ChMatterPeriBB::SetYoungModulus(double mE) {
    // bulk stiffness  K=E/(3(1-2mu)) , with mu=1/4 -> K=E*(2/3)
    k_bulk = (mE * (2. / 3.));
}

double ChMatterPeriBB::VolumeCorrection(double dist, double horizon, double vol_size) {
    if (dist < (horizon - vol_size))
        return 1.0;
    else if (dist < horizon)
        return 1.0 - (dist - (horizon - vol_size)) / (vol_size);
    else
        return 0.0;
}

void ChMatterPeriBB::ComputeForces() {
    if (!m_cache_valid || bonds.size() != m_cached_bonds_size || nodes.size() != m_cached_nodes_size) {
        RebuildBondCache();
    } else {
        // Erase bonds broken in the previous step (or via GetMapOfBonds()) and update horizon volumes incrementally.
        size_t write_idx = 0;
        bool any_erased = false;
        for (size_t read_idx = 0; read_idx < m_cached_bonds.size(); ++read_idx) {
            CachedBond& cb = m_cached_bonds[read_idx];
            if (cb.bond->broken) {
                cb.nodeA->vol_accumulator -= cb.nodeB->volume;
                cb.nodeB->vol_accumulator -= cb.nodeA->volume;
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

    const size_t n_nodes = m_cached_nodes.size();
    const size_t n_bonds = m_cached_bonds.size();
    if (n_nodes == 0 || n_bonds == 0)
        return;

    if (m_vol_dirty || m_cached_k_bulk != k_bulk) {
        // Modified PMB (Ganzenmueller et al.): 0.5 * (18 K / V_i + 18 K / V_j) = 9 K / V_i + 9 K / V_j.
        const double nine_k = 9.0 * k_bulk;
        for (size_t i = 0; i < n_nodes; ++i)
            m_node_half_c[i] = nine_k / m_cached_nodes[i]->vol_accumulator;
        m_cached_k_bulk = k_bulk;
        m_vol_dirty = false;
    }

    for (size_t i = 0; i < n_nodes; ++i) {
        const ChNodePeri* node = m_cached_nodes[i];
        m_node_pos[i] = node->GetPos();
        m_node_vel[i] = node->GetPosDt();
    }

    auto eval_bond = [&](CachedBond& cb, ChVector3d* f_buf, bool& local_broke) {
        const unsigned int idxA = cb.idxA;
        const unsigned int idxB = cb.idxB;

        const ChVector3d vdist = m_node_pos[idxB] - m_node_pos[idxA];
        const double sdist = vdist.Length();
        const ChVector3d vdir = (sdist > 0.0) ? (vdist / sdist) : VNULL;
        const double svel = Vdot(vdir, m_node_vel[idxB] - m_node_vel[idxA]);

        const double stretch = (sdist - cb.old_sdist) * cb.inv_old_sdist;
        const double c_gmuller = m_node_half_c[idxA] + m_node_half_c[idxB];
        double force_density_val = (c_gmuller * cb.inv_old_sdist) * stretch;

        if (this->damping > 0.0)
            force_density_val += this->damping * (c_gmuller * cb.inv_old_sdist2) * svel;

        cb.bond->F_density = force_density_val;
        const ChVector3d f_bond = vdir * (force_density_val * cb.wVV_ji);

        f_buf[idxB] -= f_bond;
        f_buf[idxA] += f_bond;

        if (stretch > max_stretch) {
            cb.bond->F_density = 0.0;
            cb.bond->broken = true;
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
        m_thread_forces.assign(static_cast<size_t>(nthreads) * n_nodes, VNULL);

#pragma omp parallel num_threads(nthreads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            ChVector3d* f_buf = &m_thread_forces[static_cast<size_t>(tid) * n_nodes];
            bool local_broke = false;

#pragma omp for schedule(static)
            for (int bi = 0; bi < n_bonds_int; ++bi) {
                eval_bond(m_cached_bonds[bi], f_buf, local_broke);
            }

            if (local_broke) {
#pragma omp atomic write
                any_broken = 1;
            }
        }

        for (size_t i = 0; i < n_nodes; ++i) {
            ChVector3d f_sum = VNULL;
            for (int t = 0; t < nthreads; ++t)
                f_sum += m_thread_forces[static_cast<size_t>(t) * n_nodes + i];
            m_cached_nodes[i]->F_peridyn += f_sum;
        }
    } else {
        std::fill(m_node_force.begin(), m_node_force.end(), VNULL);
        bool local_broke = false;
        for (int bi = 0; bi < n_bonds_int; ++bi)
            eval_bond(m_cached_bonds[bi], m_node_force.data(), local_broke);
        any_broken = local_broke ? 1 : 0;

        for (size_t i = 0; i < n_nodes; ++i)
            m_cached_nodes[i]->F_peridyn += m_node_force[i];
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

void ChMatterPeriBB::SetupInitial() {
    InvalidateBondCache();
}

}  // end namespace chrono
