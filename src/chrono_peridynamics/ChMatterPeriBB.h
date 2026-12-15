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
// Authors: Alessandro Tasora
// =============================================================================

#ifndef CHMATTERPERIBB_H
#define CHMATTERPERIBB_H

#include <cstdint>
#include <vector>

#include "chrono_peridynamics/ChApiPeridynamics.h"
#include "chrono_peridynamics/ChMatterPeridynamics.h"
#include "chrono/solver/ChConstraintTwoGenericBoxed.h"

namespace chrono {
namespace peridynamics {

class ChPeridynamics;

/// @addtogroup chrono_peridynamics
/// @{

/// Helper class: the per-bond auxiliary data for ChMatterPeriBB
class ChApiPeridynamics ChMatterDataPerBondBB : public ChMatterDataPerBond {
  public:
    bool broken = false;
    double F_density = 0;  // force density per volume squared in this bond
};

/// Simple bond-based peridynamic material whose elasticity depends on a single
/// parameter, that is K, the bulk modulus.
/// The Poisson ratio is always 1/4 and cannot be set otherwise, as in general for bond-based
/// elasticity models. Having a fixed Poisson ration can be a limitation, but the positive
/// note is that this material is very computationally-efficient.
/// For very high stiffness, time integration might diverge because it does not introduce any tangent
/// stiffness matrix (even if using implicit integrators like HHT, this will behave like in explicit anyway);
/// use ChMatterPeriBBimplicit in these cases.
class ChApiPeridynamics ChMatterPeriBB : public ChMatterPeri<ChMatterDataPerNode, ChMatterDataPerBondBB> {
  public:
    /// Set the material Young modulus. The unique bulk modulus will be automatically computed,
    /// since in this material Poisson is always =1/4
    void SetYoungModulus(double mE);

    /// bulk modulus, unit  Pa, i.e. N/m^2
    double k_bulk = 100;

    /// damping, as Rayleigh beta (bulk stiffness-proportional)
    double damping = 0.001;

    /// maximum stretch - after this, bonds will break. Default no break.
    double max_stretch = 1e30;

    ChMatterPeriBB() = default;
    ChMatterPeriBB(const ChMatterPeriBB& other);
    ChMatterPeriBB& operator=(const ChMatterPeriBB& other);

    /// When doing quadrature, particle volumes that overlap with the horizon should be scaled
    /// proportionally to how much of their volume is really inside the horizon sphere. A simple
    /// and very often used approximation is the following 'fading' function.
    double VolumeCorrection(double dist, double horizon, double vol_size);

    /// Add a node to the particle cluster (invalidates flat evaluation cache).
    virtual std::shared_ptr<ChNodePeri> AddNode(std::shared_ptr<ChNodePeri> node) override;

    /// Remove a node from the particle cluster (invalidates flat evaluation cache).
    virtual bool RemoveNode(std::shared_ptr<ChNodePeri> node) override;

    /// Add a proximity bond between two nodes (invalidates flat evaluation cache when inserted).
    virtual bool AddProximity(ChNodePeri* nodeA, ChNodePeri* nodeB) override;

    /// Add the peridynamics force to each node, as a summation of all the effects of neighboring nodes.
    virtual void ComputeForces() override;

    virtual void SetupInitial() override;

  private:
    struct CachedBond {
        using BondMap = std::unordered_map<std::pair<ChNodePeri*, ChNodePeri*>, ChMatterDataPerBondBB>;
        BondMap::iterator map_it;
        ChMatterDataPerBondBB* bond = nullptr;
        ChNodePeri* nodeA = nullptr;
        ChNodePeri* nodeB = nullptr;
        unsigned int idxA = 0;
        unsigned int idxB = 0;
        double old_sdist = 0.0;
        double inv_old_sdist = 0.0;
        double inv_old_sdist2 = 0.0;
        double wVV_ji = 0.0;
        uint8_t broke_this_step = 0;
    };

    void InvalidateBondCache();
    void RebuildBondCache();

    bool m_cache_valid = false;
    bool m_vol_dirty = true;
    double m_cached_k_bulk = -1.0;
    size_t m_cached_nodes_size = 0;
    size_t m_cached_bonds_size = 0;
    std::vector<ChNodePeri*> m_cached_nodes;
    std::vector<double> m_node_half_c;
    std::vector<ChVector3d> m_node_pos;
    std::vector<ChVector3d> m_node_vel;
    std::vector<ChVector3d> m_node_force;
    std::vector<ChVector3d> m_thread_forces;
    std::vector<CachedBond> m_cached_bonds;
};

// -----------------------------------------------------------------------------

/// Class for visualization of ChMatterPeriBB  nodes
/// This can be attached to ChPeridynamics with my_peridynamics->AddVisualShape(my_visual);
class /*ChApiPeridynamics*/ ChVisualPeriBB : public ChGlyphs {
  public:
    ChVisualPeriBB(std::shared_ptr<ChMatterPeriBB> amatter) : mmatter(amatter) { SetMutable(true); }
    virtual ~ChVisualPeriBB() {}

    // Attach velocity property. (ex for postprocessing in falsecolor or with vectors with the Blender add-on)
    void AttachVelocity(double min = 0, double max = 1, std::string mname = "Velocity") {
        vel_property = new ChPropertyVector;
        vel_property->min = min;
        vel_property->max = max;
        vel_property->name = mname;
        this->m_properties.push_back(vel_property);
    }

    // Attach acceleration property. (ex for postprocessing in falsecolor or with vectors with the Blender add-on)
    void AttachAcceleration(double min = 0, double max = 1, std::string mname = "Acceleration") {
        acc_property = new ChPropertyVector;
        acc_property->min = min;
        acc_property->max = max;
        acc_property->name = mname;
        this->m_properties.push_back(acc_property);
    }

  protected:
    ChPropertyVector* vel_property = 0;
    ChPropertyVector* acc_property = 0;

    virtual void Update(ChObj* updater, const ChFrame<>& frame) override {
        if (!mmatter)
            return;
        this->Reserve(mmatter->GetNnodes());

        auto mcolor = this->GetColor();

        unsigned int i = 0;
        for (const auto& anode : mmatter->GetMapOfNodes()) {
            this->SetGlyphPoint(i, anode.first->GetPos(), mcolor);
            if (vel_property)
                vel_property->data[i] = anode.first->GetPosDt();
            if (acc_property)
                acc_property->data[i] = anode.first->GetPosDt2();
            ++i;
        }
    }

    std::shared_ptr<ChMatterPeriBB> mmatter;
};

/// Class for visualization of ChMatterPeriBB  bonds
/// This can be attached to ChPeridynamics with my_peridynamics->AddVisualShape(my_visual);
class /*ChApiPeridynamics*/ ChVisualPeriBBBonds : public ChGlyphs {
  public:
    ChVisualPeriBBBonds(std::shared_ptr<ChMatterPeriBB> amatter) : mmatter(amatter) { SetMutable(true); }
    virtual ~ChVisualPeriBBBonds() {}

    bool draw_broken = true;
    bool draw_unbroken = false;

  protected:
    virtual void Update(ChObj* updater, const ChFrame<>& frame) override {
        if (!mmatter)
            return;

        unsigned int count = 0;
        for (const auto& abond : mmatter->GetMapOfBonds()) {
            if (abond.second.broken && draw_broken)
                ++count;
            if (!abond.second.broken && draw_unbroken)
                ++count;
        }
        this->Reserve(count);

        unsigned int i = 0;
        for (const auto& abond : mmatter->GetMapOfBonds()) {
            if (abond.second.broken && draw_broken) {
                this->SetGlyphVector(i, abond.second.nodeA->GetPos(),
                                     abond.second.nodeB->GetPos() - abond.second.nodeA->GetPos(), ChColor(1, 0, 0));
                ++i;
            }
            if (!abond.second.broken && draw_unbroken) {
                this->SetGlyphVector(i, abond.second.nodeA->GetPos(),
                                     abond.second.nodeB->GetPos() - abond.second.nodeA->GetPos(), ChColor(0, 0, 1));
                ++i;
            }
        }
    }

    std::shared_ptr<ChMatterPeriBB> mmatter;
};

/// @} chrono_peridynamics

}  // end namespace peridynamics
}  // end namespace chrono

#endif
