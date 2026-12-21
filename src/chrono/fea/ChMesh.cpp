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
#include <cassert>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "chrono/core/ChFrame.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/physics/ChObject.h"
#include "chrono/physics/ChSystem.h"
#include "chrono/utils/ChOpenMP.h"

#include "chrono/fea/ChElementGeneric.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/input_output/ChCheckpointBlock.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"

namespace chrono {
namespace fea {

namespace {

constexpr int kMeshParallelThreshold = 64;

bool AllElementsGeneric(const std::vector<std::shared_ptr<ChElementBase>>& elements) {
    for (const auto& elem : elements) {
        if (!dynamic_cast<const ChElementGeneric*>(elem.get()))
            return false;
    }
    return true;
}

void BuildElementDofOffsets(const std::vector<std::shared_ptr<ChElementBase>>& elements, std::vector<size_t>& offsets) {
    const size_t n_elems = elements.size();
    offsets.resize(n_elems + 1);
    offsets[0] = 0;
    for (size_t ie = 0; ie < n_elems; ++ie) {
        offsets[ie + 1] = offsets[ie] + elements[ie]->GetNumCoordsPosLevel();
    }
}

void ScatterElementContributions(const std::vector<std::shared_ptr<ChElementBase>>& elements,
                                 const std::vector<size_t>& offsets,
                                 const std::vector<double>& buffer,
                                 ChVectorDynamic<>& R) {
    const size_t n_elems = elements.size();
    for (size_t ie = 0; ie < n_elems; ++ie) {
        const auto& elem = elements[ie];
        const double* fi = buffer.data() + offsets[ie];
        unsigned int stride = 0;
        const unsigned int nnodes = elem->GetNumNodes();
        for (unsigned int in = 0; in < nnodes; ++in) {
            const auto& node = elem->GetNode(in);
            const unsigned int node_dofs = elem->GetNodeNumCoordsPosLevelActive(in);
            if (!node->IsFixed()) {
                const unsigned int vel_off = node->NodeGetOffsetVelLevel();
                for (unsigned int j = 0; j < node_dofs; ++j)
                    R(vel_off + j) += fi[stride + j];
            }
            stride += elem->GetNodeNumCoordsPosLevel(in);
        }
    }
}

}  // namespace

// Add the element mass lumped at its nodes to the nodal masses, by diagonal scaling of the element mass matrix (HRZ,
// Hinton, Rock and Zienkiewicz, 1976): the mass of a node is proportional to the mean of the diagonal entries of the
// mass matrix for its three translational coordinates, and the nodal masses sum to the translational mass of the
// element (the sum of all entries of the mass matrix for one translational direction). Unlike row-sum lumping, this
// gives positive nodal masses also for quadratic elements. The first three coordinates of each node used by the
// element must be its position, as for ChNodeFEAxyz, ChNodeFEAxyzrot (translation, then rotation) and the ANCF nodes
// ChNodeFEAxyzD, ChNodeFEAxyzDD and ChNodeFEAxyzDDD (position, then gradients). Elements whose nodes have fewer than
// three coordinates are skipped.
static void LumpElementMass(ChElementBase& element) {
    unsigned int num_nodes = element.GetNumNodes();
    unsigned int num_coords = element.GetNumCoordsPosLevel();
    std::vector<unsigned int> offset(num_nodes);
    unsigned int off = 0;
    for (unsigned int i = 0; i < num_nodes; i++) {
        offset[i] = off;
        if (element.GetNodeNumCoordsPosLevel(i) < 3)
            return;
        off += element.GetNodeNumCoordsPosLevel(i);
    }
    if (off != num_coords || num_nodes == 0)
        return;

    ChMatrixDynamic<> M(num_coords, num_coords);
    M.setZero();
    element.ComputeMmatrixGlobal(M);

    double mass = 0;
    for (unsigned int k = 0; k < 3; k++)
        for (unsigned int i = 0; i < num_nodes; i++)
            for (unsigned int j = 0; j < num_nodes; j++)
                mass += M(offset[i] + k, offset[j] + k);
    mass /= 3;

    std::vector<double> diag(num_nodes);
    double diag_sum = 0;
    for (unsigned int i = 0; i < num_nodes; i++) {
        unsigned int o = offset[i];
        diag[i] = (M(o, o) + M(o + 1, o + 1) + M(o + 2, o + 2)) / 3;
        diag_sum += diag[i];
    }
    if (!(mass > 0) || !(diag_sum > 0))
        return;

    for (unsigned int i = 0; i < num_nodes; i++)
        element.GetNode(i)->m_TotalMass += mass * diag[i] / diag_sum;
}

ChMesh::ChMesh(const ChMesh& other) : ChIndexedNodes(other) {
    vnodes = other.vnodes;
    velements = other.velements;

    n_dofs = other.n_dofs;
    n_dofs_w = other.n_dofs_w;

    vcontactsurfaces = other.vcontactsurfaces;
    vmeshsurfaces = other.vmeshsurfaces;

    automatic_gravity_load = other.automatic_gravity_load;
    num_points_gravity = other.num_points_gravity;

    ncalls_internal_forces = 0;
    ncalls_KRMload = 0;
}

void ChMesh::InitializeChildren(InitPhase phase) {
    if (phase != InitPhase::STRUCTURE)
        return;

    for (auto& node : vnodes) {
        if (!node->m_initialized) {
            node->SetupInitial(GetSystem());
            node->m_initialized = true;
        }
    }

    for (auto& element : velements) {
        if (!element->m_initialized) {
            // precompute matrices, such as the [Kl] local stiffness of each element, if needed, etc.
            element->SetupInitial(GetSystem());
            element->m_initialized = true;
        }
    }

    // Lump the element masses at the nodes (used, e.g., as the mass of contactables on the mesh surface).
    // Elements that do not provide their own lumping are lumped from their mass matrix.
    for (auto& node : vnodes)
        node->m_TotalMass = 0;
    for (auto& element : velements) {
        double nodal_mass = 0;
        for (unsigned int i = 0; i < element->GetNumNodes(); i++)
            nodal_mass += element->GetNode(i)->m_TotalMass;
        element->ComputeNodalMass();
        double nodal_mass_new = 0;
        for (unsigned int i = 0; i < element->GetNumNodes(); i++)
            nodal_mass_new += element->GetNode(i)->m_TotalMass;
        if (nodal_mass_new == nodal_mass)
            LumpElementMass(*element);
    }
}

void ChMesh::ResetInitialization() {
    ChIndexedNodes::ResetInitialization();

    for (auto& node : vnodes)
        node->m_initialized = false;
    for (auto& element : velements)
        element->m_initialized = false;
}

bool ChMesh::SupportsCheckpoint() const {
    for (const auto& node : vnodes) {
        if (!node->SupportsCheckpoint())
            return false;
    }
    for (const auto& element : velements) {
        if (!element->SupportsCheckpoint())
            return false;
    }
    return true;
}

void ChMesh::SaveInternalState(ChCheckpointWriter& writer) const {
    ChIndexedNodes::SaveInternalState(writer);

    size_t num_fixed = std::count_if(vnodes.begin(), vnodes.end(), [](const std::shared_ptr<ChNodeFEAbase>& node) { return node->IsFixed(); });
    writer.Write(vnodes.size());
    writer.Write(velements.size());
    writer.Write(num_fixed);

    writer.WriteIndexedBlocks(vnodes.size(), [this](size_t i, ChCheckpointWriter& block) { vnodes[i]->SaveInternalState(block); });
    writer.WriteIndexedBlocks(velements.size(), [this](size_t i, ChCheckpointWriter& block) { velements[i]->SaveInternalState(block); });
}

void ChMesh::LoadInternalState(ChCheckpointReader& reader) {
    ChIndexedNodes::LoadInternalState(reader);

    size_t num_nodes, num_elements, num_fixed;
    reader.Read(num_nodes);
    reader.Read(num_elements);
    reader.Read(num_fixed);
    size_t num_fixed_crt = std::count_if(vnodes.begin(), vnodes.end(), [](const std::shared_ptr<ChNodeFEAbase>& node) { return node->IsFixed(); });
    if (num_nodes != vnodes.size() || num_elements != velements.size() || num_fixed != num_fixed_crt) {
        std::cerr << "Error: checkpoint mesh has " << num_nodes << " nodes (" << num_fixed << " fixed) and " << num_elements << " elements; ";
        std::cerr << "this mesh has " << vnodes.size() << " nodes (" << num_fixed_crt << " fixed) and " << velements.size() << " elements" << std::endl;
        throw std::runtime_error("Checkpoint mesh does not match");
    }

    reader.ReadIndexedBlocks(vnodes.size(), [this](size_t i, ChCheckpointReader& block) { vnodes[i]->LoadInternalState(block); });
    reader.ReadIndexedBlocks(velements.size(), [this](size_t i, ChCheckpointReader& block) { velements[i]->LoadInternalState(block); });
}

void ChMesh::Relax() {
    for (unsigned int i = 0; i < vnodes.size(); i++) {
        // "relaxes" the structure by setting all X0 = 0, and null speeds
        vnodes[i]->Relax();
    }
}

void ChMesh::ForceToRest() {
    for (unsigned int i = 0; i < vnodes.size(); i++) {
        // set null speeds, null accelerations
        vnodes[i]->ForceToRest();
    }
}

std::vector<unsigned int> ChMesh::AddAccumulators() {
    std::vector<unsigned int> indices(vnodes.size(), NO_ACCUMULATOR);
    for (size_t i = 0; i < vnodes.size(); i++) {
        if (auto xyz = std::dynamic_pointer_cast<ChNodeFEAxyz>(vnodes[i]))
            indices[i] = xyz->AddAccumulator();
        else if (auto xyzrot = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(vnodes[i]))
            indices[i] = xyzrot->AddAccumulator();
    }
    return indices;
}

void ChMesh::EmptyAccumulators(const std::vector<unsigned int>& indices) {
    assert(indices.size() == vnodes.size());
    for (size_t i = 0; i < vnodes.size(); i++) {
        if (indices[i] == NO_ACCUMULATOR)
            continue;
        if (auto xyz = std::dynamic_pointer_cast<ChNodeFEAxyz>(vnodes[i]))
            xyz->EmptyAccumulator(indices[i]);
        else if (auto xyzrot = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(vnodes[i]))
            xyzrot->EmptyAccumulator(indices[i]);
    }
}

void ChMesh::AddNode(std::shared_ptr<ChNodeFEAbase> node) {
    node->SetIndex(static_cast<unsigned int>(vnodes.size()) + 1);
    vnodes.push_back(node);

    // If the mesh is already added to a system, mark the system out-of-date and request initialization
    if (system) {
        SetInitializationPending();
        system->is_updated = false;
    }
}

void ChMesh::AddElement(std::shared_ptr<ChElementBase> elem) {
    velements.push_back(elem);

    // If the mesh is already added to a system, mark the system out-of-date and request initialization
    if (system) {
        SetInitializationPending();
        system->is_updated = false;
    }
}

void ChMesh::ClearElements() {
    velements.clear();
    vcontactsurfaces.clear();

    // If the mesh is already added to a system, mark the system out-of-date
    if (system) {
        system->is_updated = false;
    }
}

void ChMesh::ClearNodes() {
    velements.clear();
    vnodes.clear();
    vcontactsurfaces.clear();

    // If the mesh is already added to a system, mark the system out-of-date
    if (system) {
        system->is_updated = false;
    }
}

void ChMesh::AddContactSurface(std::shared_ptr<ChContactSurface> m_surf) {
    m_surf->SetPhysicsItem(this);
    vcontactsurfaces.push_back(m_surf);
}

void ChMesh::ClearContactSurfaces() {
    vcontactsurfaces.clear();
}

void ChMesh::AddMeshSurface(std::shared_ptr<ChMeshSurface> m_surf) {
    m_surf->SetMesh(this);
    vmeshsurfaces.push_back(m_surf);
}

/// This recomputes the number of DOFs, constraints, as well as state offsets of contained items
void ChMesh::Setup() {
    n_dofs = 0;
    n_dofs_w = 0;

    for (unsigned int i = 0; i < vnodes.size(); i++) {
        // Set node offsets in state vectors (based on the offsets of the containing mesh)
        vnodes[i]->NodeSetOffsetPosLevel(GetOffset_x() + n_dofs);
        vnodes[i]->NodeSetOffsetVelLevel(GetOffset_w() + n_dofs_w);

        // Count the actual degrees of freedom (consider only nodes that are not fixed)
        vnodes[i]->UpdateActiveCoords();
        if (!vnodes[i]->IsFixed()) {
            n_dofs += vnodes[i]->GetNumCoordsPosLevelActive();
            n_dofs_w += vnodes[i]->GetNumCoordsVelLevelActive();
        }
    }
}

// Updates all time-dependent variables, if any...
// Ex: maybe the elasticity can increase in time, etc.
void ChMesh::Update(double m_time, UpdateFlags update_flags) {
    // Parent class update
    ChIndexedNodes::Update(m_time, update_flags);

    const int n_elems = static_cast<int>(velements.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

#pragma omp parallel for schedule(static) num_threads(nthreads) if (n_elems >= kMeshParallelThreshold && nthreads > 1)
    for (int ie = 0; ie < n_elems; ie++) {
        //    - update auxiliary stuff, ex. update element's rotation matrices if corotational..
        velements[ie]->Update();
    }
}

void ChMesh::AddCollisionModelsToSystem(ChCollisionSystem* coll_sys) const {
    for (const auto& surf : vcontactsurfaces)
        surf->AddCollisionModelsToSystem(coll_sys);
}

void ChMesh::RemoveCollisionModelsFromSystem(ChCollisionSystem* coll_sys) const {
    for (const auto& surf : vcontactsurfaces)
        surf->RemoveCollisionModelsFromSystem(coll_sys);
}

void ChMesh::SyncCollisionModels() {
    for (const auto& surf : vcontactsurfaces)
        surf->SyncCollisionModels();
}

//// STATE BOOKKEEPING FUNCTIONS

void ChMesh::IntStateGather(const unsigned int off_x,
                            ChState& x,
                            const unsigned int off_v,
                            ChStateDelta& v,
                            double& T) {
    unsigned int local_off_x = 0;
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateGather(off_x + local_off_x, x, off_v + local_off_v, v, T);
            local_off_x += vnodes[j]->GetNumCoordsPosLevelActive();
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }

    T = GetChTime();
}

void ChMesh::IntStateScatter(const unsigned int off_x,
                             const ChState& x,
                             const unsigned int off_v,
                             const ChStateDelta& v,
                             const double T,
                             UpdateFlags update_flags) {
    unsigned int local_off_x = 0;
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateScatter(off_x + local_off_x, x, off_v + local_off_v, v, T);
            local_off_x += vnodes[j]->GetNumCoordsPosLevelActive();
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }

    Update(T, update_flags);
}

void ChMesh::IntStateGatherAcceleration(const unsigned int off_a, ChStateDelta& a) {
    unsigned int local_off_a = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateGatherAcceleration(off_a + local_off_a, a);
            local_off_a += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

void ChMesh::IntStateScatterAcceleration(const unsigned int off_a, const ChStateDelta& a) {
    unsigned int local_off_a = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateScatterAcceleration(off_a + local_off_a, a);
            local_off_a += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

void ChMesh::IntStateIncrement(const unsigned int off_x,
                               ChState& x_new,
                               const ChState& x,
                               const unsigned int off_v,
                               const ChStateDelta& Dv) {
    unsigned int local_off_x = 0;
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateIncrement(off_x + local_off_x, x_new, x, off_v + local_off_v, Dv);
            local_off_x += vnodes[j]->GetNumCoordsPosLevelActive();
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
    for (unsigned int ie = 0; ie < velements.size(); ie++) {
        velements[ie]->EleDoIntegration();
    }
}

void ChMesh::IntStateGetIncrement(const unsigned int off_x,
                                  const ChState& x_new,
                                  const ChState& x,
                                  const unsigned int off_v,
                                  ChStateDelta& Dv) {
    unsigned int local_off_x = 0;
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntStateGetIncrement(off_x + local_off_x, x_new, x, off_v + local_off_v, Dv);
            local_off_x += vnodes[j]->GetNumCoordsPosLevelActive();
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

void ChMesh::IntStateOnEndStep(double T) {
    for (int ie = 0; ie < velements.size(); ie++) {
        velements[ie]->ElementUpdateEndStep(T);
    }
}

void ChMesh::IntLoadResidual_F_applied(const unsigned int off, ChVectorDynamic<>& R, const double c) {
    // Loads applied on the nodes only (no element internal forces, no gravity)
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntLoadResidual_F_applied(off + local_off_v, R, c);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

void ChMesh::IntLoadResidual_F(const unsigned int off, ChVectorDynamic<>& R, const double c) {
    // nodes applied forces
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntLoadResidual_F(off + local_off_v, R, c);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }

    const int n_elems = static_cast<int>(velements.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;
    const bool use_parallel = (n_elems >= kMeshParallelThreshold && nthreads > 1);

    const bool do_gravity = (automatic_gravity_load && system != nullptr);
    const ChVector3d g_acc = do_gravity ? system->GetGravitationalAcceleration() : VNULL;

    if (!use_parallel) {
        // elements internal forces, then gravity forces (matches parallel scatter order bit-for-bit)
        timer_internal_forces.start();
        for (int ie = 0; ie < n_elems; ie++) {
            velements[ie]->EleIntLoadResidual_F(R, c);
        }
        if (do_gravity) {
            for (int ie = 0; ie < n_elems; ie++) {
                velements[ie]->EleIntLoadResidual_F_gravity(R, g_acc, c);
            }
        }
        timer_internal_forces.stop();
        ncalls_internal_forces++;
    } else {
        // Reuse thread-local buffers across residual evaluations to avoid per-step heap churn
        // and atomic std::shared_ptr reference-count traffic. Rebuilt each call so stale pointers
        // are never retained if elements change or multiple meshes are evaluated on the same thread.
        thread_local std::vector<ChElementGeneric*> generic_elems;
        thread_local std::vector<int> element_dof_offsets;
        thread_local std::vector<double> elem_buffer;
        thread_local std::vector<double> grav_buffer;

        generic_elems.clear();
        generic_elems.reserve(n_elems);
        element_dof_offsets.resize(n_elems + 1);
        element_dof_offsets[0] = 0;

        bool all_generic = true;
        for (int ie = 0; ie < n_elems; ++ie) {
            auto* elem = dynamic_cast<ChElementGeneric*>(velements[ie].get());
            if (!elem) {
                all_generic = false;
                break;
            }
            generic_elems.push_back(elem);
            element_dof_offsets[ie + 1] = element_dof_offsets[ie] + static_cast<int>(elem->GetNumCoordsPosLevel());
        }

        if (all_generic) {
            const size_t total_dofs = static_cast<size_t>(element_dof_offsets[n_elems]);
            elem_buffer.resize(total_dofs);
            if (do_gravity) {
                grav_buffer.resize(total_dofs);
            }

            // Capture raw pointers on the master thread so OpenMP workers do not index their own empty thread_local vectors.
            ChElementGeneric* const* elems_ptr = generic_elems.data();
            const int* offsets_ptr = element_dof_offsets.data();
            double* buf_ptr = elem_buffer.data();
            double* gbuf_ptr = do_gravity ? grav_buffer.data() : nullptr;

            // Evaluate internal and gravity forces in a single parallel region, storing them
            // separately so the deterministic scatter matches serial (R + Fi*c) + Fg*c bit-for-bit.
            timer_internal_forces.start();
#pragma omp parallel num_threads(nthreads)
            {
                ChVectorDynamic<> Fi_local;
                ChVectorDynamic<> Fg_local;
#pragma omp for schedule(static)
                for (int ie = 0; ie < n_elems; ie++) {
                    ChElementGeneric* elem = elems_ptr[ie];
                    const unsigned int ncoords = elem->GetNumCoordsPosLevel();
                    Fi_local.resize(ncoords);
                    elem->ComputeInternalForces(Fi_local);
                    elem->MarkForcesUpToDate();
                    Fi_local *= c;
                    std::copy_n(Fi_local.data(), ncoords, buf_ptr + offsets_ptr[ie]);
                    if (do_gravity) {
                        Fg_local.resize(ncoords);
                        elem->ComputeGravityForces(Fg_local, g_acc);
                        Fg_local *= c;
                        std::copy_n(Fg_local.data(), ncoords, gbuf_ptr + offsets_ptr[ie]);
                    }
                }
            }
            for (int ie = 0; ie < n_elems; ++ie) {
                ChElementGeneric* elem = generic_elems[ie];
                const double* fi = elem_buffer.data() + element_dof_offsets[ie];
                unsigned int stride = 0;
                const unsigned int nnodes = elem->GetNumNodes();
                for (unsigned int in = 0; in < nnodes; ++in) {
                    const auto& node = elem->GetNode(in);
                    const unsigned int node_dofs = elem->GetNodeNumCoordsPosLevelActive(in);
                    if (!node->IsFixed()) {
                        const unsigned int vel_off = node->NodeGetOffsetVelLevel();
                        for (unsigned int j = 0; j < node_dofs; ++j)
                            R(vel_off + j) += fi[stride + j];
                    }
                    stride += elem->GetNodeNumCoordsPosLevel(in);
                }
            }
            if (do_gravity) {
                for (int ie = 0; ie < n_elems; ++ie) {
                    ChElementGeneric* elem = generic_elems[ie];
                    const double* fg = grav_buffer.data() + element_dof_offsets[ie];
                    unsigned int stride = 0;
                    const unsigned int nnodes = elem->GetNumNodes();
                    for (unsigned int in = 0; in < nnodes; ++in) {
                        const auto& node = elem->GetNode(in);
                        const unsigned int node_dofs = elem->GetNodeNumCoordsPosLevelActive(in);
                        if (!node->IsFixed()) {
                            const unsigned int vel_off = node->NodeGetOffsetVelLevel();
                            for (unsigned int j = 0; j < node_dofs; ++j)
                                R(vel_off + j) += fg[stride + j];
                        }
                        stride += elem->GetNodeNumCoordsPosLevel(in);
                    }
                }
            }
            timer_internal_forces.stop();
            ncalls_internal_forces++;
        } else {
            // Fallback for custom ChElementBase subclasses overriding EleIntLoadResidual_* directly:
            // per-thread buffers summed in fixed ascending thread-id order.
            std::vector<ChVectorDynamic<double>> thread_R(nthreads, ChVectorDynamic<double>::Zero(R.size()));

            timer_internal_forces.start();
#pragma omp parallel for schedule(static) num_threads(nthreads)
            for (int ie = 0; ie < n_elems; ie++) {
                const int tid = ChOMP::GetThreadNum();
                velements[ie]->EleIntLoadResidual_F(thread_R[tid], c);
                if (do_gravity) {
                    velements[ie]->EleIntLoadResidual_F_gravity(thread_R[tid], g_acc, c);
                }
            }
            for (int t = 0; t < nthreads; ++t)
                R += thread_R[t];
            timer_internal_forces.stop();
            ncalls_internal_forces++;
        }
    }

    // nodes gravity forces
    local_off_v = 0;
    if (do_gravity) {
        for (int in = 0; in < static_cast<int>(vnodes.size()); in++) {
            if (!vnodes[in]->IsFixed()) {
                const ChNodeFEAbase* raw_node = vnodes[in].get();
                if (const auto* mnode = dynamic_cast<const ChNodeFEAxyz*>(raw_node)) {
                    ChVector3d fg = c * mnode->GetMass() * g_acc;
                    R.segment(off + local_off_v, 3) += fg.eigen();
                } else if (const auto* mnode = dynamic_cast<const ChNodeFEAxyzrot*>(raw_node)) {
                    // ChNodeFEAxyzrot does not inherit from ChNodeFEAxyz, so handle it separately.
                    ChVector3d fg = c * mnode->GetMass() * g_acc;
                    R.segment(off + local_off_v, 3) += fg.eigen();
                }
                local_off_v += vnodes[in]->GetNumCoordsVelLevelActive();
            }
        }
    }
}

void ChMesh::ComputeMassProperties(double& mass,           // ChMesh object mass
                                   ChVector3d& com,        // ChMesh center of gravity
                                   ChMatrix33<>& inertia)  // ChMesh inertia tensor
{
    // Elements need their precomputed data (phase 1 initialization) to provide mass properties. This also lumps the
    // element masses at the nodes (m_TotalMass), including elements without their own ComputeNodalMass.
    InitializePhase(InitPhase::STRUCTURE);

    mass = 0;
    com = ChVector3d(0);
    inertia = ChMatrix33<>(1);

    ChVector3d mmass_weighted_radius(0);
    double mJxx = 0;
    double mJyy = 0;
    double mJzz = 0;
    double mJxy = 0;
    double mJyz = 0;
    double mJxz = 0;

    // Loop over all the nodes of the mesh to obtain total object mass.
    // GetMass() will get the atomic mass attached at the node;
    // m_TotalMass is the accumulative equivalent mass lumped at the node from its associated elements.
    for (auto& node : vnodes) {
        if (auto xyz = std::dynamic_pointer_cast<ChNodeFEAxyz>(node)) {
            double mm = xyz->GetMass() + xyz->m_TotalMass;
            mass += mm;
            mmass_weighted_radius += mm * xyz->GetPos();
            mJxx += mm * (xyz->GetPos().y() * xyz->GetPos().y() + xyz->GetPos().z() * xyz->GetPos().z());
            mJyy += mm * (xyz->GetPos().x() * xyz->GetPos().x() + xyz->GetPos().z() * xyz->GetPos().z());
            mJzz += mm * (xyz->GetPos().x() * xyz->GetPos().x() + xyz->GetPos().y() * xyz->GetPos().y());
            mJxy += mm * xyz->GetPos().x() * xyz->GetPos().y();
            mJyz += mm * xyz->GetPos().y() * xyz->GetPos().z();
            mJxz += mm * xyz->GetPos().x() * xyz->GetPos().z();
        }
        if (auto xyzrot = std::dynamic_pointer_cast<ChNodeFEAxyzrot>(node)) {
            double mm = xyzrot->GetMass() + xyzrot->m_TotalMass;
            mass += mm;
            mmass_weighted_radius += mm * xyzrot->GetPos();
            mJxx += mm * (xyzrot->GetPos().y() * xyzrot->GetPos().y() + xyzrot->GetPos().z() * xyzrot->GetPos().z());
            mJyy += mm * (xyzrot->GetPos().x() * xyzrot->GetPos().x() + xyzrot->GetPos().z() * xyzrot->GetPos().z());
            mJzz += mm * (xyzrot->GetPos().x() * xyzrot->GetPos().x() + xyzrot->GetPos().y() * xyzrot->GetPos().y());
            mJxy += mm * xyzrot->GetPos().x() * xyzrot->GetPos().y();
            mJyz += mm * xyzrot->GetPos().y() * xyzrot->GetPos().z();
            mJxz += mm * xyzrot->GetPos().x() * xyzrot->GetPos().z();
        }
    }

    if (mass)
        com = mmass_weighted_radius / mass;

    // Using the lumped mass approximation to calculate the inertia tensor.
    // Note: the inertia of the cross sections of the associated elements at the nodes
    // are neglected here for the sake of the conciseness of code implementation.
    inertia(0, 0) = mJxx;
    inertia(0, 1) = -mJxy;
    inertia(0, 2) = -mJxz;
    inertia(1, 0) = -mJxy;
    inertia(1, 1) = mJyy;
    inertia(1, 2) = -mJyz;
    inertia(2, 0) = -mJxz;
    inertia(2, 1) = -mJyz;
    inertia(2, 2) = mJzz;
}

ChMassProperties ChMesh::ComputeMassProperties() {
    ChMassProperties mp;
    ComputeMassProperties(mp.mass, mp.com, mp.inertia);
    return mp;
}

void ChMesh::IntLoadResidual_Mv(const unsigned int off,      ///< offset in R residual
                                ChVectorDynamic<>& R,        ///< result: the R residual, R += c*M*v
                                const ChVectorDynamic<>& w,  ///< the w vector
                                const double c               ///< a scaling factor
) {
    // nodal masses
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntLoadResidual_Mv(off + local_off_v, R, w, c);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }

    // internal masses
    const int n_elems = static_cast<int>(velements.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

    if (n_elems < kMeshParallelThreshold || nthreads <= 1) {
        for (int ie = 0; ie < n_elems; ie++) {
            velements[ie]->EleIntLoadResidual_Mv(R, w, c);
        }
    } else if (AllElementsGeneric(velements)) {
        std::vector<size_t> elem_offsets;
        BuildElementDofOffsets(velements, elem_offsets);
        std::vector<double> mv_buffer(elem_offsets.back());

#pragma omp parallel num_threads(nthreads)
        {
            ChMatrixDynamic<> Mi_local;
            ChVectorDynamic<> mqi_local;
            ChVectorDynamic<> Fi_local;
#pragma omp for schedule(dynamic, 4)
            for (int ie = 0; ie < n_elems; ie++) {
                const auto& elem = velements[ie];
                const unsigned int ncoords = elem->GetNumCoordsPosLevel();
                Mi_local.setZero(ncoords, ncoords);
                elem->ComputeMmatrixGlobal(Mi_local);

                mqi_local.setZero(ncoords);
                unsigned int stride = 0;
                const unsigned int nnodes = elem->GetNumNodes();
                for (unsigned int in = 0; in < nnodes; ++in) {
                    const auto& node = elem->GetNode(in);
                    const unsigned int node_dofs = elem->GetNodeNumCoordsPosLevelActive(in);
                    if (!node->IsFixed()) {
                        mqi_local.segment(stride, node_dofs) = w.segment(node->NodeGetOffsetVelLevel(), node_dofs);
                    }
                    stride += elem->GetNodeNumCoordsPosLevel(in);
                }

                Fi_local.resize(ncoords);
                Fi_local.noalias() = c * Mi_local * mqi_local;
                std::copy_n(Fi_local.data(), ncoords, mv_buffer.data() + elem_offsets[ie]);
            }
        }
        ScatterElementContributions(velements, elem_offsets, mv_buffer, R);
    } else {
        std::vector<ChVectorDynamic<double>> thread_R(nthreads, ChVectorDynamic<double>::Zero(R.size()));
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int ie = 0; ie < n_elems; ie++) {
            velements[ie]->EleIntLoadResidual_Mv(thread_R[ChOMP::GetThreadNum()], w, c);
        }
        for (int t = 0; t < nthreads; ++t)
            R += thread_R[t];
    }
}

void ChMesh::IntLoadLumpedMass_Md(const unsigned int off, ChVectorDynamic<>& Md, double& err, const double c) {
    // nodal masses
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntLoadLumpedMass_Md(off + local_off_v, Md, err, c);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }

    // internal masses
    for (unsigned int ie = 0; ie < velements.size(); ie++) {
        velements[ie]->EleIntLoadLumpedMass_Md(Md, err, c);
    }
}

void ChMesh::IntToDescriptor(const unsigned int off_v,
                             const ChStateDelta& v,
                             const ChVectorDynamic<>& R,
                             const unsigned int off_L,
                             const ChVectorDynamic<>& L,
                             const ChVectorDynamic<>& Qc) {
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntToDescriptor(off_v + local_off_v, v, R);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

void ChMesh::IntFromDescriptor(const unsigned int off_v,
                               ChStateDelta& v,
                               const unsigned int off_L,
                               ChVectorDynamic<>& L) {
    unsigned int local_off_v = 0;
    for (unsigned int j = 0; j < vnodes.size(); j++) {
        if (!vnodes[j]->IsFixed()) {
            vnodes[j]->NodeIntFromDescriptor(off_v + local_off_v, v);
            local_off_v += vnodes[j]->GetNumCoordsVelLevelActive();
        }
    }
}

//// SOLVER FUNCTIONS

void ChMesh::InjectKRMMatrices(ChSystemDescriptor& descriptor) {
    for (unsigned int ie = 0; ie < velements.size(); ie++)
        velements[ie]->InjectKRMMatrices(descriptor);
}

void ChMesh::LoadKRMMatrices(double Kfactor, double Rfactor, double Mfactor) {
    const int n_elems = static_cast<int>(velements.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

    timer_KRMload.start();
#pragma omp parallel for num_threads(nthreads) if (n_elems >= kMeshParallelThreshold && nthreads > 1)
    for (int ie = 0; ie < n_elems; ie++)
        velements[ie]->LoadKRMMatrices(Kfactor, Rfactor, Mfactor);
    timer_KRMload.stop();
    ncalls_KRMload++;
}

void ChMesh::VariablesFbReset() {
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->VariablesFbReset();
}

void ChMesh::VariablesFbLoadForces(double factor) {
    // applied nodal forces
    for (unsigned int in = 0; in < vnodes.size(); in++)
        vnodes[in]->VariablesFbLoadForces(factor);

    // internal forces
    for (unsigned int ie = 0; ie < velements.size(); ie++)
        velements[ie]->VariablesFbLoadInternalForces(factor);
}

void ChMesh::VariablesQbLoadSpeed() {
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->VariablesQbLoadSpeed();
}

void ChMesh::VariablesFbIncrementMq() {
    // nodal masses
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->VariablesFbIncrementMq();

    // internal masses
    for (unsigned int ie = 0; ie < velements.size(); ie++)
        velements[ie]->VariablesFbIncrementMq();
}

void ChMesh::VariablesQbSetSpeed(double step) {
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->VariablesQbSetSpeed(step);
}

void ChMesh::VariablesQbIncrementPosition(double step) {
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->VariablesQbIncrementPosition(step);
}

void ChMesh::InjectVariables(ChSystemDescriptor& descriptor) {
    for (unsigned int ie = 0; ie < vnodes.size(); ie++)
        vnodes[ie]->InjectVariables(descriptor);
}

}  // end namespace fea
}  // end namespace chrono
