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

#include <vector>

#include "chrono/fea/ChElementGeneric.h"
#include "chrono/physics/ChLoadable.h"
#include "chrono/physics/ChLoad.h"
#include "chrono/fea/ChLoaderGravity.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"

namespace chrono {
namespace fea {

void ChElementGeneric::Update() {
    m_forces_up_to_date = false;
}

void ChElementGeneric::EleIntLoadResidual_F(ChVectorDynamic<>& R, const double c) {
    ChVectorDynamic<> Fi(GetNumCoordsPosLevel());
    ComputeInternalForces(Fi);
    m_forces_up_to_date = true;
    Fi *= c;

    //// Attention: this is called from within a parallel OMP for loop.
    //// Must use atomic increment when updating the global vector R.

    unsigned int stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        unsigned int node_dofs = GetNodeNumCoordsPosLevelActive(in);
        if (!GetNode(in)->IsFixed()) {
            for (unsigned int j = 0; j < node_dofs; j++)
#pragma omp atomic
                R(GetNode(in)->NodeGetOffsetVelLevel() + j) += Fi(stride + j);
        }
        stride += GetNodeNumCoordsPosLevel(in);
    }
    // std::cout << "EleIntLoadResidual_F , R=" << R << std::endl;
}

void ChElementGeneric::EleIntLoadResidual_Mv(ChVectorDynamic<>& R, const ChVectorDynamic<>& w, const double c) {
    ChMatrixDynamic<> Mi(GetNumCoordsPosLevel(), GetNumCoordsPosLevel());
    ComputeMmatrixGlobal(Mi);

    ChVectorDynamic<> mqi(GetNumCoordsPosLevel());
    mqi.setZero();
    unsigned int stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        unsigned int node_dofs = GetNodeNumCoordsPosLevelActive(in);
        if (!GetNode(in)->IsFixed()) {
            mqi.segment(stride, node_dofs) = w.segment(GetNode(in)->NodeGetOffsetVelLevel(), node_dofs);
        }
        stride += GetNodeNumCoordsPosLevel(in);
    }

    ChVectorDynamic<> Fi = c * Mi * mqi;

    stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        unsigned int node_dofs = GetNodeNumCoordsPosLevelActive(in);
        if (!GetNode(in)->IsFixed())
            R.segment(GetNode(in)->NodeGetOffsetVelLevel(), node_dofs) += Fi.segment(stride, node_dofs);
        stride += GetNodeNumCoordsPosLevel(in);
    }
}

void ChElementGeneric::EleIntLoadLumpedMass_Md(ChVectorDynamic<>& Md, double& error, const double c) {
    ChMatrixDynamic<> Mi(GetNumCoordsPosLevel(), GetNumCoordsPosLevel());
    ComputeMmatrixGlobal(Mi);

    // Diagonal scaling (HRZ, Hinton, Rock and Zienkiewicz, 1976): the diagonal of the mass matrix is scaled so that
    // the lumped translational masses sum to the translational mass of the element, i.e. the sum of all entries of the
    // mass matrix for the translational coordinates of one direction. The same factor applies to the other coordinates
    // of the nodes (rotations, ANCF gradients, ...). The three translational coordinates of a node get the same mass,
    // so that the result does not depend on the orientation of the element. Unlike the plain diagonal, this preserves
    // the mass of elements with a consistent mass matrix, and unlike row-sum lumping, it gives positive masses also for
    // quadratic elements. A diagonal mass matrix with isotropic nodal masses is left unchanged. The translational
    // coordinates are the first three coordinates of the ChNodeFEAxyz (and derived ANCF) and ChNodeFEAxyzrot nodes.
    ChVectorDynamic<> dMi = Mi.diagonal();

    std::vector<unsigned int> trans_offsets;
    unsigned int stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        auto node = GetNode(in).get();
        if (GetNodeNumCoordsPosLevel(in) >= 3 && (dynamic_cast<ChNodeFEAxyz*>(node) || dynamic_cast<ChNodeFEAxyzrot*>(node)))
            trans_offsets.push_back(stride);
        stride += GetNodeNumCoordsPosLevel(in);
    }

    double trans_mass = 0;
    double trans_diag = 0;
    for (auto oi : trans_offsets) {
        for (unsigned int k = 0; k < 3; k++) {
            trans_diag += Mi(oi + k, oi + k);
            for (auto oj : trans_offsets)
                trans_mass += Mi(oi + k, oj + k);
        }
    }

    if (trans_mass > 0 && trans_diag > 0) {
        dMi *= trans_mass / trans_diag;
        for (auto oi : trans_offsets)
            dMi.segment(oi, 3).setConstant(dMi.segment(oi, 3).mean());
    }
    dMi *= c;

    // The lumping is exact only for a diagonal mass matrix: add the norm of the neglected off-diagonal part
    Mi.diagonal().setZero();
    error += Mi.norm();

    stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        unsigned int node_dofs = GetNodeNumCoordsPosLevelActive(in);
        if (!GetNode(in)->IsFixed())
            Md.segment(GetNode(in)->NodeGetOffsetVelLevel(), node_dofs) += dMi.segment(stride, node_dofs);
        stride += GetNodeNumCoordsPosLevel(in);
    }
}

void ChElementGeneric::EleIntLoadResidual_F_gravity(ChVectorDynamic<>& R, const ChVector3d& G_acc, const double c) {
    ChVectorDynamic<> Fg(GetNumCoordsPosLevel());
    ComputeGravityForces(Fg, G_acc);
    Fg *= c;

    //// Attention: this is called from within a parallel OMP for loop.
    //// Must use atomic increment when updating the global vector R.

    unsigned int stride = 0;
    for (unsigned int in = 0; in < GetNumNodes(); in++) {
        unsigned int node_dofs = GetNodeNumCoordsPosLevelActive(in);
        if (!GetNode(in)->IsFixed()) {
            for (unsigned int j = 0; j < node_dofs; j++)
#pragma omp atomic
                R(GetNode(in)->NodeGetOffsetVelLevel() + j) += Fg(stride + j);
        }
        stride += GetNodeNumCoordsPosLevel(in);
    }
}

// A default fall-back implementation of the ComputeGravityForces that will work for all elements inherited from
// ChLoadableUVW and with nonzero GetDensity().
void ChElementGeneric::ComputeGravityForces(ChVectorDynamic<>& Fg, const ChVector3d& G_acc) {
    Fg.setZero();

    // A null deleter: this is a hack to wrap "this" raw ptr, because the ChLoaderGravity needs it as a shared pointer
    std::shared_ptr<ChElementGeneric> this_wrapper{this, [](ChElementGeneric*) {}};

    if (auto loadable = std::dynamic_pointer_cast<ChLoadableUVW>(this_wrapper)) {
        if (G_acc != VNULL) {
            auto gravity_loader = chrono_types::make_shared<fea::ChLoaderGravity>(loadable);
            gravity_loader->SetGravitationalAcceleration(G_acc);
            gravity_loader->SetNumIntPoints(1);  //// TODO n. gauss points as parameter?
            auto gravity_load = chrono_types::make_shared<ChLoad>(gravity_loader);
            if (loadable->GetDensity()) {
                // temporary set loader target and compute generalized forces term
                gravity_load->ComputeQ(nullptr, nullptr);
                Fg = gravity_loader->Q;
            }
        }
    }
}

void ChElementGeneric::ComputeMmatrixGlobal(ChMatrixRef M) {
    ComputeKRMmatricesGlobal(M, 0, 0, 1.0);
}

void ChElementGeneric::InjectKRMMatrices(ChSystemDescriptor& descriptor) {
    descriptor.InsertKRMBlock(&Kmatr);
}

void ChElementGeneric::LoadKRMMatrices(double Kfactor, double Rfactor, double Mfactor) {
    ChMatrixDynamic<>& H = Kmatr.GetMatrix();

    if (Kfactor == 0 && Rfactor == 0) {
        ComputeMmatrixGlobal(H);
        H *= Mfactor;
        return;
    }

    // The time integrators and static analyses load the internal forces before the matrices, but other analyses may not
    if (!m_forces_up_to_date) {
        ChVectorDynamic<> Fi(GetNumCoordsPosLevel());
        ComputeInternalForces(Fi);
        m_forces_up_to_date = true;
    }

    ComputeKRMmatricesGlobal(H, Kfactor, Rfactor, Mfactor);
}

void ChElementGeneric::VariablesFbLoadInternalForces(double factor) {
    throw(std::runtime_error("ChElementGeneric::VariablesFbLoadInternalForces is deprecated"));
}

void ChElementGeneric::VariablesFbIncrementMq() {
    throw(std::runtime_error("ChElementGeneric::VariablesFbIncrementMq is deprecated"));
}

}  // end namespace fea
}  // end namespace chrono
