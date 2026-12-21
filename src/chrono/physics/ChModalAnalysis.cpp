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

#include <stdexcept>

#include "chrono/physics/ChModalAnalysis.h"
#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/physics/ChAssembly.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/utils/ChConstants.h"

namespace chrono {

namespace {

// Build the mass matrix of the assembly, in the velocity-level coordinates of its active variables, as the modal
// analysis of the assembly does. This loads the KRM blocks of the assembly's items and sets the offsets of their
// variables in a separate descriptor; the system recomputes both at its next solve.
void BuildAssemblyMassMatrix(const ChAssembly& assembly, ChSparseMatrix& M) {
    ChAssembly* assembly_nonconst = const_cast<ChAssembly*>(&assembly);

    ChSystemDescriptor temp_descriptor;
    temp_descriptor.BeginInsertion();
    assembly_nonconst->InjectVariables(temp_descriptor);
    assembly_nonconst->InjectKRMMatrices(temp_descriptor);
    temp_descriptor.EndInsertion();

    int n_vars = temp_descriptor.CountActiveVariables();

    assembly_nonconst->LoadKRMMatrices(0.0, 0.0, 1.0);
    temp_descriptor.SetMassFactor(1.0);

    ChSparsityPatternLearner M_spl(n_vars, n_vars);
    temp_descriptor.PasteMassKRMMatrixInto(M_spl, 0, 0);
    M.resize(n_vars, n_vars);
    M_spl.Apply(M);
    M.setZeroValues();
    temp_descriptor.PasteMassKRMMatrixInto(M, 0, 0);
}

}  // namespace

int ChModalAnalysis::GetNumRequestedModes() const {
    int num_modes = 0;
    for (const auto& span : m_freq_spans)
        num_modes += span.num_modes;

    return num_modes;
}

void ChModalAnalysis::ComputeModalMasses(const ChSparseMatrix& M, const ChMatrixDynamic<double>& modes, ChVectorDynamic<double>& masses) {
    if (modes.rows() < M.rows())
        throw std::invalid_argument("ComputeModalMasses: mode shapes have fewer rows than the mass matrix");

    masses.resize(modes.cols());
    for (int k = 0; k < modes.cols(); k++) {
        ChVectorDynamic<double> phi = modes.col(k).topRows(M.rows());
        masses(k) = phi.dot(M * phi);
    }
}

void ChModalAnalysis::ComputeModalMasses(const ChSparseMatrix& M, const ChMatrixDynamic<std::complex<double>>& modes, ChVectorDynamic<double>& masses) {
    if (modes.rows() < M.rows())
        throw std::invalid_argument("ComputeModalMasses: mode shapes have fewer rows than the mass matrix");

    // Re(phi^H * M * phi) = a^T * M * a + b^T * M * b for phi = a + i*b
    masses.resize(modes.cols());
    for (int k = 0; k < modes.cols(); k++) {
        ChVectorDynamic<double> a = modes.col(k).topRows(M.rows()).real();
        ChVectorDynamic<double> b = modes.col(k).topRows(M.rows()).imag();
        masses(k) = a.dot(M * a) + b.dot(M * b);
    }
}

void ChModalAnalysis::ComputeModalMasses(const ChAssembly& assembly, const ChMatrixDynamic<double>& modes, ChVectorDynamic<double>& masses) {
    ChSparseMatrix M;
    BuildAssemblyMassMatrix(assembly, M);
    ComputeModalMasses(M, modes, masses);
}

void ChModalAnalysis::ComputeModalMasses(const ChAssembly& assembly, const ChMatrixDynamic<std::complex<double>>& modes, ChVectorDynamic<double>& masses) {
    ChSparseMatrix M;
    BuildAssemblyMassMatrix(assembly, M);
    ComputeModalMasses(M, modes, masses);
}

std::list<std::pair<int, double>> ChModalAnalysis::GetRequests() const {
    std::list<std::pair<int, double>> requests;
    for (const auto& span : m_freq_spans)
        requests.push_back({span.num_modes, CH_2PI * span.freq});

    return requests;
}

void ChModalAnalysis::LoadMatrices(const ChAssembly& assembly, ChSparseMatrix& K, ChSparseMatrix* R, ChSparseMatrix& M, ChSparseMatrix& Cq) const {
    // Building the matrices loads the KRM blocks and constraint Jacobians of the assembly's items, and the separate
    // descriptor sets the offsets of their variables and constraints. The system recomputes all of these at its next
    // solve; nothing else in the assembly changes.
    ChAssembly* assembly_nonconst = const_cast<ChAssembly*>(&assembly);

    m_timer_matrix_assembly.start();

    ChSystemDescriptor temp_descriptor;
    temp_descriptor.BeginInsertion();
    assembly_nonconst->InjectVariables(temp_descriptor);
    assembly_nonconst->InjectKRMMatrices(temp_descriptor);
    assembly_nonconst->InjectConstraints(temp_descriptor);
    temp_descriptor.EndInsertion();

    const int n_vars = temp_descriptor.CountActiveVariables();
    const int n_constr = temp_descriptor.CountActiveConstraints();

    // Stiffness, damping and mass matrix have the same sparsity pattern
    ChSparsityPatternLearner KRM_spl(n_vars, n_vars);
    ChSparsityPatternLearner Cq_spl(n_constr, n_vars);
    temp_descriptor.PasteMassKRMMatrixInto(KRM_spl);
    temp_descriptor.PasteConstraintsJacobianMatrixInto(Cq_spl);

    // Load one of the three matrices, selected by the factors
    auto load = [&](ChSparseMatrix& matrix, double K_factor, double R_factor, double M_factor) {
        matrix.resize(n_vars, n_vars);
        KRM_spl.Apply(matrix);
        assembly_nonconst->LoadKRMMatrices(K_factor, R_factor, M_factor);
        temp_descriptor.SetMassFactor(M_factor);
        temp_descriptor.PasteMassKRMMatrixInto(matrix);
        matrix.makeCompressed();
    };
    load(K, 1.0, 0.0, 0.0);
    if (R)
        load(*R, 0.0, 1.0, 0.0);
    load(M, 0.0, 0.0, 1.0);

    Cq.resize(n_constr, n_vars);
    Cq_spl.Apply(Cq);
    assembly_nonconst->LoadConstraintJacobians();
    temp_descriptor.PasteConstraintsJacobianMatrixInto(Cq);
    Cq.makeCompressed();

    m_timer_matrix_assembly.stop();
}

}  // namespace chrono
