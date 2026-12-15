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
// Unit test for ChKRMBlock::PasteMatrixInto across ChSparsityPatternLearner,
// compressed CSR sparse matrices, and uncompressed fallback sparse matrices.
//
// =============================================================================

#include "chrono/core/ChSparsityPatternLearner.h"
#include "chrono/solver/ChKRMBlock.h"
#include "chrono/solver/ChVariablesGeneric.h"

#include "gtest/gtest.h"

using namespace chrono;

TEST(ChKRMBlock, paste_matrix_compressed_uncompressed_and_learner) {
    ChVariablesGeneric v0(3);
    ChVariablesGeneric v_disabled(2);
    ChVariablesGeneric v1(4);

    v0.SetOffset(1);
    v_disabled.SetDisabled(true);
    v_disabled.SetOffset(99);
    v1.SetOffset(5);

    ChKRMBlock krm({&v0, &v_disabled, &v1});
    ChMatrixDynamic<>& B = krm.GetMatrix();
    ASSERT_EQ(B.rows(), 9);
    ASSERT_EQ(B.cols(), 9);
    for (int r = 0; r < 9; ++r) {
        for (int c = 0; c < 9; ++c) {
            B(r, c) = 1.0 + 10.0 * r + 0.1 * c;
        }
    }

    const int dim = 14;
    const unsigned int start_row = 2;
    const unsigned int start_col = 3;

    // 1) Sparsity pattern learner + compressed fast path
    ChSparsityPatternLearner learner(dim, dim);
    krm.PasteMatrixInto(learner, start_row, start_col, 1.0, false);

    ChSparseMatrix mat_comp(dim, dim);
    learner.Apply(mat_comp);
    // Reserve via learner leaves Eigen SparseMatrix uncompressed; fill once and compress (as ChDirectSolverLS::Setup
    // does on the first step) before verifying the compressed CSR fast path preserves compressed storage.
    krm.PasteMatrixInto(mat_comp, start_row, start_col, 1.0, true);
    mat_comp.makeCompressed();
    mat_comp.setZeroValues();
    ASSERT_TRUE(mat_comp.isCompressed());

    krm.PasteMatrixInto(mat_comp, start_row, start_col, 2.5, true);
    EXPECT_TRUE(mat_comp.isCompressed());

    krm.PasteMatrixInto(mat_comp, start_row, start_col, -0.5, false);
    EXPECT_TRUE(mat_comp.isCompressed());

    // 2) Uncompressed fallback path (starts empty)
    ChSparseMatrix mat_uncomp(dim, dim);
    krm.PasteMatrixInto(mat_uncomp, start_row, start_col, 2.5, true);
    krm.PasteMatrixInto(mat_uncomp, start_row, start_col, -0.5, false);

    // Analytic dense reference: net scale factor = 2.5 - 0.5 = 2.0 on active blocks (v0: 3 DOF at 1, v1: 4 DOF at 5)
    ChMatrixDynamic<> ref = ChMatrixDynamic<>::Zero(dim, dim);
    const unsigned int block_local_off[2] = {0, 5};
    const unsigned int block_global_off[2] = {1, 5};
    const unsigned int block_dof[2] = {3, 4};

    for (int bi = 0; bi < 2; ++bi) {
        for (int bj = 0; bj < 2; ++bj) {
            for (unsigned int r = 0; r < block_dof[bi]; ++r) {
                for (unsigned int c = 0; c < block_dof[bj]; ++c) {
                    ref(start_row + block_global_off[bi] + r, start_col + block_global_off[bj] + c) =
                        2.0 * B(block_local_off[bi] + r, block_local_off[bj] + c);
                }
            }
        }
    }

    ChMatrixDynamic<> dense_comp = mat_comp;
    ChMatrixDynamic<> dense_uncomp = mat_uncomp;
    for (int r = 0; r < dim; ++r) {
        for (int c = 0; c < dim; ++c) {
            EXPECT_NEAR(dense_comp(r, c), ref(r, c), 1e-13) << "(" << r << "," << c << ")";
            EXPECT_NEAR(dense_uncomp(r, c), ref(r, c), 1e-13) << "(" << r << "," << c << ")";
        }
    }
}
