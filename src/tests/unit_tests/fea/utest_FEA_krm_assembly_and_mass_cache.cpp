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
// Unit tests for FEA KRM matrix assembly, OpenMP element-count thresholds, and
// multiphysics mass-matrix caching:
//  - ChMesh assembly of K, R, and M matrices (ChElementHexaCorot_8 and
//    ChElementTetraCorot_4) is bit-identical between 1 and multiple OpenMP
//    threads both below and above the parallel assembly threshold, skips
//    corotation when Kfactor + Rfactor * beta == 0, and reflects density
//    changes in M and alpha * M Rayleigh damping.
//  - ChElementShellANCF_3423 skips internal Jacobian evaluation when
//    Kfactor == 0 and (Rfactor == 0 || m_Alpha == 0), and assembles identical
//    K, R, and M blocks across 1 and multiple threads below and above the
//    parallel threshold.
//  - ChFEModelDeformation (when CHRONO_FEA_MULTIPHYSICS is enabled) assembles
//    bit-identical K, R, M matrices across thread counts below and above its
//    parallel threshold, and invalidates/recomputes cached per-element mass
//    matrices after density or mass-lumping mode updates.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChElementShellANCF_3423.h"
#include "chrono/fea/ChElementTetraCorot_4.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzD.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChSystemDescriptor.h"

#ifdef CHRONO_FEA_MULTIPHYSICS
    #include "chrono/fea/multiphysics/ChBuilderVolume.h"
    #include "chrono/fea/multiphysics/ChFEModelDeformation.h"
    #include "chrono/fea/multiphysics/ChFEModelThermal.h"
    #include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
    #include "chrono/fea/multiphysics/ChMaterial3DStressParallel.h"
    #include "chrono/fea/multiphysics/ChMaterial3DStressViscoLinear.h"
    #include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#endif

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

struct KRMMatrixSnapshot {
    std::vector<ChMatrixDynamic<>> elem_blocks;
    Eigen::MatrixXd global_matrix;
};

KRMMatrixSnapshot CaptureMeshKRM(std::shared_ptr<ChMesh> mesh, double Kfactor, double Rfactor, double Mfactor) {
    KRMMatrixSnapshot snap;
    mesh->LoadKRMMatrices(Kfactor, Rfactor, Mfactor);

    snap.elem_blocks.reserve(mesh->GetNumElements());
    for (unsigned int ie = 0; ie < mesh->GetNumElements(); ++ie) {
        auto gen = std::dynamic_pointer_cast<ChElementGeneric>(mesh->GetElement(ie));
        snap.elem_blocks.push_back(gen->Kstiffness().GetMatrix());
    }

    ChSystemDescriptor desc;
    desc.BeginInsertion();
    mesh->InjectVariables(desc);
    mesh->InjectKRMMatrices(desc);
    desc.EndInsertion();

    const unsigned int ndof = desc.CountActiveVariables();
    ChSparseMatrix Z(ndof, ndof);
    desc.SetMassFactor(Mfactor);
    desc.PasteMassKRMMatrixInto(Z, 0, 0);
    snap.global_matrix = Eigen::MatrixXd(Z);
    return snap;
}

void ExpectSnapshotsBitIdentical(const KRMMatrixSnapshot& a, const KRMMatrixSnapshot& b, const char* label) {
    ASSERT_EQ(a.elem_blocks.size(), b.elem_blocks.size()) << label;
    for (size_t e = 0; e < a.elem_blocks.size(); ++e) {
        ASSERT_EQ(a.elem_blocks[e].rows(), b.elem_blocks[e].rows()) << label << " elem " << e;
        ASSERT_EQ(a.elem_blocks[e].cols(), b.elem_blocks[e].cols()) << label << " elem " << e;
        for (Eigen::Index r = 0; r < a.elem_blocks[e].rows(); ++r) {
            for (Eigen::Index c = 0; c < a.elem_blocks[e].cols(); ++c) {
                EXPECT_EQ(a.elem_blocks[e](r, c), b.elem_blocks[e](r, c)) << label << " elem " << e << " (" << r << "," << c << ")";
            }
        }
    }

    ASSERT_EQ(a.global_matrix.rows(), b.global_matrix.rows()) << label;
    ASSERT_EQ(a.global_matrix.cols(), b.global_matrix.cols()) << label;
    for (Eigen::Index r = 0; r < a.global_matrix.rows(); ++r) {
        for (Eigen::Index c = 0; c < a.global_matrix.cols(); ++c) {
            EXPECT_EQ(a.global_matrix(r, c), b.global_matrix(r, c)) << label << " global (" << r << "," << c << ")";
        }
    }
}

void BuildSolidCorotMesh(ChSystemSMC& sys,
                         std::shared_ptr<ChMesh>& mesh,
                         std::shared_ptr<ChContinuumElastic>& material,
                         int nx,
                         int ny,
                         int nz,
                         bool use_tetra,
                         double rho,
                         double alpha,
                         double beta,
                         double& out_volume) {
    const double lx = 0.6;
    const double ly = 0.4;
    const double lz = 0.5;
    out_volume = lx * ly * lz;
    const double dx = lx / nx;
    const double dy = ly / ny;
    const double dz = lz / nz;

    mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(2.5e7);
    material->SetPoissonRatio(0.3);
    material->SetDensity(rho);
    material->SetRayleighDampingAlpha(alpha);
    material->SetRayleighDampingBeta(beta);

    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes((nx + 1) * (ny + 1) * (nz + 1));
    auto node_at = [&](int ix, int iy, int iz) -> std::shared_ptr<ChNodeFEAxyz>& { return nodes[(ix * (ny + 1) + iy) * (nz + 1) + iz]; };

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                const ChVector3d X(ix * dx, iy * dy, iz * dz);
                auto node = chrono_types::make_shared<ChNodeFEAxyz>(X);
                node_at(ix, iy, iz) = node;
                mesh->AddNode(node);
            }
        }
    }

    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                if (!use_tetra) {
                    auto elem = chrono_types::make_shared<ChElementHexaCorot_8>();
                    elem->SetNodes(node_at(ix, iy, iz), node_at(ix + 1, iy, iz), node_at(ix + 1, iy + 1, iz), node_at(ix, iy + 1, iz), node_at(ix, iy, iz + 1),
                                   node_at(ix + 1, iy, iz + 1), node_at(ix + 1, iy + 1, iz + 1), node_at(ix, iy + 1, iz + 1));
                    elem->SetMaterial(material);
                    mesh->AddElement(elem);
                } else {
                    auto n0 = node_at(ix, iy, iz);
                    auto n1 = node_at(ix + 1, iy, iz);
                    auto n2 = node_at(ix, iy + 1, iz);
                    auto n3 = node_at(ix + 1, iy + 1, iz);
                    auto n4 = node_at(ix, iy, iz + 1);
                    auto n5 = node_at(ix + 1, iy, iz + 1);
                    auto n6 = node_at(ix, iy + 1, iz + 1);
                    auto n7 = node_at(ix + 1, iy + 1, iz + 1);
                    const std::shared_ptr<ChNodeFEAxyz> tets[5][4] = {
                        {n0, n1, n2, n4}, {n1, n3, n2, n7}, {n1, n4, n5, n7}, {n2, n4, n6, n7}, {n1, n2, n4, n7},
                    };
                    for (int t = 0; t < 5; ++t) {
                        auto elem = chrono_types::make_shared<ChElementTetraCorot_4>();
                        elem->SetNodes(tets[t][0], tets[t][1], tets[t][2], tets[t][3]);
                        elem->SetMaterial(material);
                        mesh->AddElement(elem);
                    }
                }
            }
        }
    }

    // Run Setup() on the undeformed reference configuration so element volumes (including ChElementTetraCorot_4,
    // which computes volume from current nodal positions during SetupInitial) match reference geometry.
    sys.Setup();

    // Apply a finite 3D rotation plus smooth displacement so corotational frames differ from identity.
    const double theta = 0.35;
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto& node = node_at(ix, iy, iz);
                const ChVector3d X = node->GetX0();
                const ChVector3d x_rot(c * X.x() - s * X.y(), s * X.x() + c * X.y(), X.z());
                const ChVector3d disp(0.015 * std::sin(4.0 * X.x()), 0.012 * X.y() * X.z(), -0.01 * std::cos(3.0 * X.z()));
                node->SetPos(x_rot + disp);
                node->SetPosDt(ChVector3d(0.2, -0.3, 0.1));
            }
        }
    }
    mesh->Update(0.0, UpdateFlags::UPDATE_ALL);
}

void CheckSolidCorotKRMCase(int nx, int ny, int nz, bool use_tetra) {
    const double rho1 = 1500.0;
    const double rho2 = 3750.0;  // 2.5 * rho1
    const double alpha = 0.4;
    const double beta = 0.003;

    auto run_threads = [&](int nthreads, double rho, KRMMatrixSnapshot& out_K, KRMMatrixSnapshot& out_R, KRMMatrixSnapshot& out_M, KRMMatrixSnapshot& out_KRM, double& out_vol) {
        ChSystemSMC sys;
        sys.SetNumThreads(nthreads, 1, 1);
        std::shared_ptr<ChMesh> mesh;
        std::shared_ptr<ChContinuumElastic> mat;
        BuildSolidCorotMesh(sys, mesh, mat, nx, ny, nz, use_tetra, rho, alpha, beta, out_vol);

        out_K = CaptureMeshKRM(mesh, 1.0, 0.0, 0.0);
        out_R = CaptureMeshKRM(mesh, 0.0, 1.0, 0.0);
        out_M = CaptureMeshKRM(mesh, 0.0, 0.0, 1.0);
        out_KRM = CaptureMeshKRM(mesh, 1.0, 0.05, 0.5);
    };

    double vol1 = 0.0, vol4 = 0.0;
    KRMMatrixSnapshot K1, R1, M1, KRM1;
    KRMMatrixSnapshot K4, R4, M4, KRM4;
    run_threads(1, rho1, K1, R1, M1, KRM1, vol1);
    run_threads(4, rho1, K4, R4, M4, KRM4, vol4);

    ExpectSnapshotsBitIdentical(K1, K4, "K");
    ExpectSnapshotsBitIdentical(R1, R4, "R");
    ExpectSnapshotsBitIdentical(M1, M4, "M");
    ExpectSnapshotsBitIdentical(KRM1, KRM4, "KRM");

    // Analytic checks on assembled K, R, and M
    const int ndof = static_cast<int>(M1.global_matrix.rows());
    const int nnodes = ndof / 3;
    const double expected_mass = rho1 * vol1;

    // 1. Pure mass matrix is diagonal and sums to rho * V on each coordinate axis.
    Eigen::MatrixXd M_offdiag = M1.global_matrix;
    M_offdiag.diagonal().setZero();
    EXPECT_DOUBLE_EQ(M_offdiag.cwiseAbs().maxCoeff(), 0.0);
    for (int axis = 0; axis < 3; ++axis) {
        double axis_mass = 0.0;
        for (int i = 0; i < nnodes; ++i)
            axis_mass += M1.global_matrix(3 * i + axis, 3 * i + axis);
        EXPECT_NEAR(axis_mass, expected_mass, 1e-10 * expected_mass);
    }

    // 2. Rayleigh damping matrix equals alpha * M + beta * K.
    const Eigen::MatrixXd R_exact = alpha * M1.global_matrix + beta * K1.global_matrix;
    const double r_scale = R_exact.cwiseAbs().maxCoeff();
    EXPECT_NEAR((R1.global_matrix - R_exact).cwiseAbs().maxCoeff(), 0.0, 1e-11 * r_scale);

    // 3. Combined KRM equals K + 0.05 * R + 0.5 * M.
    const Eigen::MatrixXd KRM_exact = K1.global_matrix + 0.05 * R1.global_matrix + 0.5 * M1.global_matrix;
    EXPECT_NEAR((KRM1.global_matrix - KRM_exact).cwiseAbs().maxCoeff(), 0.0, 1e-11 * KRM_exact.cwiseAbs().maxCoeff());

    // 4. Rigid-body translation lies in the null space of K.
    Eigen::VectorXd trans(ndof);
    for (int i = 0; i < nnodes; ++i) {
        trans(3 * i + 0) = 1.0;
        trans(3 * i + 1) = -0.5;
        trans(3 * i + 2) = 0.25;
    }
    EXPECT_LT((K1.global_matrix * trans).norm(), 1e-8 * K1.global_matrix.cwiseAbs().maxCoeff());

    // 5. Changing material density updates M and R identically to a fresh mesh built with rho2.
    ChSystemSMC sys_dyn;
    sys_dyn.SetNumThreads(4, 1, 1);
    std::shared_ptr<ChMesh> mesh_dyn;
    std::shared_ptr<ChContinuumElastic> mat_dyn;
    double vol_dyn = 0.0;
    BuildSolidCorotMesh(sys_dyn, mesh_dyn, mat_dyn, nx, ny, nz, use_tetra, rho1, alpha, beta, vol_dyn);
    const KRMMatrixSnapshot M_before = CaptureMeshKRM(mesh_dyn, 0.0, 0.0, 1.0);
    EXPECT_NEAR((M_before.global_matrix - M1.global_matrix).cwiseAbs().maxCoeff(), 0.0, 0.0);

    mat_dyn->SetDensity(rho2);
    const KRMMatrixSnapshot M_after = CaptureMeshKRM(mesh_dyn, 0.0, 0.0, 1.0);
    const KRMMatrixSnapshot R_after = CaptureMeshKRM(mesh_dyn, 0.0, 1.0, 0.0);
    const KRMMatrixSnapshot KRM_after = CaptureMeshKRM(mesh_dyn, 1.0, 0.05, 0.5);

    KRMMatrixSnapshot K_ref, R_ref, M_ref, KRM_ref;
    double vol_ref = 0.0;
    run_threads(1, rho2, K_ref, R_ref, M_ref, KRM_ref, vol_ref);

    ExpectSnapshotsBitIdentical(M_after, M_ref, "M_after_density");
    ExpectSnapshotsBitIdentical(R_after, R_ref, "R_after_density");
    ExpectSnapshotsBitIdentical(KRM_after, KRM_ref, "KRM_after_density");
    EXPECT_NEAR((M_after.global_matrix - (rho2 / rho1) * M1.global_matrix).cwiseAbs().maxCoeff(), 0.0, 1e-11 * M_ref.global_matrix.cwiseAbs().maxCoeff());
}

void BuildShellANCF3423Mesh(ChSystemSMC& sys, std::shared_ptr<ChMesh>& mesh, std::shared_ptr<ChMaterialShellANCF>& mat, int nx, int ny, double rho, double alpha_damp) {
    const double dx = 0.08;
    const double dy = 0.08;
    const double thickness = 0.01;

    mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    mat = chrono_types::make_shared<ChMaterialShellANCF>(rho, 2e8, 0.3);

    std::vector<std::shared_ptr<ChNodeFEAxyzD>> nodes((nx + 1) * (ny + 1));
    auto node_at = [&](int ix, int iy) -> std::shared_ptr<ChNodeFEAxyzD>& { return nodes[ix * (ny + 1) + iy]; };

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            const double x = ix * dx;
            const double y = iy * dy;
            auto node = chrono_types::make_shared<ChNodeFEAxyzD>(ChVector3d(x, y, 0.0), ChVector3d(0.0, 0.0, 1.0));
            node->SetPos(ChVector3d(x * 1.02, y * 0.99, 0.01 * std::sin(5.0 * x) + 0.005 * y));
            node->SetSlope1(ChVector3d(0.05 * x, -0.03 * y, 1.0).GetNormalized());
            node->SetPosDt(ChVector3d(0.1 * y, -0.05 * x, 0.2));
            node->SetSlope1Dt(ChVector3d(0.2, -0.1, 0.0));
            node_at(ix, iy) = node;
            mesh->AddNode(node);
        }
    }

    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            auto elem = chrono_types::make_shared<ChElementShellANCF_3423>();
            elem->SetNodes(node_at(ix, iy), node_at(ix + 1, iy), node_at(ix + 1, iy + 1), node_at(ix, iy + 1));
            elem->SetDimensions(dx, dy);
            elem->AddLayer(thickness, 0.2, mat);
            elem->SetAlphaDamp(alpha_damp);
            mesh->AddElement(elem);
        }
    }

    sys.Setup();
    mesh->Update(0.0, UpdateFlags::UPDATE_ALL);

    // Populate EAS internal strain/Jacobian state before evaluating tangent matrices.
    ChVectorDynamic<> R_tmp = ChVectorDynamic<>::Zero(mesh->GetNumCoordsVelLevel());
    mesh->IntLoadResidual_F(0, R_tmp, 1.0);
}

void CheckShellANCF3423Case(int nx, int ny, double alpha_damp) {
    auto run_threads = [&](int nthreads, KRMMatrixSnapshot& out_K, KRMMatrixSnapshot& out_R, KRMMatrixSnapshot& out_M, KRMMatrixSnapshot& out_RM) {
        ChSystemSMC sys;
        sys.SetNumThreads(nthreads, 1, 1);
        std::shared_ptr<ChMesh> mesh;
        std::shared_ptr<ChMaterialShellANCF> mat;
        BuildShellANCF3423Mesh(sys, mesh, mat, nx, ny, 2400.0, alpha_damp);

        out_K = CaptureMeshKRM(mesh, 1.0, 0.0, 0.0);
        out_R = CaptureMeshKRM(mesh, 0.0, 1.0, 0.0);
        out_M = CaptureMeshKRM(mesh, 0.0, 0.0, 1.0);
        out_RM = CaptureMeshKRM(mesh, 0.0, 1.0, 1.0);
    };

    KRMMatrixSnapshot K1, R1, M1, RM1;
    KRMMatrixSnapshot K4, R4, M4, RM4;
    run_threads(1, K1, R1, M1, RM1);
    run_threads(4, K4, R4, M4, RM4);

    ExpectSnapshotsBitIdentical(K1, K4, "shell_K");
    ExpectSnapshotsBitIdentical(R1, R4, "shell_R");
    ExpectSnapshotsBitIdentical(M1, M4, "shell_M");
    ExpectSnapshotsBitIdentical(RM1, RM4, "shell_RM");

    if (alpha_damp == 0.0) {
        EXPECT_DOUBLE_EQ(R1.global_matrix.cwiseAbs().maxCoeff(), 0.0);
        ExpectSnapshotsBitIdentical(RM1, M1, "shell_undamped_RM_eq_M");
    } else {
        EXPECT_GT(R1.global_matrix.cwiseAbs().maxCoeff(), 0.0);
        EXPECT_NEAR((RM1.global_matrix - (R1.global_matrix + M1.global_matrix)).cwiseAbs().maxCoeff(), 0.0, 1e-11 * RM1.global_matrix.cwiseAbs().maxCoeff());
    }
}

#ifdef CHRONO_FEA_MULTIPHYSICS

void BuildFEModelDeformationCase(ChSystemSMC& sys,
                                 std::shared_ptr<ChFieldDisplacement3D>& field,
                                 std::shared_ptr<ChFEModelDeformation>& model,
                                 std::shared_ptr<ChMaterial3DStressParallel>& mat_parallel,
                                 ChBuilderVolumeBox& builder,
                                 int nx,
                                 int ny,
                                 int nz,
                                 double rho,
                                 bool lumped_mass,
                                 bool mean_dilatation,
                                 double& out_volume) {
    const double lx = 0.6;
    const double ly = 0.4;
    const double lz = 0.5;
    out_volume = lx * ly * lz;

    field = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(field);

    model = chrono_types::make_shared<ChFEModelDeformation>(field);
    model->SetAutomaticGravity(false);
    model->SetLumpedMass(lumped_mass);
    model->SetMeanDilatation(mean_dilatation);
    sys.Add(model);

    auto mat_elastic = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(1.5e6, 0.4, rho);
    auto mat_visco = chrono_types::make_shared<ChMaterial3DStressViscoLinear>();
    mat_visco->SetDeviatoricDamping(400.0);
    mat_visco->SetVolumetricDamping(200.0);

    mat_parallel = chrono_types::make_shared<ChMaterial3DStressParallel>();
    mat_parallel->SetMaterialA(mat_elastic);
    mat_parallel->SetMaterialB(mat_visco);
    mat_parallel->SetDensity(rho);
    model->material = mat_parallel;

    builder.BuildVolume(ChFrame<>(), nx, ny, nz, lx, ly, lz);
    builder.AddToModel(model);

    sys.Setup();

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto node = builder.nodes.at(ix, iy, iz);
                const ChVector3d X = node->GetReferencePos();
                const ChVector3d x(1.06 * X.x() + 0.03 * X.y(), 0.97 * X.y() + 0.02 * X.z(), 0.98 * X.z() + 0.01 * X.x() * X.y());
                field->NodeData(node).SetPos(x);
                field->NodeData(node).SetPosDt(ChVector3d(0.3, -0.2, 0.5));
            }
        }
    }
    model->Update(0.0, UpdateFlags::UPDATE_ALL);
}

template <typename ModelT, typename FieldT>
KRMMatrixSnapshot CaptureFEModelKRM(std::shared_ptr<ModelT> model, std::shared_ptr<FieldT> field, double Kfactor, double Rfactor, double Mfactor) {
    KRMMatrixSnapshot snap;
    model->LoadKRMMatrices(Kfactor, Rfactor, Mfactor);

    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next()) {
        ChKRMBlock* krm = it->get_data_per_element().GetKRM();
        if (krm)
            snap.elem_blocks.push_back(krm->GetMatrix());
    }

    ChSystemDescriptor desc;
    desc.BeginInsertion();
    model->InjectVariables(desc);
    field->InjectVariables(desc);
    model->InjectKRMMatrices(desc);
    desc.EndInsertion();

    const unsigned int ndof = desc.CountActiveVariables();
    ChSparseMatrix Z(ndof, ndof);
    desc.SetMassFactor(Mfactor);
    desc.PasteMassKRMMatrixInto(Z, 0, 0);
    snap.global_matrix = Eigen::MatrixXd(Z);
    return snap;
}

void CheckFEModelDeformationThreshold(int nx, int ny, int nz, bool lumped_mass, bool mean_dilatation) {
    const double rho = 1800.0;

    auto run_threads = [&](int nthreads, KRMMatrixSnapshot& out_K, KRMMatrixSnapshot& out_R, KRMMatrixSnapshot& out_M, KRMMatrixSnapshot& out_KRM, ChVectorDynamic<>& out_Mv,
                           ChVectorDynamic<>& out_Md, double& out_vol) {
        ChSystemSMC sys;
        sys.SetNumThreads(nthreads, 1, 1);
        std::shared_ptr<ChFieldDisplacement3D> field;
        std::shared_ptr<ChFEModelDeformation> model;
        std::shared_ptr<ChMaterial3DStressParallel> mat;
        ChBuilderVolumeBox builder;
        BuildFEModelDeformationCase(sys, field, model, mat, builder, nx, ny, nz, rho, lumped_mass, mean_dilatation, out_vol);

        out_K = CaptureFEModelKRM(model, field, 1.0, 0.0, 0.0);
        out_R = CaptureFEModelKRM(model, field, 0.0, 1.0, 0.0);
        out_M = CaptureFEModelKRM(model, field, 0.0, 0.0, 1.0);
        out_KRM = CaptureFEModelKRM(model, field, 1.0, 0.05, 0.5);

        const unsigned int ndof = field->GetNumCoordsVelLevel();
        ChVectorDynamic<> w(ndof);
        for (unsigned int i = 0; i < ndof; i += 3) {
            w(i + 0) = 0.7;
            w(i + 1) = -1.1;
            w(i + 2) = 0.3;
        }
        out_Mv = ChVectorDynamic<>::Zero(ndof);
        model->IntLoadResidual_Mv(0, out_Mv, w, 1.0);

        out_Md = ChVectorDynamic<>::Zero(ndof);
        double err = 0.0;
        model->IntLoadLumpedMass_Md(0, out_Md, err, 1.0);
    };

    double vol1 = 0.0, vol4 = 0.0;
    KRMMatrixSnapshot K1, R1, M1, KRM1;
    KRMMatrixSnapshot K4, R4, M4, KRM4;
    ChVectorDynamic<> Mv1, Md1, Mv4, Md4;
    run_threads(1, K1, R1, M1, KRM1, Mv1, Md1, vol1);
    run_threads(4, K4, R4, M4, KRM4, Mv4, Md4, vol4);

    ExpectSnapshotsBitIdentical(K1, K4, "FEModel_K");
    ExpectSnapshotsBitIdentical(R1, R4, "FEModel_R");
    ExpectSnapshotsBitIdentical(M1, M4, "FEModel_M");
    ExpectSnapshotsBitIdentical(KRM1, KRM4, "FEModel_KRM");

    ASSERT_EQ(Mv1.size(), Mv4.size());
    for (Eigen::Index i = 0; i < Mv1.size(); ++i) {
        EXPECT_EQ(Mv1(i), Mv4(i)) << "Mv DOF " << i;
        EXPECT_EQ(Md1(i), Md4(i)) << "Md DOF " << i;
    }

    // Analytic checks: sum(Mv) == (rho * V) * v_uni, sum(Md_axis) == rho * V, KRM == K + 0.05*R + 0.5*M.
    const double expected_mass = rho * vol1;
    const ChVector3d v_uni(0.7, -1.1, 0.3);
    ChVector3d sum_mv = VNULL;
    ChVector3d sum_md = VNULL;
    for (Eigen::Index i = 0; i < Mv1.size(); i += 3) {
        sum_mv += ChVector3d(Mv1(i), Mv1(i + 1), Mv1(i + 2));
        sum_md += ChVector3d(Md1(i), Md1(i + 1), Md1(i + 2));
    }
    EXPECT_NEAR((sum_mv - expected_mass * v_uni).Length(), 0.0, 1e-10 * expected_mass);
    EXPECT_NEAR((sum_md - ChVector3d(expected_mass)).Length(), 0.0, 1e-10 * expected_mass);

    const Eigen::MatrixXd KRM_exact = K1.global_matrix + 0.05 * R1.global_matrix + 0.5 * M1.global_matrix;
    EXPECT_NEAR((KRM1.global_matrix - KRM_exact).cwiseAbs().maxCoeff(), 0.0, 1e-11 * KRM_exact.cwiseAbs().maxCoeff());
}

#endif

}  // namespace

TEST(FEAKrmAssemblyAndMassCache, ChMeshHexaBelowAndAboveOpenMPThreshold) {
    // Below OpenMP threshold: 2 x 2 x 2 = 8 Hex8 elements
    CheckSolidCorotKRMCase(2, 2, 2, false);
    // Above OpenMP threshold: 9 x 6 x 5 = 270 Hex8 elements (>= 256)
    CheckSolidCorotKRMCase(9, 6, 5, false);
}

TEST(FEAKrmAssemblyAndMassCache, ChMeshTetraBelowAndAboveOpenMPThreshold) {
    // Below OpenMP threshold: 1 x 1 x 2 * 5 = 10 Tet4 elements
    CheckSolidCorotKRMCase(1, 1, 2, true);
    // Above OpenMP threshold: 3 x 3 x 6 * 5 = 270 Tet4 elements (>= 256)
    CheckSolidCorotKRMCase(3, 3, 6, true);
}

TEST(FEAKrmAssemblyAndMassCache, ChElementShellANCF3423DampingAndThresholds) {
    // Below OpenMP threshold: 2 x 4 = 8 shell elements (both undamped and damped)
    CheckShellANCF3423Case(2, 4, 0.0);
    CheckShellANCF3423Case(2, 4, 0.15);
    // Above OpenMP threshold: 17 x 16 = 272 shell elements (>= 256)
    CheckShellANCF3423Case(17, 16, 0.0);
    CheckShellANCF3423Case(17, 16, 0.15);
}

#ifdef CHRONO_FEA_MULTIPHYSICS

TEST(FEAKrmAssemblyAndMassCache, ChFEModelDeformationBelowAndAboveOpenMPThreshold) {
    // Below threshold: 2 x 2 x 2 = 8 Hex8 elements (consistent and lumped mass)
    CheckFEModelDeformationThreshold(2, 2, 2, false, true);
    CheckFEModelDeformationThreshold(2, 2, 2, true, false);
    // Above threshold: 9 x 6 x 5 = 270 Hex8 elements (>= 256)
    CheckFEModelDeformationThreshold(9, 6, 5, false, true);
    CheckFEModelDeformationThreshold(9, 6, 5, true, true);
}

TEST(FEAKrmAssemblyAndMassCache, ChFEModelDeformationMassCacheUpdatesOnDensityAndLumpingChange) {
    const int nx = 3, ny = 3, nz = 4;  // 36 Hex8 elements (>= 32)
    const double rho1 = 1200.0;
    const double rho2 = 3600.0;  // 3.0 * rho1
    const double rho3 = 600.0;   // 0.5 * rho1

    for (bool lumped : {false, true}) {
        ChSystemSMC sys;
        sys.SetNumThreads(4, 1, 1);
        std::shared_ptr<ChFieldDisplacement3D> field;
        std::shared_ptr<ChFEModelDeformation> model;
        std::shared_ptr<ChMaterial3DStressParallel> mat;
        ChBuilderVolumeBox builder;
        double vol = 0.0;
        BuildFEModelDeformationCase(sys, field, model, mat, builder, nx, ny, nz, rho1, lumped, true, vol);

        const unsigned int ndof = field->GetNumCoordsVelLevel();
        ChVectorDynamic<> w(ndof);
        for (unsigned int i = 0; i < ndof; ++i)
            w(i) = 0.25 * static_cast<double>((i % 5) + 1);

        // Populate mass cache at rho1
        const KRMMatrixSnapshot M1 = CaptureFEModelKRM(model, field, 0.0, 0.0, 1.0);
        const KRMMatrixSnapshot KRM1 = CaptureFEModelKRM(model, field, 1.0, 0.02, 0.5);
        ChVectorDynamic<> Mv1 = ChVectorDynamic<>::Zero(ndof);
        model->IntLoadResidual_Mv(0, Mv1, w, 1.0);

        // Helper to build a fresh reference model at a target density and lumping mode.
        auto make_reference = [&](double target_rho, bool target_lumped, KRMMatrixSnapshot& ref_M, KRMMatrixSnapshot& ref_KRM, ChVectorDynamic<>& ref_Mv,
                                  std::vector<double>& ref_lumped_nodal) {
            ChSystemSMC sys_ref;
            sys_ref.SetNumThreads(1, 1, 1);
            std::shared_ptr<ChFieldDisplacement3D> f_ref;
            std::shared_ptr<ChFEModelDeformation> m_ref;
            std::shared_ptr<ChMaterial3DStressParallel> mat_ref;
            ChBuilderVolumeBox b_ref;
            double v_ref = 0.0;
            BuildFEModelDeformationCase(sys_ref, f_ref, m_ref, mat_ref, b_ref, nx, ny, nz, target_rho, target_lumped, true, v_ref);

            ref_M = CaptureFEModelKRM(m_ref, f_ref, 0.0, 0.0, 1.0);
            ref_KRM = CaptureFEModelKRM(m_ref, f_ref, 1.0, 0.02, 0.5);
            ref_Mv = ChVectorDynamic<>::Zero(ndof);
            m_ref->IntLoadResidual_Mv(0, ref_Mv, w, 1.0);

            ref_lumped_nodal.clear();
            for (const auto& node : b_ref.nodes.list())
                ref_lumped_nodal.push_back(f_ref->NodeData(node).GetLumpedMass());
        };

        // 1. Change density to rho2 and re-run SetupInitial() to invalidate M_cached and relump nodal masses.
        mat->SetDensity(rho2);
        model->SetupInitial();

        const KRMMatrixSnapshot M2 = CaptureFEModelKRM(model, field, 0.0, 0.0, 1.0);
        const KRMMatrixSnapshot KRM2 = CaptureFEModelKRM(model, field, 1.0, 0.02, 0.5);
        ChVectorDynamic<> Mv2 = ChVectorDynamic<>::Zero(ndof);
        model->IntLoadResidual_Mv(0, Mv2, w, 1.0);

        KRMMatrixSnapshot M2_ref, KRM2_ref;
        ChVectorDynamic<> Mv2_ref;
        std::vector<double> nodal2_ref;
        make_reference(rho2, lumped, M2_ref, KRM2_ref, Mv2_ref, nodal2_ref);

        ExpectSnapshotsBitIdentical(M2, M2_ref, "M_after_rho2_SetupInitial");
        ExpectSnapshotsBitIdentical(KRM2, KRM2_ref, "KRM_after_rho2_SetupInitial");
        for (Eigen::Index i = 0; i < Mv2.size(); ++i)
            EXPECT_NEAR(Mv2(i), Mv2_ref(i), 1e-12 * Mv2_ref.cwiseAbs().maxCoeff());
        EXPECT_NEAR((M2.global_matrix - (rho2 / rho1) * M1.global_matrix).cwiseAbs().maxCoeff(), 0.0, 1e-11 * M2_ref.global_matrix.cwiseAbs().maxCoeff());

        ASSERT_EQ(builder.nodes.list().size(), nodal2_ref.size());
        for (size_t i = 0; i < nodal2_ref.size(); ++i)
            EXPECT_NEAR(field->NodeData(builder.nodes.list()[i]).GetLumpedMass(), nodal2_ref[i], 1e-12 * nodal2_ref[i]);

        // 2. Change density to rho3 and re-initialize through ResetInitialization() + sys.Setup().
        mat->SetDensity(rho3);
        model->ResetInitialization();
        sys.Setup();

        const KRMMatrixSnapshot M3 = CaptureFEModelKRM(model, field, 0.0, 0.0, 1.0);
        const KRMMatrixSnapshot KRM3 = CaptureFEModelKRM(model, field, 1.0, 0.02, 0.5);
        ChVectorDynamic<> Mv3 = ChVectorDynamic<>::Zero(ndof);
        model->IntLoadResidual_Mv(0, Mv3, w, 1.0);

        KRMMatrixSnapshot M3_ref, KRM3_ref;
        ChVectorDynamic<> Mv3_ref;
        std::vector<double> nodal3_ref;
        make_reference(rho3, lumped, M3_ref, KRM3_ref, Mv3_ref, nodal3_ref);

        ExpectSnapshotsBitIdentical(M3, M3_ref, "M_after_rho3_ResetInit");
        ExpectSnapshotsBitIdentical(KRM3, KRM3_ref, "KRM_after_rho3_ResetInit");
        for (Eigen::Index i = 0; i < Mv3.size(); ++i)
            EXPECT_NEAR(Mv3(i), Mv3_ref(i), 1e-12 * Mv3_ref.cwiseAbs().maxCoeff());

        // 3. Toggle SetLumpedMass() to verify cache invalidation without full SetupInitial().
        const bool toggled_lumped = !lumped;
        model->SetLumpedMass(toggled_lumped);
        const KRMMatrixSnapshot M_tog = CaptureFEModelKRM(model, field, 0.0, 0.0, 1.0);
        ChVectorDynamic<> Mv_tog = ChVectorDynamic<>::Zero(ndof);
        model->IntLoadResidual_Mv(0, Mv_tog, w, 1.0);

        KRMMatrixSnapshot M_tog_ref, KRM_tog_ref;
        ChVectorDynamic<> Mv_tog_ref;
        std::vector<double> nodal_tog_ref;
        make_reference(rho3, toggled_lumped, M_tog_ref, KRM_tog_ref, Mv_tog_ref, nodal_tog_ref);

        ExpectSnapshotsBitIdentical(M_tog, M_tog_ref, "M_after_SetLumpedMass_toggle");
        for (Eigen::Index i = 0; i < Mv_tog.size(); ++i)
            EXPECT_NEAR(Mv_tog(i), Mv_tog_ref(i), 1e-12 * Mv_tog_ref.cwiseAbs().maxCoeff());
    }
}

TEST(FEAKrmAssemblyAndMassCache, MillimeterScaleHexahedron8JacobianAndAssembly) {
    // Edge dx = 0.25 mm gives det(J) = (dx / 2)^3 = 1.953125e-12 m^3 << 1e-9.
    const double dx = 2.5e-4;
    const double expected_det_J = std::pow(0.5 * dx, 3);

    // 1. Element kinematics: Verify ComputeJinv and ComputedNdX on millimeter-scale Hex8,
    // plus zeroing behavior on a collapsed degenerate Hex8 element.
    {
        ChBuilderVolumeBox builder;
        builder.BuildVolume(ChFrame<>(), 1, 1, 1, dx, dx, dx);
        auto hex = builder.elements.at(0, 0, 0);

        ChMatrixDynamic<> X_ref(3, 8);
        for (unsigned int i = 0; i < 8; ++i)
            X_ref.col(i) = hex->GetHexahedronNode(i)->GetReferencePos().eigen();

        const ChVector3d etas[2] = {VNULL, ChVector3d(0.3, -0.4, 0.5)};
        for (const ChVector3d& eta : etas) {
            ChMatrix33d Jinv;
            const double det_J = hex->ComputeJinv(eta, Jinv);
            EXPECT_NEAR(det_J, expected_det_J, 1e-12 * expected_det_J);
            EXPECT_NEAR((Jinv - (2.0 / dx) * ChMatrix33d::Identity()).cwiseAbs().maxCoeff(), 0.0, 1e-11 * (2.0 / dx));

            ChMatrixDynamic<> dNdX;
            hex->ComputedNdX(eta, dNdX);
            EXPECT_EQ(dNdX.rows(), 3);
            EXPECT_EQ(dNdX.cols(), 8);
            EXPECT_NEAR(dNdX.rowwise().sum().cwiseAbs().maxCoeff(), 0.0, 1e-10 / dx);
            EXPECT_NEAR((dNdX * X_ref.transpose() - ChMatrix33d::Identity()).cwiseAbs().maxCoeff(), 0.0, 1e-12);
        }

        ChBuilderVolumeBox deg_builder;
        deg_builder.BuildVolume(ChFrame<>(), 1, 1, 1, dx, dx, 0.0);
        auto deg_hex = deg_builder.elements.at(0, 0, 0);

        ChMatrix33d Jinv_deg = ChMatrix33d::Identity();
        const double det_deg = deg_hex->ComputeJinv(VNULL, Jinv_deg);
        EXPECT_DOUBLE_EQ(det_deg, 0.0);
        EXPECT_DOUBLE_EQ(Jinv_deg.cwiseAbs().maxCoeff(), 0.0);

        ChMatrixDynamic<> dNdX_deg;
        deg_hex->ComputedNdX(VNULL, dNdX_deg);
        EXPECT_DOUBLE_EQ(dNdX_deg.cwiseAbs().maxCoeff(), 0.0);
    }

    // 2. Thermal assembly: Verify conductivity matrix R, heat capacity M, and flux residual Fi.
    {
        const double k_cond = 40.0;
        const double rho = 7800.0;
        const double c_p = 500.0;
        const double g_x = 1.0e4;

        ChSystemSMC sys;
        auto field_T = chrono_types::make_shared<ChFieldTemperature>();
        sys.Add(field_T);

        auto model_th = chrono_types::make_shared<ChFEModelThermal>(field_T);
        auto mat_th = chrono_types::make_shared<ChMaterial3DThermalLinear>();
        mat_th->SetDensity(rho);
        mat_th->SetSpecificHeatCapacity(c_p);
        mat_th->SetThermalConductivity(k_cond);
        model_th->material = mat_th;
        sys.Add(model_th);

        ChBuilderVolumeBox builder;
        builder.BuildVolume(ChFrame<>(), 1, 1, 1, dx, dx, dx);
        builder.AddToModel(model_th);

        for (int ix = 0; ix <= 1; ++ix) {
            for (int iy = 0; iy <= 1; ++iy) {
                for (int iz = 0; iz <= 1; ++iz) {
                    auto node = builder.nodes.at(ix, iy, iz);
                    field_T->NodeData(node).T() = 300.0 + g_x * node->GetReferencePos().x();
                }
            }
        }

        sys.Setup();
        model_th->Update(0.0, UpdateFlags::UPDATE_ALL);

        const KRMMatrixSnapshot R_snap = CaptureFEModelKRM(model_th, field_T, 0.0, 1.0, 0.0);
        const KRMMatrixSnapshot M_snap = CaptureFEModelKRM(model_th, field_T, 0.0, 0.0, 1.0);
        ASSERT_EQ(R_snap.global_matrix.rows(), 8);
        ASSERT_EQ(R_snap.global_matrix.cols(), 8);

        // Analytic trilinear Hex8 conductivity on cube [0, dx]^3: diagonal entry = k * dx / 3, row sum = 0.
        const double expected_diag = k_cond * dx / 3.0;
        EXPECT_GT(R_snap.global_matrix.cwiseAbs().maxCoeff(), 0.0);
        for (int i = 0; i < 8; ++i)
            EXPECT_NEAR(R_snap.global_matrix(i, i), expected_diag, 1e-12 * expected_diag);
        EXPECT_NEAR(R_snap.global_matrix.trace(), 8.0 * expected_diag, 1e-11 * expected_diag);
        EXPECT_NEAR(R_snap.global_matrix.rowwise().sum().cwiseAbs().maxCoeff(), 0.0, 1e-12 * expected_diag);

        const double expected_cap = rho * c_p * std::pow(dx, 3);
        EXPECT_NEAR(M_snap.global_matrix.sum(), expected_cap, 1e-12 * expected_cap);

        ChVectorDynamic<> T_vec(8);
        for (int ix = 0; ix <= 1; ++ix) {
            for (int iy = 0; iy <= 1; ++iy) {
                for (int iz = 0; iz <= 1; ++iz) {
                    auto node = builder.nodes.at(ix, iy, iz);
                    auto& data = field_T->NodeData(node);
                    T_vec(data.DataGetOffsetVelLevel()) = data.T();
                }
            }
        }

        ChVectorDynamic<> F_th = ChVectorDynamic<>::Zero(8);
        model_th->IntLoadResidual_F(0, F_th, 1.0);
        EXPECT_NEAR((F_th + R_snap.global_matrix * T_vec).cwiseAbs().maxCoeff(), 0.0, 1e-11 * expected_diag * g_x * dx);

        double flux_x_hi = 0.0;
        double flux_x_lo = 0.0;
        for (int iy = 0; iy <= 1; ++iy) {
            for (int iz = 0; iz <= 1; ++iz) {
                flux_x_hi += F_th(field_T->NodeData(builder.nodes.at(1, iy, iz)).DataGetOffsetVelLevel());
                flux_x_lo += F_th(field_T->NodeData(builder.nodes.at(0, iy, iz)).DataGetOffsetVelLevel());
            }
        }
        const double expected_flux = k_cond * g_x * dx * dx;
        EXPECT_NEAR(flux_x_hi, -expected_flux, 1e-11 * expected_flux);
        EXPECT_NEAR(flux_x_lo, expected_flux, 1e-11 * expected_flux);
    }

    // 3. Structural assembly: Verify stiffness matrix K scaling (dx vs 1.0 m) and uniaxial
    // stress residual Fi for both standard and mean-dilatation formulations.
    const double E_mod = 2.0e11;
    const double nu = 0.3;
    const double rho = 7800.0;
    const double eps = 1.0e-6;
    const double M_p = E_mod * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));

    for (bool mean_dilatation : {false, true}) {
        auto build_and_capture = [&](double L, KRMMatrixSnapshot& out_K, ChVectorDynamic<>& out_F_uniaxial) {
            ChSystemSMC sys;
            auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
            sys.Add(field);

            auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
            model->SetAutomaticGravity(false);
            model->SetMeanDilatation(mean_dilatation);

            auto mat = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(E_mod, nu, rho);
            mat->SetDensity(rho);
            model->material = mat;
            sys.Add(model);

            ChBuilderVolumeBox builder;
            builder.BuildVolume(ChFrame<>(), 1, 1, 1, L, L, L);
            builder.AddToModel(model);

            sys.Setup();
            model->Update(0.0, UpdateFlags::UPDATE_ALL);

            out_K = CaptureFEModelKRM(model, field, 1.0, 0.0, 0.0);

            // Apply infinitesimal uniaxial stretch along X: x = (1 + eps) * X_x.
            for (int ix = 0; ix <= 1; ++ix) {
                for (int iy = 0; iy <= 1; ++iy) {
                    for (int iz = 0; iz <= 1; ++iz) {
                        auto node = builder.nodes.at(ix, iy, iz);
                        const ChVector3d X = node->GetReferencePos();
                        field->NodeData(node).SetPos(ChVector3d((1.0 + eps) * X.x(), X.y(), X.z()));
                    }
                }
            }
            model->Update(0.0, UpdateFlags::UPDATE_ALL);

            out_F_uniaxial = ChVectorDynamic<>::Zero(field->GetNumCoordsVelLevel());
            model->IntLoadResidual_F(0, out_F_uniaxial, 1.0);

            double sum_fx_hi = 0.0;
            for (int iy = 0; iy <= 1; ++iy) {
                for (int iz = 0; iz <= 1; ++iz) {
                    auto node = builder.nodes.at(1, iy, iz);
                    sum_fx_hi += out_F_uniaxial(field->NodeData(node).DataGetOffsetVelLevel());
                }
            }
            const double expected_fx = -M_p * eps * L * L;
            EXPECT_NEAR(sum_fx_hi, expected_fx, 1e-4 * std::abs(expected_fx));
        };

        KRMMatrixSnapshot K_mm, K_ref;
        ChVectorDynamic<> F_mm, F_ref;
        build_and_capture(dx, K_mm, F_mm);
        build_and_capture(1.0, K_ref, F_ref);

        ASSERT_EQ(K_mm.global_matrix.rows(), 24);
        ASSERT_EQ(K_mm.global_matrix.cols(), 24);
        EXPECT_GT(K_mm.global_matrix.cwiseAbs().maxCoeff(), 0.0);

        // Stiffness matrix scales linearly with edge length L in 3D continuum elasticity.
        const Eigen::MatrixXd K_expected = dx * K_ref.global_matrix;
        EXPECT_NEAR((K_mm.global_matrix - K_expected).cwiseAbs().maxCoeff(), 0.0, 1e-11 * K_expected.cwiseAbs().maxCoeff());

        // Rigid translation must remain in the null space of K_mm.
        Eigen::VectorXd t_rigid(24);
        for (int i = 0; i < 24; i += 3) {
            t_rigid(i + 0) = 1.0;
            t_rigid(i + 1) = -2.0;
            t_rigid(i + 2) = 3.0;
        }
        EXPECT_NEAR((K_mm.global_matrix * t_rigid).cwiseAbs().maxCoeff(), 0.0, 1e-11 * K_mm.global_matrix.cwiseAbs().maxCoeff());
    }
}

#endif
