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
// Bit-reproducibility tests across 1 vs 4 OpenMP threads for parallel FEA
// and load assembly:
//  - ChMesh: Update, IntLoadResidual_F (internal + gravity), IntLoadResidual_Mv,
//    LoadKRMMatrices, and full implicit stepping
//  - ChFEModelDeformation: Update, IntLoadResidual_F, IntLoadResidual_Mv,
//    LoadKRMMatrices
//  - ChLoadContainer: Update, IntLoadResidual_F, IntLoadResidual_Mv,
//    LoadKRMMatrices, and full implicit stepping on heated surface faces
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/fea/ChContinuumMaterial.h"
#include "chrono/fea/ChElementHexaCorot_8.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/multiphysics/ChBuilderVolume.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableSurface.h"
#include "chrono/fea/multiphysics/ChLoaderHeatConvection.h"
#include "chrono/fea/multiphysics/ChLoaderHeatRadiation.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

struct MeshSnapshot {
    ChVectorDynamic<> R_internal;
    ChVectorDynamic<> R_gravity;
    ChVectorDynamic<> R_mv;
    std::vector<ChMatrixDynamic<>> krm_blocks;
    std::vector<ChVector3d> final_pos;
    std::vector<ChVector3d> final_vel;
};

MeshSnapshot RunChMeshCase(int nthreads, ChVector3d& out_sum_F_int, ChVector3d& out_sum_F_grav, ChVector3d& out_sum_Mv, double& out_total_mass) {
    ChSystemSMC sys;
    sys.SetNumThreads(nthreads, 1, 1);
    sys.SetGravitationalAcceleration(ChVector3d(0.0, -9.81, 0.0));
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->SetAutomaticGravity(false);
    sys.Add(mesh);

    auto material = chrono_types::make_shared<ChContinuumElastic>();
    material->SetYoungModulus(2e7);
    material->SetPoissonRatio(0.3);
    material->SetDensity(1200.0);

    // 5 x 4 x 4 = 80 Hex8 elements (>= parallel threshold 64)
    const int nx = 5, ny = 4, nz = 4;
    const double lx = 0.5, ly = 0.4, lz = 0.4;
    const double dx = lx / nx, dy = ly / ny, dz = lz / nz;

    std::vector<std::shared_ptr<ChNodeFEAxyz>> nodes((nx + 1) * (ny + 1) * (nz + 1));
    auto node_at = [&](int ix, int iy, int iz) -> std::shared_ptr<ChNodeFEAxyz>& { return nodes[(ix * (ny + 1) + iy) * (nz + 1) + iz]; };

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                const ChVector3d X(ix * dx, iy * dy, iz * dz);
                auto node = chrono_types::make_shared<ChNodeFEAxyz>(X);
                // Smooth 3D rigid rotation + nonlinear deformation so corotational Update() is active
                const double angle = 0.22;
                const double c = std::cos(angle);
                const double s = std::sin(angle);
                const ChVector3d x_rot(c * X.x() - s * X.y(), s * X.x() + c * X.y(), X.z());
                const ChVector3d disp(0.02 * std::sin(3.0 * X.x()) + 0.01 * X.y() * X.z(), 0.015 * X.x() * X.x(), -0.012 * X.y() + 0.01 * std::cos(2.0 * X.z()));
                node->SetPos(x_rot + disp);
                node->SetPosDt(ChVector3d(0.3, -0.4, 0.2));
                node_at(ix, iy, iz) = node;
                mesh->AddNode(node);
            }
        }
    }

    for (int ix = 0; ix < nx; ++ix) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int iz = 0; iz < nz; ++iz) {
                auto elem = chrono_types::make_shared<ChElementHexaCorot_8>();
                elem->SetNodes(node_at(ix, iy, iz), node_at(ix + 1, iy, iz), node_at(ix + 1, iy + 1, iz), node_at(ix, iy + 1, iz), node_at(ix, iy, iz + 1),
                               node_at(ix + 1, iy, iz + 1), node_at(ix + 1, iy + 1, iz + 1), node_at(ix, iy + 1, iz + 1));
                elem->SetMaterial(material);
                mesh->AddElement(elem);
            }
        }
    }

    sys.Setup();
    mesh->InitializePhase(ChPhysicsItem::InitPhase::STRUCTURE);
    mesh->Update(0.0, UpdateFlags::UPDATE_ALL);

    const unsigned int ndof = mesh->GetNumCoordsVelLevel();
    MeshSnapshot snap;

    // 1. IntLoadResidual_F (internal forces only) starting from non-zero R
    ChVectorDynamic<> R_init(ndof);
    for (unsigned int i = 0; i < ndof; ++i)
        R_init(i) = 0.125 * std::sin(0.37 * static_cast<double>(i + 1));

    snap.R_internal = R_init;
    mesh->IntLoadResidual_F(0, snap.R_internal, 1.25);

    out_sum_F_int = VNULL;
    for (unsigned int i = 0; i < mesh->GetNumNodes(); ++i) {
        const ChVector3d f(snap.R_internal(3 * i + 0) - R_init(3 * i + 0), snap.R_internal(3 * i + 1) - R_init(3 * i + 1), snap.R_internal(3 * i + 2) - R_init(3 * i + 2));
        out_sum_F_int += f;
    }

    // 2. IntLoadResidual_F with automatic gravity
    mesh->SetAutomaticGravity(true);
    snap.R_gravity = R_init;
    mesh->IntLoadResidual_F(0, snap.R_gravity, 1.0);
    out_sum_F_grav = VNULL;
    for (unsigned int i = 0; i < mesh->GetNumNodes(); ++i) {
        const ChVector3d f_int((snap.R_internal(3 * i + 0) - R_init(3 * i + 0)) / 1.25, (snap.R_internal(3 * i + 1) - R_init(3 * i + 1)) / 1.25,
                               (snap.R_internal(3 * i + 2) - R_init(3 * i + 2)) / 1.25);
        const ChVector3d f(snap.R_gravity(3 * i + 0) - R_init(3 * i + 0) - f_int.x(), snap.R_gravity(3 * i + 1) - R_init(3 * i + 1) - f_int.y(),
                           snap.R_gravity(3 * i + 2) - R_init(3 * i + 2) - f_int.z());
        out_sum_F_grav += f;
    }
    out_total_mass = 1200.0 * lx * ly * lz;

    // 3. IntLoadResidual_Mv with uniform velocity vector w
    ChVectorDynamic<> w(ndof);
    const ChVector3d v_uni(0.5, -1.25, 0.75);
    for (unsigned int i = 0; i < mesh->GetNumNodes(); ++i) {
        w(3 * i + 0) = v_uni.x();
        w(3 * i + 1) = v_uni.y();
        w(3 * i + 2) = v_uni.z();
    }
    snap.R_mv = R_init;
    const double mv_scale = 0.75;
    mesh->IntLoadResidual_Mv(0, snap.R_mv, w, mv_scale);
    out_sum_Mv = VNULL;
    for (unsigned int i = 0; i < mesh->GetNumNodes(); ++i) {
        out_sum_Mv += ChVector3d(snap.R_mv(3 * i + 0) - R_init(3 * i + 0), snap.R_mv(3 * i + 1) - R_init(3 * i + 1), snap.R_mv(3 * i + 2) - R_init(3 * i + 2));
    }
    out_sum_Mv /= mv_scale;

    // 4. LoadKRMMatrices
    mesh->LoadKRMMatrices(1.0, 0.05, 0.5);
    snap.krm_blocks.reserve(mesh->GetNumElements());
    for (unsigned int ie = 0; ie < mesh->GetNumElements(); ++ie) {
        auto gen = std::dynamic_pointer_cast<ChElementGeneric>(mesh->GetElement(ie));
        snap.krm_blocks.push_back(gen->Kstiffness().GetMatrix());
    }

    // 5. Fix one face and run 3 dynamic implicit steps
    for (int iy = 0; iy <= ny; ++iy) {
        for (int iz = 0; iz <= nz; ++iz) {
            node_at(0, iy, iz)->SetFixed(true);
            node_at(0, iy, iz)->SetPosDt(VNULL);
        }
    }
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);
    for (int step = 0; step < 3; ++step)
        sys.DoStepDynamics(2e-3);

    for (const auto& n : nodes) {
        snap.final_pos.push_back(n->GetPos());
        snap.final_vel.push_back(n->GetPosDt());
    }
    return snap;
}

struct FEModelSnapshot {
    ChVectorDynamic<> R_f;
    ChVectorDynamic<> R_mv;
    std::vector<ChMatrixDynamic<>> krm_blocks;
};

FEModelSnapshot RunFEModelCase(int nthreads, ChVector3d& out_sum_F, ChVector3d& out_sum_Mv, double& out_total_mass) {
    ChSystemSMC sys;
    sys.SetNumThreads(nthreads, 1, 1);

    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(field);
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    model->SetAutomaticGravity(false);
    sys.Add(model);

    auto mat = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(1e6, 0.42, 1100.0);
    mat->SetDensity(1100.0);
    model->material = mat;

    // 4 x 3 x 4 = 48 Hex8 elements (>= parallel threshold 32)
    const int nx = 4, ny = 3, nz = 4;
    const double lx = 0.4, ly = 0.3, lz = 0.4;
    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(), nx, ny, nz, lx, ly, lz);
    builder.AddToModel(model);

    sys.Setup();
    model->SetupInitial();

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto node = builder.nodes.at(ix, iy, iz);
                const ChVector3d X = node->GetReferencePos();
                const ChVector3d x(1.08 * X.x() + 0.04 * X.y() + 0.01 * std::sin(4.0 * X.z()), 0.96 * X.y() + 0.03 * X.z(), 0.97 * X.z() + 0.01 * X.x() * X.y());
                field->NodeData(node).SetPos(x);
                field->NodeData(node).SetPosDt(ChVector3d(0.4, -0.2, 0.6));
            }
        }
    }

    model->Update(0.0, UpdateFlags::UPDATE_ALL);

    const unsigned int ndof = field->GetNumCoordsVelLevel();
    ChVectorDynamic<> R_init(ndof);
    for (unsigned int i = 0; i < ndof; ++i)
        R_init(i) = 0.05 * std::cos(0.29 * static_cast<double>(i + 1));

    FEModelSnapshot snap;
    snap.R_f = R_init;
    model->IntLoadResidual_F(0, snap.R_f, 1.0);

    out_sum_F = VNULL;
    for (unsigned int i = 0; i < ndof; i += 3) {
        out_sum_F += ChVector3d(snap.R_f(i + 0) - R_init(i + 0), snap.R_f(i + 1) - R_init(i + 1), snap.R_f(i + 2) - R_init(i + 2));
    }

    ChVectorDynamic<> w(ndof);
    const ChVector3d v_uni(0.4, -0.2, 0.6);
    for (unsigned int i = 0; i < ndof; i += 3) {
        w(i + 0) = v_uni.x();
        w(i + 1) = v_uni.y();
        w(i + 2) = v_uni.z();
    }
    snap.R_mv = R_init;
    model->IntLoadResidual_Mv(0, snap.R_mv, w, 1.0);
    out_sum_Mv = VNULL;
    for (unsigned int i = 0; i < ndof; i += 3) {
        out_sum_Mv += ChVector3d(snap.R_mv(i + 0) - R_init(i + 0), snap.R_mv(i + 1) - R_init(i + 1), snap.R_mv(i + 2) - R_init(i + 2));
    }
    out_total_mass = 1100.0 * lx * ly * lz;

    model->LoadKRMMatrices(1.0, 0.02, 0.5);
    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next()) {
        ChKRMBlock* krm = it->get_data_per_element().GetKRM();
        if (krm)
            snap.krm_blocks.push_back(krm->GetMatrix());
    }

    return snap;
}

struct LoadContainerSnapshot {
    ChVectorDynamic<> R_f;
    ChVectorDynamic<> R_mv;
    std::vector<ChMatrixDynamic<>> krm_blocks;
    std::vector<double> final_T;
};

LoadContainerSnapshot RunLoadContainerCase(int nthreads, double& out_conv_flux_sum) {
    ChSystemSMC sys;
    sys.SetNumThreads(nthreads, 1, 1);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());

    auto field = chrono_types::make_shared<ChFieldTemperature>();
    sys.Add(field);
    auto model = chrono_types::make_shared<ChFEModelThermal>(field);
    sys.Add(model);

    auto material = chrono_types::make_shared<ChMaterial3DThermalLinear>();
    material->SetDensity(1000.0);
    material->SetSpecificHeatCapacity(100.0);
    material->SetThermalConductivity(50.0);
    model->material = material;

    // 4 x 4 x 4 Hex8 mesh -> 4 faces * 16 = 64 boundary surface faces (>= threshold 32)
    const int nx = 4, ny = 4, nz = 4;
    const double lx = 0.2, ly = 0.2, lz = 0.2;
    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(), nx, ny, nz, lx, ly, lz);
    builder.AddToModel(model);

    for (int ix = 0; ix <= nx; ++ix) {
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto node = builder.nodes.at(ix, iy, iz);
                const ChVector3d X = node->GetReferencePos();
                auto& data = field->NodeData(node);
                data.T() = 400.0 + 30.0 * X.x() - 20.0 * X.y() + 15.0 * X.z();
                data.SetFixed(ix == 0);
            }
        }
    }

    auto loads = chrono_types::make_shared<ChLoadContainer>();
    sys.Add(loads);

    const double h_conv = 250.0;
    const double T_inf = 300.0;
    auto add_conv_faces = [&](const std::vector<std::shared_ptr<ChFieldElementSurface>>& faces) {
        for (const auto& face : faces) {
            auto loadable = chrono_types::make_shared<ChFieldElementLoadableSurface>(face, field);
            auto conv = chrono_types::make_shared<ChLoaderHeatConvection>(loadable, field);
            conv->SetSurfaceConvectionCoeff(h_conv);
            conv->SetFluidTemperature(T_inf);
            conv->SetIntegrationPoints(2);
            loads->Add(conv);
        }
    };
    auto add_rad_faces = [&](const std::vector<std::shared_ptr<ChFieldElementSurface>>& faces) {
        for (const auto& face : faces) {
            auto loadable = chrono_types::make_shared<ChFieldElementLoadableSurface>(face, field);
            auto rad = chrono_types::make_shared<ChLoaderHeatRadiation>(loadable, field);
            rad->SetSurfaceEmissivity(0.8);
            rad->SetEnvironmentTemperature(300.0);
            rad->SetIntegrationPoints(2);
            loads->Add(rad);
        }
    };

    add_conv_faces(builder.faces_x_hi);
    add_conv_faces(builder.faces_y_hi);
    add_rad_faces(builder.faces_z_hi);
    add_rad_faces(builder.faces_z_lo);

    sys.Setup();
    loads->Update(0.0, UpdateFlags::UPDATE_ALL);

    const unsigned int ndof = field->GetNumCoordsVelLevel();
    ChVectorDynamic<> R_init = ChVectorDynamic<>::Zero(ndof);

    LoadContainerSnapshot snap;
    snap.R_f = R_init;
    loads->IntLoadResidual_F(0, snap.R_f, 1.0);
    out_conv_flux_sum = snap.R_f.sum();

    ChVectorDynamic<> w = ChVectorDynamic<>::Ones(ndof);
    snap.R_mv = R_init;
    loads->IntLoadResidual_Mv(0, snap.R_mv, w, 1.0);

    loads->LoadKRMMatrices(0.0, 1.0, 0.5);
    for (const auto& load : loads->GetLoadList()) {
        if (load->GetJacobians())
            snap.krm_blocks.push_back(load->GetJacobians()->KRM.GetMatrix());
    }

    auto integrator = chrono_types::make_shared<ChTimestepperEulerImplicit>(&sys);
    sys.SetTimestepper(integrator);
    for (int step = 0; step < 3; ++step)
        sys.DoStepDynamics(0.1);

    for (auto it = field->CreateIteratorOnNodes(); !it->is_end(); it->next())
        snap.final_T.push_back(it->get().second.StateDt()(0));

    return snap;
}

}  // namespace

TEST(FEAParallelReproducible, ChMeshUpdateResidualAndMv) {
    ChVector3d sum_F_1, sum_G_1, sum_Mv_1;
    ChVector3d sum_F_4, sum_G_4, sum_Mv_4;
    double mass_1 = 0.0, mass_4 = 0.0;

    const MeshSnapshot s1 = RunChMeshCase(1, sum_F_1, sum_G_1, sum_Mv_1, mass_1);
    const MeshSnapshot s4 = RunChMeshCase(4, sum_F_4, sum_G_4, sum_Mv_4, mass_4);

    // Analytic checks: self-equilibrated internal forces, total gravity = M*g, total M*v = M*v_uni
    EXPECT_LT(sum_F_1.Length(), 1e-6);
    EXPECT_NEAR(sum_G_1.y(), -mass_1 * 9.81, 1e-7 * mass_1 * 9.81);
    const ChVector3d v_uni(0.5, -1.25, 0.75);
    EXPECT_NEAR((sum_Mv_1 - mass_1 * v_uni).Length(), 0.0, 1e-9 * mass_1);

    ASSERT_EQ(s1.R_internal.size(), s4.R_internal.size());
    for (Eigen::Index i = 0; i < s1.R_internal.size(); ++i) {
        EXPECT_EQ(s1.R_internal(i), s4.R_internal(i)) << "internal force mismatch at DOF " << i;
        EXPECT_EQ(s1.R_gravity(i), s4.R_gravity(i)) << "gravity residual mismatch at DOF " << i;
        EXPECT_EQ(s1.R_mv(i), s4.R_mv(i)) << "Mv residual mismatch at DOF " << i;
    }

    ASSERT_EQ(s1.krm_blocks.size(), s4.krm_blocks.size());
    for (size_t e = 0; e < s1.krm_blocks.size(); ++e) {
        ASSERT_EQ(s1.krm_blocks[e].rows(), s4.krm_blocks[e].rows());
        ASSERT_EQ(s1.krm_blocks[e].cols(), s4.krm_blocks[e].cols());
        for (Eigen::Index r = 0; r < s1.krm_blocks[e].rows(); ++r)
            for (Eigen::Index c = 0; c < s1.krm_blocks[e].cols(); ++c)
                EXPECT_EQ(s1.krm_blocks[e](r, c), s4.krm_blocks[e](r, c)) << "elem " << e;
    }

    ASSERT_EQ(s1.final_pos.size(), s4.final_pos.size());
    for (size_t i = 0; i < s1.final_pos.size(); ++i) {
        EXPECT_EQ(s1.final_pos[i].x(), s4.final_pos[i].x()) << "node " << i;
        EXPECT_EQ(s1.final_pos[i].y(), s4.final_pos[i].y()) << "node " << i;
        EXPECT_EQ(s1.final_pos[i].z(), s4.final_pos[i].z()) << "node " << i;
        EXPECT_EQ(s1.final_vel[i].x(), s4.final_vel[i].x()) << "node " << i;
        EXPECT_EQ(s1.final_vel[i].y(), s4.final_vel[i].y()) << "node " << i;
        EXPECT_EQ(s1.final_vel[i].z(), s4.final_vel[i].z()) << "node " << i;
    }
}

TEST(FEAParallelReproducible, ChFEModelUpdateResidualAndMv) {
    ChVector3d sum_F_1, sum_Mv_1, sum_F_4, sum_Mv_4;
    double mass_1 = 0.0, mass_4 = 0.0;

    const FEModelSnapshot s1 = RunFEModelCase(1, sum_F_1, sum_Mv_1, mass_1);
    const FEModelSnapshot s4 = RunFEModelCase(4, sum_F_4, sum_Mv_4, mass_4);

    // Analytic checks: self-equilibrated internal forces and total M*v = M*v_uni
    EXPECT_LT(sum_F_1.Length(), 1e-6);
    const ChVector3d v_uni(0.4, -0.2, 0.6);
    EXPECT_NEAR((sum_Mv_1 - mass_1 * v_uni).Length(), 0.0, 1e-9 * mass_1);

    ASSERT_EQ(s1.R_f.size(), s4.R_f.size());
    for (Eigen::Index i = 0; i < s1.R_f.size(); ++i) {
        EXPECT_EQ(s1.R_f(i), s4.R_f(i)) << "R_f mismatch at DOF " << i;
        EXPECT_EQ(s1.R_mv(i), s4.R_mv(i)) << "R_mv mismatch at DOF " << i;
    }

    ASSERT_EQ(s1.krm_blocks.size(), s4.krm_blocks.size());
    for (size_t e = 0; e < s1.krm_blocks.size(); ++e) {
        ASSERT_EQ(s1.krm_blocks[e].rows(), s4.krm_blocks[e].rows());
        ASSERT_EQ(s1.krm_blocks[e].cols(), s4.krm_blocks[e].cols());
        for (Eigen::Index r = 0; r < s1.krm_blocks[e].rows(); ++r)
            for (Eigen::Index c = 0; c < s1.krm_blocks[e].cols(); ++c)
                EXPECT_EQ(s1.krm_blocks[e](r, c), s4.krm_blocks[e](r, c)) << "elem " << e;
    }
}

TEST(FEAParallelReproducible, ChLoadContainerHeatedFaces) {
    double flux_1 = 0.0, flux_4 = 0.0;
    const LoadContainerSnapshot s1 = RunLoadContainerCase(1, flux_1);
    const LoadContainerSnapshot s4 = RunLoadContainerCase(4, flux_4);

    // Analytic sign check: T > T_inf everywhere -> net outgoing heat flux (< 0)
    EXPECT_LT(flux_1, -10.0);

    ASSERT_EQ(s1.R_f.size(), s4.R_f.size());
    for (Eigen::Index i = 0; i < s1.R_f.size(); ++i) {
        EXPECT_EQ(s1.R_f(i), s4.R_f(i)) << "R_f mismatch at DOF " << i;
        EXPECT_EQ(s1.R_mv(i), s4.R_mv(i)) << "R_mv mismatch at DOF " << i;
    }

    ASSERT_EQ(s1.krm_blocks.size(), s4.krm_blocks.size());
    for (size_t l = 0; l < s1.krm_blocks.size(); ++l) {
        ASSERT_EQ(s1.krm_blocks[l].rows(), s4.krm_blocks[l].rows());
        ASSERT_EQ(s1.krm_blocks[l].cols(), s4.krm_blocks[l].cols());
        for (Eigen::Index r = 0; r < s1.krm_blocks[l].rows(); ++r)
            for (Eigen::Index c = 0; c < s1.krm_blocks[l].cols(); ++c)
                EXPECT_EQ(s1.krm_blocks[l](r, c), s4.krm_blocks[l](r, c)) << "load " << l;
    }

    ASSERT_EQ(s1.final_T.size(), s4.final_T.size());
    for (size_t i = 0; i < s1.final_T.size(); ++i) {
        EXPECT_EQ(s1.final_T[i], s4.final_T[i]) << "temperature mismatch at node " << i;
    }
}
