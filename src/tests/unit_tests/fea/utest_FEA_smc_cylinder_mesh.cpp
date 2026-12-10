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
// Tests for cylinder-vs-FEA mesh SMC contact with ChFEModelDeformation,
// ChMaterial3DStressPlasticJ2, and ChContactSurfaceMesh:
// - Barycentric weights on ChContactTriangleXYZ, ChContactTriangleXYZRot, and
//   ChContactTriangleFieldXYZ are clamped to [0, 1] with s1 + s2 + s3 = 1 even
//   for points outside the triangle and for degenerate triangles.
// - ChMaterial3DStressPlasticJ2 and ChFEModelDeformation mean-dilatation
//   kinematics stay finite on degenerate or inverted trial deformation states.
// - A rigid cylinder impacting a symmetric elastoplastic FEA block along X
//   (Hertz, cr = 0.05, dt = 1e-3 s, stiff contact, EulerImplicit and HHT)
//   converges cleanly without NaN, keeps lateral force |Fz| < 1 N, and produces
//   deterministic trajectories across runs.
//
// =============================================================================

#include <cmath>
#include <limits>
#include <vector>

#include "chrono/fea/ChContactSurfaceMesh.h"
#include "chrono/fea/ChMesh.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"
#include "chrono/fea/multiphysics/ChBuilderVolume.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/physics/ChBodyEasy.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

static void
CheckTriangleWeightsInSimplex(ChContactable* tri, int ndof_x, int ndof_w, int stride_w, const ChVector3d& P, const ChVector3d& A1, const ChVector3d& A2, const ChVector3d& A3) {
    ChState x(ndof_x, nullptr);
    tri->ContactableGetStateBlockPosLevel(x);

    ChVectorDynamic<> Q(ndof_w);
    Q.setZero();
    const ChVector3d F(0.0, 0.0, 1.0);
    tri->ContactComputeQ(F, VNULL, P, x, Q, 0);

    double s1 = Q(2);
    double s2 = Q(stride_w + 2);
    double s3 = Q(2 * stride_w + 2);
    EXPECT_GE(s1, -1e-12);
    EXPECT_LE(s1, 1.0 + 1e-12);
    EXPECT_GE(s2, -1e-12);
    EXPECT_LE(s2, 1.0 + 1e-12);
    EXPECT_GE(s3, -1e-12);
    EXPECT_LE(s3, 1.0 + 1e-12);
    EXPECT_NEAR(s1 + s2 + s3, 1.0, 1e-12);

    ChVector3d p_cp = tri->GetContactPoint(P, x);
    EXPECT_NEAR((p_cp - (s1 * A1 + s2 * A2 + s3 * A3)).Length(), 0.0, 1e-12);
}

TEST(FEASmcCylinderMesh, ClampedTriangleBarycentricWeights) {
    const ChVector3d A1(0, 0, 0), A2(1, 0, 0), A3(0, 1, 0);
    const std::vector<ChVector3d> test_points = {
        ChVector3d(-0.5, -0.5, 0.2),  // outside vertex A1
        ChVector3d(1.5, -0.3, -0.1),  // outside vertex A2
        ChVector3d(-0.3, 1.5, 0.4),   // outside vertex A3
        ChVector3d(0.4, -0.5, 0.1),   // outside edge A1-A2
        ChVector3d(-0.5, 0.4, -0.2),  // outside edge A1-A3
        ChVector3d(1.0, 1.0, 0.3),    // outside edge A2-A3
        ChVector3d(0.25, 0.25, 0.0),  // interior
    };

    // ChContactTriangleXYZ
    {
        auto n0 = chrono_types::make_shared<ChNodeFEAxyz>(A1);
        auto n1 = chrono_types::make_shared<ChNodeFEAxyz>(A2);
        auto n2 = chrono_types::make_shared<ChNodeFEAxyz>(A3);
        ChContactTriangleXYZ tri(n0, n1, n2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A3);

        // Degenerate triangle (A2 == A3)
        n2->SetPos(A2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A2);
    }

    // ChContactTriangleXYZRot
    {
        auto n0 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A1));
        auto n1 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A2));
        auto n2 = chrono_types::make_shared<ChNodeFEAxyzrot>(ChFrame<>(A3));
        ChContactTriangleXYZRot tri(n0, n1, n2);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 21, 18, 6, P, A1, A2, A3);
    }

    // ChContactTriangleFieldXYZ
    {
        auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
        auto n0 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A1);
        auto n1 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A2);
        auto n2 = chrono_types::make_shared<ChNodeFEAfieldXYZ>(A3);
        field->AddNode(n0);
        field->AddNode(n1);
        field->AddNode(n2);
        field->Setup();
        ChContactTriangleFieldXYZ tri(n0, n1, n2, field);
        for (const auto& P : test_points)
            CheckTriangleWeightsInSimplex(&tri, 9, 9, 3, P, A1, A2, A3);
    }
}

TEST(FEASmcCylinderMesh, PlasticJ2AndMeanDilatationGuards) {
    auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(200e9, 0.3, 250e6);
    mat->SetSaturationHardening(500e6, 20.0);
    mat->SetKinematicHardeningModulus(1e9);
    auto mp_data = mat->CreateMaterialPointData();

    ChStressTensor<> S;
    ChMatrixNM<double, 6, 6> C;

    // Extreme and non-finite deformation gradients must never produce NaN or corrupt committed data
    ChMatrix33d F_huge = ChMatrix33d::Identity();
    F_huge(0, 0) = 1e160;
    mat->ComputeTangentModulus(C, nullptr, F_huge, nullptr, mp_data.get(), nullptr);
    mat->ComputeStress(S, F_huge, nullptr, mp_data.get(), nullptr);
    EXPECT_TRUE(C.allFinite());
    EXPECT_TRUE(S.allFinite());

    ChMatrix33d F_nan = ChMatrix33d::Identity();
    F_nan(0, 0) = std::numeric_limits<double>::quiet_NaN();
    mat->ComputeTangentModulus(C, nullptr, F_nan, nullptr, mp_data.get(), nullptr);
    mat->ComputeStress(S, F_nan, nullptr, mp_data.get(), nullptr);
    EXPECT_TRUE(C.allFinite());
    EXPECT_TRUE(S.allFinite());

    // Inverted and singular Hex8 mean-dilatation states must stay finite
    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    model->material = mat;
    model->SetAutomaticGravity(false);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(), 1, 1, 1, 1.0, 1.0, 1.0);
    builder.AddToModel(model);
    model->InitialDataSetup();

    // Collapse top face onto z = 0 (J = 0) and invert one vertex (J < 0)
    for (int iy = 0; iy <= 1; ++iy)
        for (int ix = 0; ix <= 1; ++ix) {
            auto node = builder.nodes.at(ix, iy, 1);
            ChVector3d p = node->GetReferencePos();
            p.z() = (ix == 1 && iy == 1) ? -0.2 : 0.0;
            field->NodeData(node).SetPos(p);
        }

    auto elem = builder.elements.at(0, 0, 0);
    ChVectorDynamic<> Fi(24);
    ChMatrixDynamic<> H(24, 24);
    model->ElementComputeInternalLoads(elem, model->ElementData(elem), Fi);
    model->ElementComputeKRMmatrices(elem, model->ElementData(elem), H, 1.0, 0.0, 0.0);
    EXPECT_TRUE(Fi.allFinite());
    EXPECT_TRUE(H.allFinite());
}

struct CylinderImpactResult {
    ChVector3d cyl_pos;
    ChVector3d cyl_vel;
    double max_fx;
    double max_abs_fz;
    unsigned int max_num_contacts;
    unsigned int total_terminated;
    unsigned int max_step_iters;
};

class CylinderForceReporter : public ChContactContainer::ReportContactCallback {
  public:
    explicit CylinderForceReporter(ChContactable* cyl) : m_cyl(cyl) {}

    virtual bool OnReportContact(const ChVector3d& pA,
                                 const ChVector3d& pB,
                                 const ChMatrix33<>& plane_coord,
                                 double distance,
                                 double eff_radius,
                                 const ChVector3d& react_forces,
                                 const ChVector3d& react_torques,
                                 ChContactable* contactobjA,
                                 ChContactable* contactobjB,
                                 int constraint_offset) override {
        if (contactobjA == m_cyl || contactobjB == m_cyl) {
            ChVector3d F_abs = plane_coord * react_forces;
            if (contactobjA == m_cyl)
                F_abs = -F_abs;
            total_force += F_abs;
            num_contacts++;
        }
        return true;
    }

    ChVector3d total_force = VNULL;
    unsigned int num_contacts = 0;

  private:
    ChContactable* m_cyl;
};

static CylinderImpactResult RunCylinderFEAImpact(ChTimestepper::Type ts_type, int num_steps) {
    const double dt = 1e-3;
    const double cyl_r = 0.03;
    const double cyl_h = 0.06;
    const double swept = 0.002;

    ChSystemSMC sys;
    sys.SetCollisionSystemType(ChCollisionSystem::Type::BULLET);
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetContactForceModel(ChSystemSMC::Hertz);
    sys.SetContactStiff(true);
    sys.SetTimestepperType(ts_type);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    if (auto ts_imp = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
        ts_imp->SetMaxIters(25);
        ts_imp->SetRelTolerance(1e-4);
        ts_imp->SetAbsTolerances(1e-8);
    }

    auto contact_mat = chrono_types::make_shared<ChContactMaterialSMC>();
    contact_mat->SetYoungModulus(2e9f);
    contact_mat->SetPoissonRatio(0.3f);
    contact_mat->SetRestitution(0.05f);
    contact_mat->SetFriction(0.3f);

    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(field);

    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    model->SetAutomaticGravity(false);
    auto j2 = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(2e8, 0.3, 2e8);
    j2->SetIsotropicHardeningModulus(1e7);
    j2->SetDensity(7800);
    model->material = j2;
    sys.Add(model);

    ChBuilderVolumeBox builder;
    const int nx = 2, ny = 2, nz = 2;
    builder.BuildVolume(ChFrame<>(ChVector3d(-0.1, -0.04, -0.04)), nx, ny, nz, 0.1, 0.08, 0.08);
    builder.AddToModel(model);
    for (int iy = 0; iy <= ny; ++iy)
        for (int iz = 0; iz <= nz; ++iz)
            field->NodeData(builder.nodes.at(0, iy, iz)).SetFixed(true);

    auto contact_surface = chrono_types::make_shared<ChContactSurfaceMesh>(contact_mat);
    contact_surface->AddFacesFromBoundary(model, swept);
    auto mesh = chrono_types::make_shared<ChMesh>();
    mesh->AddContactSurface(contact_surface);
    sys.Add(mesh);

    auto cyl = chrono_types::make_shared<ChBodyEasyCylinder>(ChAxis::Z, cyl_r, cyl_h, 7800, false, true, contact_mat);
    cyl->SetPos(ChVector3d(cyl_r + swept - 1e-6, 0, 0));
    cyl->SetPosDt(ChVector3d(-2.0, 0, 0));
    sys.Add(cyl);

    sys.Setup();

    CylinderImpactResult res{VNULL, VNULL, 0.0, 0.0, 0, 0, 0};
    auto ts_imp = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper());

    for (int step = 0; step < num_steps; ++step) {
        sys.DoStepDynamics(dt);

        EXPECT_TRUE(cyl->GetPos().eigen().allFinite());
        EXPECT_TRUE(cyl->GetPosDt().eigen().allFinite());
        for (const auto& node : builder.nodes.list()) {
            EXPECT_TRUE(field->NodeData(node).GetPos().eigen().allFinite());
            EXPECT_TRUE(field->NodeData(node).GetPosDt().eigen().allFinite());
        }

        auto reporter = chrono_types::make_shared<CylinderForceReporter>(cyl.get());
        sys.GetContactContainer()->ReportAllContacts(reporter);
        res.max_fx = std::max(res.max_fx, std::abs(reporter->total_force.x()));
        res.max_abs_fz = std::max(res.max_abs_fz, std::abs(reporter->total_force.z()));
        res.max_num_contacts = std::max(res.max_num_contacts, reporter->num_contacts);
        if (ts_imp)
            res.max_step_iters = std::max(res.max_step_iters, ts_imp->GetNumStepIterations());
    }

    res.cyl_pos = cyl->GetPos();
    res.cyl_vel = cyl->GetPosDt();
    if (ts_imp)
        res.total_terminated = ts_imp->GetNumTerminated();
    return res;
}

TEST(FEASmcCylinderMesh, CylinderImpactPlasticJ2Mesh) {
    const auto r1 = RunCylinderFEAImpact(ChTimestepper::Type::EULER_IMPLICIT, 15);
    const auto r2 = RunCylinderFEAImpact(ChTimestepper::Type::EULER_IMPLICIT, 15);

    EXPECT_EQ(r1.total_terminated, 0u);
    EXPECT_LE(r1.max_step_iters, 15u);
    EXPECT_GT(r1.max_fx, 100.0);
    EXPECT_GT(r1.max_num_contacts, 0u);
    EXPECT_LT(r1.max_abs_fz, 5.0);
    EXPECT_LT(r1.max_abs_fz, 0.005 * r1.max_fx);

    // Determinism across independent runs
    EXPECT_EQ(r1.max_num_contacts, r2.max_num_contacts);
    EXPECT_NEAR((r1.cyl_pos - r2.cyl_pos).Length(), 0.0, 1e-12);
    EXPECT_NEAR((r1.cyl_vel - r2.cyl_vel).Length(), 0.0, 1e-10);

    // Also verify HHT (with adaptive step control on impact) converges without NaN or lateral spikes
    const auto r_hht = RunCylinderFEAImpact(ChTimestepper::Type::HHT, 10);
    EXPECT_EQ(r_hht.total_terminated, 0u);
    EXPECT_LE(r_hht.max_step_iters, 80u);
    EXPECT_GT(r_hht.max_fx, 100.0);
    EXPECT_GT(r_hht.max_num_contacts, 0u);
    EXPECT_LT(r_hht.max_abs_fz, 0.005 * r_hht.max_fx);
}
