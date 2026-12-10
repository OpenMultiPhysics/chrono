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
// Tests for the Simo-Taylor / F-bar mean-dilatation formulation on ChFieldElementHexahedron8
// in ChFEModelDeformation:
// - Consistent tangent stiffness K = -dFi/dx and damping R = -dFi/dv match central differences
//   of the internal forces and preserve exact element stiffness symmetry.
// - Unconstrained Hexa8 has exactly 6 rigid-body zero modes (no hourglass modes), even at nu = 0.4999.
// - Constant-strain patch test on an irregular mesh of distorted hexahedra is exact to machine precision.
// - Near-incompressible uniaxial tension (kappa/mu >= 500) on unconstrained and clamped-end multi-element
//   strips eliminates volumetric locking and intra-element pressure checkerboarding in S_pk2.
// - Near-incompressible cantilever bending recovers compliance instead of locking at kappa/mu >= 500.
//
// =============================================================================

#include <algorithm>
#include <cmath>
#include <vector>

#include "chrono/fea/multiphysics/ChBuilderVolume.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressNeoHookean.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressOgden.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressViscoLinear.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChDirectSolverLS.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

std::shared_ptr<ChMaterial3DStressOgden> MakeNearIncompressibleOgden(double mu, double kappa) {
    auto mat = chrono_types::make_shared<ChMaterial3DStressOgden>();
    mat->CoefficientsMu() = {mu};
    mat->CoefficientsAlpha() = {2.0};
    mat->SetKappa(kappa);
    return mat;
}

// Single distorted Hexa8 with access to internal forces and tangent matrices
class SingleHexaElement {
  public:
    SingleHexaElement(const std::vector<ChVector3d>& X, std::shared_ptr<ChMaterial3DStress> material) {
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->material = material;
        model->SetAutomaticGravity(false);

        for (const auto& pos : X) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(pos);
            nodes.push_back(node);
        }
        element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes)
            displacement->AddNode(node);
        model->InitialDataSetup();
    }

    void SetState(const std::vector<ChVector3d>& x, const std::vector<ChVector3d>* v = nullptr) {
        for (size_t i = 0; i < nodes.size(); i++) {
            displacement->NodeData(nodes[i]).SetPos(x[i]);
            if (v)
                displacement->NodeData(nodes[i]).SetPosDt((*v)[i]);
        }
    }

    ChVectorDynamic<> InternalForces() {
        ChVectorDynamic<> Fi(24);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);
        return Fi;
    }

    ChMatrixDynamic<> Tangent(double Kfactor, double Rfactor) {
        ChMatrixDynamic<> H(24, 24);
        model->ElementComputeKRMmatrices(element, model->ElementData(element), H, Kfactor, Rfactor, 0);
        return H;
    }

    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::shared_ptr<ChFieldElementHexahedron8> element;
};

static std::vector<ChVector3d> DistortedHexahedron() {
    return {ChVector3d(0, 0, 0),   ChVector3d(0.3, 0, 0),        ChVector3d(0.35, 0.23, 0.01), ChVector3d(0, 0.2, 0),
            ChVector3d(0, 0, 0.1), ChVector3d(0.28, 0.01, 0.14), ChVector3d(0.3, 0.2, 0.1),    ChVector3d(0, 0.2, 0.1)};
}

static std::vector<ChVector3d> DeformedState(const std::vector<ChVector3d>& X) {
    const ChVector3d dx[8] = {ChVector3d(0.002, -0.003, 0.001), ChVector3d(0.004, 0.001, -0.002), ChVector3d(-0.001, 0.003, 0.002),  ChVector3d(0.003, -0.002, -0.001),
                              ChVector3d(-0.002, 0.001, 0.003), ChVector3d(0.001, 0.004, -0.003), ChVector3d(-0.003, -0.001, 0.002), ChVector3d(0.002, 0.002, -0.002)};
    std::vector<ChVector3d> x(8);
    for (int i = 0; i < 8; i++)
        x[i] = ChVector3d(1.18 * X[i].x() + 0.12 * X[i].y(), 0.92 * X[i].y() + 0.04 * X[i].z(), 1.04 * X[i].z()) + dx[i];
    return x;
}

// Newton solver for ChSystemSMC with residual convergence tolerance
static int SolveStaticNewton(ChSystemSMC& sys, double rel_tol = 1e-12, int max_iters = 25) {
    sys.Update(UpdateFlags::UPDATE_ALL);
    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL);
    sys.DescriptorPrepareInject();

    const unsigned int n_x = sys.GetNumCoordsPosLevel();
    const unsigned int n_v = sys.GetNumCoordsVelLevel();
    const unsigned int n_c = sys.GetNumConstraints();

    double T = 0;
    ChState X(n_x, &sys);
    ChStateDelta V(n_v, &sys);
    sys.StateGather(X, V, T);
    V.setZero(n_v, &sys);
    sys.StateScatter(X, V, T, UpdateFlags::UPDATE_ALL_NO_VISUAL);

    ChStateDelta Dx(n_v, &sys);
    ChVectorDynamic<> Dl(n_c);
    ChVectorDynamic<> L(n_c);
    ChVectorDynamic<> R(n_v);
    ChVectorDynamic<> Qc(n_c);
    L.setZero();

    double r0 = 0;
    for (int iter = 0; iter < max_iters; ++iter) {
        sys.StateScatter(X, V, T, UpdateFlags::UPDATE_ALL_NO_VISUAL);
        R.setZero();
        Qc.setZero();
        sys.LoadResidual_F(R, 1.0);
        sys.LoadResidual_CqL(R, L, 1.0);
        sys.LoadConstraint_C(Qc, 1.0, 0.0);

        const double r_norm = R.lpNorm<Eigen::Infinity>();
        if (iter == 0)
            r0 = std::max(1.0, r_norm);
        if (r_norm <= rel_tol * r0 && Qc.lpNorm<Eigen::Infinity>() <= rel_tol)
            return iter;

        sys.StateSolveCorrection(Dx, Dl, R, Qc, 0, 0, -1.0, X, V, T, false, UpdateFlags::UPDATE_ALL_NO_VISUAL, true, iter == 0);
        X = X + Dx;
        L += Dl;
    }
    sys.StateScatter(X, V, T, UpdateFlags::UPDATE_ALL);
    return max_iters;
}

// Consistent nodal force distribution on a rectangular grid face [0..ny] x [0..nz] for uniform nominal traction
static void
ApplyUniformTractionX(ChBuilderVolumeBox& builder, std::shared_ptr<ChFieldDisplacement3D> field, int ix, int ny, int nz, double Wy, double Wz, double nominal_stress_x) {
    const double cell_area = (Wy / ny) * (Wz / nz);
    for (int iy = 0; iy <= ny; ++iy) {
        const double wy = (iy == 0 || iy == ny) ? 0.5 : 1.0;
        for (int iz = 0; iz <= nz; ++iz) {
            const double wz = (iz == 0 || iz == nz) ? 0.5 : 1.0;
            const double nodal_fx = nominal_stress_x * cell_area * wy * wz;
            field->NodeData(builder.nodes.at(ix, iy, iz)).SetLoad(ChVector3d(nodal_fx, 0, 0));
        }
    }
}

// Compute maximum intra-element spread of hydrostatic Cauchy pressure (1/3 * tr(sigma)) across quadrature points
static double MaxIntraElementPressureSpread(std::shared_ptr<ChFEModelDeformation> model) {
    double max_spread = 0;
    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next()) {
        auto elem = it->get_element();
        const int npts = elem->GetNumMaterialPoints();
        double p_min = 1e300;
        double p_max = -1e300;
        for (int q = 0; q < npts; ++q) {
            auto* aux = static_cast<ChFieldDataAuxiliaryDeformation*>(it->get_data_per_matpoint_aux(q));
            ChMatrix33d S;
            aux->S_pk2.ConvertToMatrix(S);
            const double det_F = aux->F.determinant();
            const ChMatrix33d sigma = (1.0 / det_F) * aux->F * S * aux->F.transpose();
            const double p = sigma.trace() / 3.0;
            p_min = std::min(p_min, p);
            p_max = std::max(p_max, p);
        }
        max_spread = std::max(max_spread, p_max - p_min);
    }
    return max_spread;
}

}  // namespace

TEST(FEA_hexa8_mean_dilatation, consistent_tangent_and_symmetry) {
    const auto X = DistortedHexahedron();
    const auto x = DeformedState(X);

    auto stv = chrono_types::make_shared<ChMaterial3DStressStVenant>(1e7, 0.499);
    auto nh = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(1e7, 0.499);
    auto ogden = MakeNearIncompressibleOgden(0.4e6, 200e6);
    auto plastic = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(2e11, 0.499, 250e6);
    plastic->SetIsotropicHardeningModulus(2e9);

    struct MatCase {
        std::shared_ptr<ChMaterial3DStress> mat;
        double sym_tol;
        double fd_tol;
    };
    // ChMaterial3DStressOgden inherits ChMaterial3DStress's finite-difference constitutive tangent
    // (forward difference step ~1e-7), so its baseline tangent symmetry/FD accuracy is O(1e-6).
    const std::vector<MatCase> cases = {
        {stv, 1e-12, 1e-6},
        {nh, 1e-12, 1e-6},
        {ogden, 1e-6, 5e-6},
        {plastic, 1e-12, 1e-6},
    };
    for (const auto& c : cases) {
        SingleHexaElement hex(X, c.mat);
        hex.SetState(x);

        const ChMatrixDynamic<> K = hex.Tangent(1, 0);
        const double scale = K.cwiseAbs().maxCoeff();
        EXPECT_LT((K - K.transpose()).cwiseAbs().maxCoeff(), c.sym_tol * scale);

        ChMatrixDynamic<> K_fd(24, 24);
        const double h = 1e-7;
        for (int j = 0; j < 24; ++j) {
            std::vector<ChVector3d> xp = x;
            std::vector<ChVector3d> xm = x;
            xp[j / 3][j % 3] += h;
            xm[j / 3][j % 3] -= h;
            hex.SetState(xp);
            const ChVectorDynamic<> Fp = hex.InternalForces();
            hex.SetState(xm);
            const ChVectorDynamic<> Fm = hex.InternalForces();
            K_fd.col(j) = -(Fp - Fm) / (2 * h);
        }
        hex.SetState(x);
        EXPECT_LT((K - K_fd).cwiseAbs().maxCoeff(), c.fd_tol * scale);
    }

    // Rate-dependent viscous damping tangent check (R = -dFi/dv and symmetry of K/R;
    // note ChMaterial3DStressViscoLinear returns C = 0, omitting the convective D * d(E_dot)/dx term in K)
    auto visco = chrono_types::make_shared<ChMaterial3DStressViscoLinear>();
    visco->SetDeviatoricDamping(5e3);
    visco->SetVolumetricDamping(1e6);
    SingleHexaElement hex_v(X, visco);
    std::vector<ChVector3d> v(8);
    for (int i = 0; i < 8; ++i)
        v[i] = ChVector3d(0.2 * X[i].y(), -0.1 * X[i].x() + 0.05 * X[i].z(), 0.15 * X[i].x());
    hex_v.SetState(x, &v);

    const ChMatrixDynamic<> K_v = hex_v.Tangent(1, 0);
    const ChMatrixDynamic<> R = hex_v.Tangent(0, 1);
    EXPECT_LT((K_v - K_v.transpose()).cwiseAbs().maxCoeff(), 1e-12 * K_v.cwiseAbs().maxCoeff());
    EXPECT_LT((R - R.transpose()).cwiseAbs().maxCoeff(), 1e-12 * R.cwiseAbs().maxCoeff());

    ChMatrixDynamic<> R_fd(24, 24);
    const double h = 1e-7;
    for (int j = 0; j < 24; ++j) {
        std::vector<ChVector3d> vp = v, vm = v;
        vp[j / 3][j % 3] += h;
        vm[j / 3][j % 3] -= h;
        hex_v.SetState(x, &vp);
        const ChVectorDynamic<> Fpv = hex_v.InternalForces();
        hex_v.SetState(x, &vm);
        const ChVectorDynamic<> Fmv = hex_v.InternalForces();
        R_fd.col(j) = -(Fpv - Fmv) / (2 * h);
    }
    EXPECT_LT((R - R_fd).cwiseAbs().maxCoeff(), 1e-6 * R.cwiseAbs().maxCoeff());
}

TEST(FEA_hexa8_mean_dilatation, no_hourglass_modes) {
    // At nu = 0.4999 (kappa / mu = 5000), unconstrained Hexa8 must have exactly 6 zero rigid-body modes
    const double E_nh = 1.2e6;
    const double nu_nh = 0.4999;
    SingleHexaElement hex_nh(DistortedHexahedron(), chrono_types::make_shared<ChMaterial3DStressNeoHookean>(E_nh, nu_nh));
    hex_nh.SetState(DistortedHexahedron());
    const ChMatrixDynamic<> K_nh = hex_nh.Tangent(1, 0);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig_nh(K_nh);
    const auto& evals_nh = eig_nh.eigenvalues();
    const double max_eval_nh = evals_nh(23);
    for (int i = 0; i < 6; ++i)
        EXPECT_LT(std::abs(evals_nh(i)), 1e-11 * max_eval_nh);
    EXPECT_GT(evals_nh(6), 1e-6 * max_eval_nh);

    // Also verify Ogden (numerical FD constitutive tangent -> O(1e-7) nullspace floor) has 18 positive modes
    const double mu = 0.4e6;
    const double kappa = 2000e6;
    SingleHexaElement hex(DistortedHexahedron(), MakeNearIncompressibleOgden(mu, kappa));
    hex.SetState(DistortedHexahedron());
    const ChMatrixDynamic<> K = 0.5 * (hex.Tangent(1, 0) + hex.Tangent(1, 0).transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(K);
    const auto& evals = eig.eigenvalues();
    const double max_eval = evals(23);
    for (int i = 0; i < 6; ++i)
        EXPECT_LT(std::abs(evals(i)), 1e-7 * max_eval);
    EXPECT_GT(evals(6), 1e-6 * max_eval);
}

TEST(FEA_hexa8_mean_dilatation, constant_strain_patch_test) {
    ChSystemSMC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(displacement);
    auto model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
    model->SetAutomaticGravity(false);
    model->material = MakeNearIncompressibleOgden(0.4e6, 200e6);
    sys.Add(model);

    ChBuilderVolumeBox builder;
    builder.BuildVolume(ChFrame<>(), 2, 2, 2, 1.0, 1.0, 1.0);
    // Distort interior node and a face-center node in reference geometry so elements are non-parallelepiped
    builder.nodes.at(1, 1, 1)->Set(ChVector3d(0.56, 0.44, 0.55));
    builder.nodes.at(2, 1, 1)->Set(ChVector3d(1.0, 0.54, 0.47));
    builder.AddToModel(model);

    // Affine finite-strain + rotation map x = F0 * X + c
    ChMatrix33d R_rot;
    R_rot.SetFromCardanAnglesXYZ(ChVector3d(0.15, -0.1, 0.2));
    ChMatrix33d U_stretch;
    U_stretch.setZero();
    U_stretch(0, 0) = 1.25;
    U_stretch(1, 1) = 0.90;
    U_stretch(2, 2) = 1.0 / (1.25 * 0.90) * 1.001;
    const ChMatrix33d F0 = R_rot * U_stretch;
    const ChVector3d c_shift(0.1, -0.05, 0.03);

    for (int ix = 0; ix <= 2; ++ix) {
        for (int iy = 0; iy <= 2; ++iy) {
            for (int iz = 0; iz <= 2; ++iz) {
                auto node = builder.nodes.at(ix, iy, iz);
                const bool on_boundary = (ix == 0 || ix == 2 || iy == 0 || iy == 2 || iz == 0 || iz == 2);
                const ChVector3d x_affine = F0 * node->GetReferencePos() + c_shift;
                if (on_boundary) {
                    displacement->NodeData(node).SetPos(x_affine);
                    displacement->NodeData(node).SetFixed(true);
                } else {
                    // Start interior node away from exact equilibrium
                    displacement->NodeData(node).SetPos(x_affine + ChVector3d(0.03, -0.02, 0.025));
                }
            }
        }
    }

    const int iters = SolveStaticNewton(sys, 1e-13, 25);
    EXPECT_LT(iters, 15);

    auto interior = builder.nodes.at(1, 1, 1);
    const ChVector3d x_expected = F0 * interior->GetReferencePos() + c_shift;
    EXPECT_LT((displacement->NodeData(interior).GetPos() - x_expected).Length(), 1e-12);

    ChStressTensor<> S_expected;
    model->material->ComputeStress(S_expected, F0, nullptr, nullptr, nullptr);
    const double S_scale = S_expected.norm();
    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next()) {
        auto elem = it->get_element();
        for (int q = 0; q < elem->GetNumMaterialPoints(); ++q) {
            auto* aux = static_cast<ChFieldDataAuxiliaryDeformation*>(it->get_data_per_matpoint_aux(q));
            EXPECT_LT((aux->S_pk2 - S_expected).norm(), 1e-10 * S_scale);
        }
    }
}

TEST(FEA_hexa8_mean_dilatation, near_incompressible_uniaxial_tension) {
    // Near-incompressible rubber strip: kappa = 200 MPa, mu = 0.4 MPa (kappa/mu = 500, nu ~ 0.499)
    const double mu = 0.4e6;
    const double kappa = 200e6;
    const double L = 0.6;
    const double W = 0.06;
    const int nx = 12, ny = 2, nz = 2;

    // 1D incompressible Neo-Hookean uniaxial curve: P11(lambda) = mu * (lambda - lambda^-2)
    // Target nominal traction giving ~10% axial strain (lambda ~ 1.1)
    const double lambda_target = 1.1;
    const double nominal_stress = mu * (lambda_target - 1.0 / (lambda_target * lambda_target));

    auto run_clamped_strip = [&](bool use_fbar, double& out_spread) {
        ChSystemSMC sys;
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

        auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        sys.Add(displacement);
        auto model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->SetAutomaticGravity(false);
        model->SetMeanDilatation(use_fbar);
        model->material = MakeNearIncompressibleOgden(mu, kappa);
        sys.Add(model);

        ChBuilderVolumeBox builder;
        builder.BuildVolume(ChFrame<>(), nx, ny, nz, L, W, W);
        builder.AddToModel(model);

        for (int iy = 0; iy <= ny; ++iy)
            for (int iz = 0; iz <= nz; ++iz)
                displacement->NodeData(builder.nodes.at(0, iy, iz)).SetFixed(true);

        ApplyUniformTractionX(builder, displacement, nx, ny, nz, W, W, nominal_stress);

        SolveStaticNewton(sys, 1e-11, 25);

        double u_avg = 0;
        int count = 0;
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto node = builder.nodes.at(nx, iy, iz);
                u_avg += displacement->NodeData(node).GetPos().x() - node->GetReferencePos().x();
                ++count;
            }
        }
        out_spread = MaxIntraElementPressureSpread(model);
        return u_avg / count;
    };

    double spread_fbar = 0;
    double spread_full = 0;
    const double u_fbar = run_clamped_strip(true, spread_fbar);
    const double u_full = run_clamped_strip(false, spread_full);

    const double u_analytic = (lambda_target - 1.0) * L;

    // Standard full integration locks and exhibits strong pressure checkerboarding across Gauss points
    EXPECT_GT(spread_full, 1e-2 * nominal_stress);
    EXPECT_LT(u_full, u_fbar);

    // Mean-dilatation eliminates intra-element pressure oscillation and matches analytic tension closely
    // (small residual difference ~1% comes from clamping lateral contraction at the x = 0 face)
    EXPECT_LT(spread_fbar, 1e-10 * nominal_stress);
    EXPECT_NEAR(u_fbar, u_analytic, 0.025 * u_analytic);

    // Unconstrained uniaxial tension with Neo-Hookean (kappa/mu >= 500) matches exact compressible curve
    {
        const double E_nh = 3.0 * mu * (1.0 - mu / (3.0 * kappa));  // nu ~ 0.499
        const double nu_nh = 0.5 - E_nh / (6.0 * kappa);
        auto nh_mat = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(E_nh, nu_nh);
        SingleHexaElement hex({ChVector3d(0, 0, 0), ChVector3d(1, 0, 0), ChVector3d(1, 1, 0), ChVector3d(0, 1, 0), ChVector3d(0, 0, 1), ChVector3d(1, 0, 1), ChVector3d(1, 1, 1),
                               ChVector3d(0, 1, 1)},
                              nh_mat);

        const double lam1 = 1.25;
        const double mu_nh = nh_mat->GetShearModulus();
        const double lam_lame = nh_mat->GetLameFirstParam();
        // Exact lateral stretch from S22 = mu*(1 - lam2^-2) + lambda*ln(lam1*lam2^2)*lam2^-2 = 0
        double lam2 = 1.0 / std::sqrt(lam1);
        for (int it = 0; it < 20; ++it) {
            const double J = lam1 * lam2 * lam2;
            const double g = mu_nh * (lam2 * lam2 - 1.0) + lam_lame * std::log(J);
            const double dg = 2.0 * mu_nh * lam2 + 2.0 * lam_lame / lam2;
            lam2 -= g / dg;
        }
        const double J_exact = lam1 * lam2 * lam2;
        const double S11_exact = mu_nh * (1.0 - 1.0 / (lam1 * lam1)) + lam_lame * std::log(J_exact) / (lam1 * lam1);
        const double P11_exact = lam1 * S11_exact;

        std::vector<ChVector3d> x_def = {ChVector3d(0, 0, 0),    ChVector3d(lam1, 0, 0),    ChVector3d(lam1, lam2, 0),    ChVector3d(0, lam2, 0),
                                         ChVector3d(0, 0, lam2), ChVector3d(lam1, 0, lam2), ChVector3d(lam1, lam2, lam2), ChVector3d(0, lam2, lam2)};
        hex.SetState(x_def);
        const ChVectorDynamic<> Fi = hex.InternalForces();
        double Fx_end = 0;
        for (int i : {1, 2, 5, 6})
            Fx_end += Fi(3 * i + 0);
        // Internal force opposes applied tension: sum(Fx_end) = -P11_exact * A0 (A0 = 1)
        EXPECT_NEAR(-Fx_end, P11_exact, 1e-10 * P11_exact);
    }
}

TEST(FEA_hexa8_mean_dilatation, cantilever_bending_unlocks) {
    // Near-incompressible cantilever beam: kappa = 200 MPa, mu = 0.4 MPa (nu ~ 0.499)
    const double mu = 0.4e6;
    const double kappa = 200e6;
    const double E_eff = 9.0 * kappa * mu / (3.0 * kappa + mu);
    const double L = 0.8;
    const double H = 0.1;
    const double W = 0.1;
    const int nx = 24, ny = 2, nz = 2;

    const double I_y = W * H * H * H / 12.0;
    const double tip_force = 0.5;  // small deflection regime (~8.5 mm)
    const double delta_eb = tip_force * L * L * L / (3.0 * E_eff * I_y);

    auto run_cantilever = [&](bool use_fbar) {
        ChSystemSMC sys;
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

        auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        sys.Add(displacement);
        auto model = chrono_types::make_shared<ChFEModelDeformation>(displacement);
        model->SetAutomaticGravity(false);
        model->SetMeanDilatation(use_fbar);
        model->material = MakeNearIncompressibleOgden(mu, kappa);
        sys.Add(model);

        ChBuilderVolumeBox builder;
        builder.BuildVolume(ChFrame<>(), nx, ny, nz, L, H, W);
        builder.AddToModel(model);

        for (int iy = 0; iy <= ny; ++iy)
            for (int iz = 0; iz <= nz; ++iz)
                displacement->NodeData(builder.nodes.at(0, iy, iz)).SetFixed(true);

        // Apply tip shear distributed across the x = L end face
        const double cell_area = (H / ny) * (W / nz);
        const double area = H * W;
        for (int iy = 0; iy <= ny; ++iy) {
            const double wy = (iy == 0 || iy == ny) ? 0.5 : 1.0;
            for (int iz = 0; iz <= nz; ++iz) {
                const double wz = (iz == 0 || iz == nz) ? 0.5 : 1.0;
                const double fy = tip_force * (cell_area * wy * wz / area);
                displacement->NodeData(builder.nodes.at(nx, iy, iz)).SetLoad(ChVector3d(0, fy, 0));
            }
        }

        SolveStaticNewton(sys, 1e-11, 25);

        double v_avg = 0;
        int count = 0;
        for (int iy = 0; iy <= ny; ++iy) {
            for (int iz = 0; iz <= nz; ++iz) {
                auto node = builder.nodes.at(nx, iy, iz);
                v_avg += displacement->NodeData(node).GetPos().y() - node->GetReferencePos().y();
                ++count;
            }
        }
        return v_avg / count;
    };

    const double v_fbar = run_cantilever(true);
    const double v_full = run_cantilever(false);

    // Standard full integration suffers severe volumetric locking (< 55% of beam deflection on 24x2x2)
    EXPECT_LT(v_full, 0.55 * delta_eb);
    EXPECT_GT(v_fbar, 1.8 * v_full);
    // F-bar eliminates volumetric locking (remaining ~4% stiffening on 2x24 mesh is Q1 shear locking)
    EXPECT_GT(v_fbar, 0.90 * delta_eb);
    EXPECT_LT(v_fbar, 1.05 * delta_eb);
}

TEST(FEA_hexa8_mean_dilatation, singular_and_inverted_element_guards) {
    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    model->material = chrono_types::make_shared<ChMaterial3DStressNeoHookean>(1e7, 0.49);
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
