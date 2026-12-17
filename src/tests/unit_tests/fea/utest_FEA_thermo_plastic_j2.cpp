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
// Unit tests for coupled thermo-elastoplasticity with ChMaterial3DStressPlasticJ2
// and ChFEModelThermoDeformation:
//
// 1. Isothermal regression: matches analytic J2 yield and linear hardening
//    identically when thermal softening and Taylor-Quinney heating are off,
//    and reproduces zero stress / zero plastic strain under free thermal expansion.
// 2. Temperature-dependent softening: sigma_y(T), H_iso(T), and E(T) via
//    ChFunction reduce uniaxial yield stress and hardening slope to the exact
//    prescribed values at elevated temperature, and trigger thermal yielding
//    under fixed strain when heated.
// 3. Material and element tangent verification: central finite differences of
//    stress, incremental plastic work, and coupled 32x32 element residuals match
//    the analytic sensitivities and consistent tangent blocks.
// 4. Coupled adiabatic Taylor-Quinney plastic heating (beta = 0.9): transient
//    coupled ChSystemSMC runs (Euler implicit and HHT) match the analytic
//    temperature rise dT = beta * W_p / (rho * c_p * V) and energy balance.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressPlasticJ2.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/functions/ChFunctionConst.h"
#include "chrono/functions/ChFunctionInterp.h"
#include "chrono/functions/ChFunctionRamp.h"
#include "chrono/physics/ChLinkBase.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/solver/ChConstraintNgeneric.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperHHT.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

namespace {

// Single-component displacement constraint on one node of a ChFieldDisplacement3D,
// enforcing x_axis(t) = offset_func(t) for symmetry and displacement-driven ChSystem tests.
class CoordConstraint : public ChLinkBase {
  public:
    CoordConstraint() : m_axis(0), m_react(0.0) { m_offset = chrono_types::make_shared<ChFunctionConst>(0.0); }

    void Initialize(std::shared_ptr<ChNodeFEAbase> node, std::shared_ptr<ChFieldDisplacement3D> field, int axis, std::shared_ptr<ChFunction> offset_func) {
        m_node = node;
        m_field = field;
        m_axis = axis;
        m_offset = offset_func;

        std::vector<ChVariables*> vars = {&m_field->GetNodeDataPointer(m_node)->GetVariable()};
        m_constraint.SetVariables(vars);
        LoadConstraintJacobians();
    }

    virtual CoordConstraint* Clone() const override { return new CoordConstraint(*this); }
    virtual unsigned int GetNumAffectedCoords() override { return 3; }
    virtual unsigned int GetNumConstraintsBilateral() override { return 1; }

    virtual ChVectorDynamic<> GetConstraintViolation() const override {
        ChVectorN<double, 1> C;
        C(0) = m_field->GetNodeDataPointer(m_node)->State()(m_axis) - m_offset->GetVal(GetChTime());
        return C;
    }

    virtual void Update(double time, UpdateFlags update_flags) override { ChPhysicsItem::Update(time, update_flags); }

    virtual void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override { L(off_L) = m_react; }
    virtual void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override { m_react = L(off_L); }

    virtual void IntLoadResidual_CqL(const unsigned int off_L, ChVectorDynamic<>& R, const ChVectorDynamic<>& L, const double c) override {
        if (!IsActive())
            return;
        m_constraint.AddJacobianTransposedTimesScalarInto(R, L(off_L) * c);
    }

    virtual void IntLoadConstraint_C(const unsigned int off_L, ChVectorDynamic<>& Qc, const double c, const double c_vel, bool do_clamp, double recovery_clamp) override {
        if (!IsActive())
            return;
        (void)c_vel;
        (void)do_clamp;
        (void)recovery_clamp;
        Qc(off_L) += c * GetConstraintViolation()(0);
    }

    virtual void IntLoadConstraint_Ct(const unsigned int off_L, ChVectorDynamic<>& Qc, const double c, const double c_vel) override {
        if (!IsActive())
            return;
        (void)c_vel;
        Qc(off_L) += c * (-m_offset->GetDer(GetChTime()));
    }

    virtual void IntToDescriptor(const unsigned int off_v,
                                 const ChStateDelta& v,
                                 const ChVectorDynamic<>& R,
                                 const unsigned int off_L,
                                 const ChVectorDynamic<>& L,
                                 const ChVectorDynamic<>& Qc) override {
        (void)off_v;
        (void)v;
        (void)R;
        if (!IsActive())
            return;
        m_constraint.SetLagrangeMultiplier(L(off_L));
        m_constraint.SetRightHandSide(Qc(off_L));
    }

    virtual void IntFromDescriptor(const unsigned int off_v, ChStateDelta& v, const unsigned int off_L, ChVectorDynamic<>& L) override {
        (void)off_v;
        (void)v;
        if (!IsActive())
            return;
        L(off_L) = m_constraint.GetLagrangeMultiplier();
    }

    virtual void InjectConstraints(ChSystemDescriptor& descriptor) override {
        if (IsActive())
            descriptor.InsertConstraint(&m_constraint);
    }

    virtual void ConstraintsBiReset() override { m_constraint.SetRightHandSide(0.0); }

    virtual void ConstraintsBiLoad_C(double factor, double recovery_clamp, bool do_clamp) override {
        (void)recovery_clamp;
        (void)do_clamp;
        if (IsActive())
            m_constraint.SetRightHandSide(m_constraint.GetRightHandSide() + factor * GetConstraintViolation()(0));
    }

    virtual void ConstraintsBiLoad_Ct(double factor) override {
        if (IsActive())
            m_constraint.SetRightHandSide(m_constraint.GetRightHandSide() + factor * (-m_offset->GetDer(GetChTime())));
    }

    virtual void LoadConstraintJacobians() override {
        m_constraint.Get_Cq_N(0).setZero();
        m_constraint.Get_Cq_N(0)(m_axis) = 1.0;
    }

    virtual void ConstraintsFetch_react(double factor) override { m_react = m_constraint.GetLagrangeMultiplier() * factor; }

  private:
    virtual ChFramed GetFrame1Abs() const override { return ChFramed(); }
    virtual ChFramed GetFrame2Abs() const override { return ChFramed(); }
    virtual ChWrenchd GetReaction1() const override { return {VNULL, VNULL}; }
    virtual ChWrenchd GetReaction2() const override { return {VNULL, VNULL}; }

    std::shared_ptr<ChNodeFEAbase> m_node;
    std::shared_ptr<ChFieldDisplacement3D> m_field;
    int m_axis;
    double m_react;
    std::shared_ptr<ChFunction> m_offset;
    ChConstraintNgeneric m_constraint;
};

// Unit cube of one Hex8 in ChFEModelThermoDeformation with symmetry supports and prescribed x-stretch
class ThermoPlasticUniaxialHex {
  public:
    ThermoPlasticUniaxialHex(std::shared_ptr<ChMaterial3DStressPlasticJ2> j2_mat, double alpha_cte, double T_ref) : material(j2_mat) {
        temperature = chrono_types::make_shared<ChFieldTemperature>();
        displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
        model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
        model->material_thermalstress->material_stress = material;
        model->material_thermalstress->SetThermalExpansionCoefficient(alpha_cte);
        model->material_thermalstress->SetRestTemperature(T_ref);
        model->SetAutomaticGravity(false);

        const double X[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        for (int i = 0; i < 8; i++) {
            auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
            node->Set(ChVector3d(X[i][0], X[i][1], X[i][2]));
            nodes.push_back(node);
            x.push_back(ChVector3d(X[i][0], X[i][1], X[i][2]));
            Tn.push_back(T_ref);
        }
        element = chrono_types::make_shared<ChFieldElementHexahedron8>();
        element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
        model->AddElement(element);
        for (auto& node : nodes) {
            temperature->AddNode(node);
            displacement->AddNode(node);
            temperature->NodeData(node).T() = T_ref;
        }
        model->InitialDataSetup();

        for (int i : {2, 3, 6, 7})
            free_dofs.push_back(8 + 3 * i + 1);
        for (int i : {4, 5, 6, 7})
            free_dofs.push_back(8 + 3 * i + 2);
    }

    void SetUniformTemperature(double T) {
        for (size_t i = 0; i < nodes.size(); i++)
            Tn[i] = T;
    }

    void ApplyState() {
        for (size_t i = 0; i < nodes.size(); i++) {
            displacement->NodeData(nodes[i]).SetPos(x[i]);
            temperature->NodeData(nodes[i]).T() = Tn[i];
        }
    }

    int SolveStretch(double stretch_x, ChVectorDynamic<>* out_Fi = nullptr) {
        for (int i : {1, 2, 5, 6})
            x[i].x() = stretch_x;
        const int nf = static_cast<int>(free_dofs.size());
        const double sy_scale = std::max(1.0, material->GetYieldStress(Tn[0]));
        for (int iter = 0; iter < 25; iter++) {
            ApplyState();
            ChVectorDynamic<> Fi(32);
            model->ElementComputeInternalLoads(element, model->ElementData(element), Fi);
            if (out_Fi)
                *out_Fi = Fi;
            ChVectorDynamic<> R(nf);
            for (int a = 0; a < nf; a++)
                R(a) = Fi(free_dofs[a]);
            if (R.lpNorm<Eigen::Infinity>() < 1e-9 * sy_scale)
                return iter;
            ChMatrixDynamic<> K(32, 32);
            model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1, 0, 0);
            ChMatrixDynamic<> Kff(nf, nf);
            for (int a = 0; a < nf; a++)
                for (int b = 0; b < nf; b++)
                    Kff(a, b) = K(free_dofs[a], free_dofs[b]);
            ChVectorDynamic<> dx = Kff.lu().solve(R);
            for (int a = 0; a < nf; a++) {
                int dof = free_dofs[a] - 8;
                x[dof / 3][dof % 3] += dx(a);
            }
        }
        return 1000;
    }

    int StepTotalStrain(double E11, ChVectorDynamic<>* out_Fi = nullptr) {
        int iters = SolveStretch(std::sqrt(1.0 + 2.0 * E11), out_Fi);
        model->IntStateOnEndStep(0.0);
        return iters;
    }

    int StepStretch(double stretch_x, ChVectorDynamic<>* out_Fi = nullptr) {
        int iters = SolveStretch(stretch_x, out_Fi);
        model->IntStateOnEndStep(0.0);
        return iters;
    }

    ChStressTensor<> TotalPK2Stress() { return model->ElementData(element).matpoints_data_aux[0].S_pk2; }

    double AlphaT() const { return model->material_thermalstress->GetThermalStretch(Tn[0]); }

    ChFieldDataPlasticJ2* PointData(int i) { return dynamic_cast<ChFieldDataPlasticJ2*>(model->ElementData(element).matpoints_data[i].get()); }

    double E22() const { return 0.5 * (x[3].y() * x[3].y() - 1.0); }

    std::shared_ptr<ChMaterial3DStressPlasticJ2> material;
    std::shared_ptr<ChFieldTemperature> temperature;
    std::shared_ptr<ChFieldDisplacement3D> displacement;
    std::shared_ptr<ChFEModelThermoDeformation> model;
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    std::vector<ChVector3d> x;
    std::vector<double> Tn;
    std::shared_ptr<ChFieldElementHexahedron8> element;
    std::vector<int> free_dofs;
};

static ChMatrix33d StretchFromStrain(const ChMatrix33d& E) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(ChMatrix33d::Identity() + 2.0 * E);
    return eig.eigenvectors() * eig.eigenvalues().cwiseSqrt().asDiagonal() * eig.eigenvectors().transpose();
}

static void DistortedBox(ChVector3d X[8]) {
    X[0] = ChVector3d(0.0, 0.0, 0.0);
    X[1] = ChVector3d(0.3, 0.0, 0.0);
    X[2] = ChVector3d(0.35, 0.23, 0.01);
    X[3] = ChVector3d(0.0, 0.2, 0.0);
    X[4] = ChVector3d(0.0, 0.0, 0.1);
    X[5] = ChVector3d(0.28, 0.01, 0.14);
    X[6] = ChVector3d(0.3, 0.2, 0.1);
    X[7] = ChVector3d(0.0, 0.2, 0.1);
}

}  // namespace

TEST(FEA_thermo_plastic_j2, isothermal_regression) {
    const double E_young = 200e9;
    const double nu = 0.3;
    const double sigma_y = 250e6;
    const double H = 2e9;
    const double eps_y = sigma_y / E_young;
    const double alpha_cte = 1.2e-5;
    const double T_ref = 300.0;

    // 1. Free thermal expansion with J2 material produces zero stress and zero plastic strain
    {
        auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
        mat->SetIsotropicHardeningModulus(H);
        ThermoPlasticUniaxialHex hex(mat, alpha_cte, T_ref);
        EXPECT_DOUBLE_EQ(hex.model->GetTaylorQuinneyFraction(), 0.0);

        const double T_hot = 500.0;
        const double alpha_t = 1.0 + alpha_cte * (T_hot - T_ref);
        hex.SetUniformTemperature(T_hot);
        for (size_t i = 0; i < hex.nodes.size(); i++)
            hex.x[i] = alpha_t * hex.nodes[i]->GetReferencePos();
        hex.ApplyState();

        ChVectorDynamic<> Fi(32);
        hex.model->ElementComputeInternalLoads(hex.element, hex.model->ElementData(hex.element), Fi);
        EXPECT_LT(Fi.cwiseAbs().maxCoeff(), 1e-12 * sigma_y);
        for (int q = 0; q < 8; q++) {
            EXPECT_DOUBLE_EQ(hex.PointData(q)->alpha_trial, 0.0);
            EXPECT_DOUBLE_EQ(hex.PointData(q)->GetIncrementalPlasticWork(), 0.0);
        }
    }

    // 2. Isothermal uniaxial tension and unloading match analytic J2 linear hardening identically
    auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y);
    mat->SetIsotropicHardeningModulus(H);
    ThermoPlasticUniaxialHex hex(mat, alpha_cte, T_ref);

    double S_max = 0.0;
    double E11_max = 0.0;
    for (int k = 1; k <= 12; k++) {
        double E11 = 0.25 * k * eps_y;
        ChVectorDynamic<> Fi(32);
        int iters = hex.StepTotalStrain(E11, &Fi);
        EXPECT_LE(iters, 4);
        EXPECT_LT(Fi.head(8).cwiseAbs().maxCoeff(), 1e-14);

        double S_expected = (E11 <= eps_y) ? E_young * E11 : sigma_y + E_young * H / (E_young + H) * (E11 - eps_y);
        ChStressTensor<> S = hex.TotalPK2Stress();
        EXPECT_NEAR(S.XX(), S_expected, 1e-8 * sigma_y);
        EXPECT_NEAR(S.YY(), 0.0, 1e-8 * sigma_y);
        EXPECT_NEAR(S.ZZ(), 0.0, 1e-8 * sigma_y);

        double Ep11 = E11 - S_expected / E_young;
        EXPECT_NEAR(hex.E22(), -nu * S_expected / E_young - 0.5 * Ep11, 1e-10);
        for (int q = 0; q < 8; q++) {
            EXPECT_NEAR(hex.PointData(q)->GetPlasticStrain()(0, 0), Ep11, 1e-11);
            EXPECT_NEAR(hex.PointData(q)->GetAccumulatedPlasticStrain(), Ep11, 1e-11);
        }
        S_max = S_expected;
        E11_max = E11;
    }

    double Ep11_max = E11_max - S_max / E_young;
    double Wp_expected = sigma_y * Ep11_max + 0.5 * H * Ep11_max * Ep11_max;
    EXPECT_NEAR(hex.PointData(0)->GetPlasticWork(), Wp_expected, 1e-9 * Wp_expected);

    EXPECT_LE(hex.StepTotalStrain(Ep11_max), 4);
    EXPECT_NEAR(hex.TotalPK2Stress().XX(), 0.0, 1e-8 * sigma_y);
    EXPECT_NEAR(hex.PointData(0)->GetPlasticStrain()(0, 0), Ep11_max, 1e-11);
}

TEST(FEA_thermo_plastic_j2, temperature_dependent_softening) {
    // Piecewise-linear softening tables:
    //   T = 300 K: sigma_y = 250 MPa, H_iso = 2.0 GPa, E = 200 GPa
    //   T = 600 K: sigma_y = 150 MPa, H_iso = 1.0 GPa, E = 160 GPa
    //   T = 900 K: sigma_y =  80 MPa, H_iso = 0.5 GPa, E = 120 GPa
    auto sy_func = chrono_types::make_shared<ChFunctionInterp>();
    sy_func->AddPoint(300.0, 250e6);
    sy_func->AddPoint(600.0, 150e6);
    sy_func->AddPoint(900.0, 80e6);

    auto H_func = chrono_types::make_shared<ChFunctionInterp>();
    H_func->AddPoint(300.0, 2.0e9);
    H_func->AddPoint(600.0, 1.0e9);
    H_func->AddPoint(900.0, 0.5e9);

    auto E_func = chrono_types::make_shared<ChFunctionInterp>();
    E_func->AddPoint(300.0, 200e9);
    E_func->AddPoint(600.0, 160e9);
    E_func->AddPoint(900.0, 120e9);

    const double nu = 0.3;
    const double alpha_cte = 1.2e-5;
    const double T_ref = 300.0;

    // 1. Elevated temperature T = 600 K combined with thermal expansion
    {
        auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(200e9, nu, 250e6);
        mat->SetYieldStressFunction(sy_func);
        mat->SetIsotropicHardeningFunction(H_func);
        mat->SetYoungModulusFunction(E_func);
        mat->SetReferenceTemperature(T_ref);
        EXPECT_TRUE(mat->HasTemperatureDependence());

        const double T_hot = 600.0;
        const double E_hot = 160e9;
        const double sy_hot = 150e6;
        const double H_hot = 1.0e9;
        const double eps_y_hot = sy_hot / E_hot;

        ThermoPlasticUniaxialHex hex(mat, alpha_cte, T_ref);
        hex.SetUniformTemperature(T_hot);
        const double alpha_t = hex.AlphaT();
        EXPECT_NEAR(alpha_t, 1.0 + alpha_cte * (T_hot - T_ref), 1e-14);

        // Start from stress-free thermally expanded configuration
        for (size_t i = 0; i < hex.nodes.size(); i++)
            hex.x[i] = alpha_t * hex.nodes[i]->GetReferencePos();

        for (int k = 1; k <= 10; k++) {
            double Em11 = 0.25 * k * eps_y_hot;  // up to 2.5 * eps_y_hot
            double stretch_x = alpha_t * std::sqrt(1.0 + 2.0 * Em11);
            int iters = hex.StepStretch(stretch_x);
            EXPECT_LE(iters, 4);

            double Sm_expected = (Em11 <= eps_y_hot) ? E_hot * Em11 : sy_hot + E_hot * H_hot / (E_hot + H_hot) * (Em11 - eps_y_hot);
            double S_tot_expected = alpha_t * Sm_expected;
            ChStressTensor<> S = hex.TotalPK2Stress();
            EXPECT_NEAR(S.XX(), S_tot_expected, 1e-8 * sy_hot);
            EXPECT_NEAR(S.YY(), 0.0, 1e-8 * sy_hot);
            EXPECT_NEAR(S.ZZ(), 0.0, 1e-8 * sy_hot);

            double Ep_expected = (Em11 <= eps_y_hot) ? 0.0 : (Em11 - Sm_expected / E_hot);
            EXPECT_NEAR(hex.PointData(0)->GetAccumulatedPlasticStrain(), Ep_expected, 1e-11);
        }
    }

    // 2. Thermal-induced yielding at fixed strain: elastic at 300 K, yields when heated to 600 K
    {
        auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(200e9, nu, 250e6);
        mat->SetYieldStressFunction(sy_func);
        mat->SetIsotropicHardeningFunction(H_func);
        mat->SetYoungModulusFunction(E_func);

        ThermoPlasticUniaxialHex hex(mat, 0.0, T_ref);
        const double E11_hold = 0.85 * (250e6 / 200e9);
        EXPECT_LE(hex.StepTotalStrain(E11_hold), 4);
        EXPECT_NEAR(hex.TotalPK2Stress().XX(), 212.5e6, 1e-8 * 250e6);
        EXPECT_DOUBLE_EQ(hex.PointData(0)->GetAccumulatedPlasticStrain(), 0.0);

        hex.SetUniformTemperature(600.0);
        EXPECT_LE(hex.StepTotalStrain(E11_hold), 4);
        const double E_hot = 160e9;
        const double sy_hot = 150e6;
        const double H_hot = 1.0e9;
        const double alpha_expected = (E_hot * E11_hold - sy_hot) / (E_hot + H_hot);
        const double S_expected = sy_hot + H_hot * alpha_expected;
        EXPECT_NEAR(hex.PointData(0)->GetAccumulatedPlasticStrain(), alpha_expected, 1e-11);
        EXPECT_NEAR(hex.TotalPK2Stress().XX(), S_expected, 1e-8 * sy_hot);
    }

    // 3. Invalid Taylor-Quinney fraction throws
    {
        auto temp = chrono_types::make_shared<ChFieldTemperature>();
        auto disp = chrono_types::make_shared<ChFieldDisplacement3D>();
        ChFEModelThermoDeformation model(temp, disp);
        EXPECT_THROW(model.SetTaylorQuinneyFraction(-0.1), std::invalid_argument);
        EXPECT_THROW(model.SetTaylorQuinneyFraction(1.1), std::invalid_argument);
    }
}

TEST(FEA_thermo_plastic_j2, material_sensitivities_finite_differences) {
    // Temperature-dependent linear functions for all parameters + Voce + kinematic hardening
    auto E_func = chrono_types::make_shared<ChFunctionRamp>(200e9 + 300.0 * 1e8, -1e8);
    auto sy_func = chrono_types::make_shared<ChFunctionRamp>(250e6 + 300.0 * 2e5, -2e5);
    auto Hiso_func = chrono_types::make_shared<ChFunctionRamp>(2e9 + 300.0 * 2e6, -2e6);
    auto sinf_func = chrono_types::make_shared<ChFunctionRamp>(400e6 + 300.0 * 3e5, -3e5);
    auto Hkin_func = chrono_types::make_shared<ChFunctionRamp>(3e9 + 300.0 * 2.5e6, -2.5e6);

    auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(200e9, 0.3, 250e6);
    mat->SetSaturationHardening(400e6, 80.0);
    mat->SetYoungModulusFunction(E_func);
    mat->SetYieldStressFunction(sy_func);
    mat->SetIsotropicHardeningFunction(Hiso_func);
    mat->SetSaturationStressFunction(sinf_func);
    mat->SetKinematicHardeningFunction(Hkin_func);

    auto mp_base = mat->CreateMaterialPointData();
    auto mp = dynamic_cast<ChFieldDataPlasticJ2*>(mp_base.get());
    ASSERT_TRUE(mp != nullptr);

    // Step 1 at T = 350 K to establish nonzero committed E_p, alpha, beta
    ChMatrix33d E1;
    E1 << 3.0e-3, 1.0e-3, 0.0, 1.0e-3, -1.0e-3, 5.0e-4, 0.0, 5.0e-4, -1.0e-3;
    ChStressTensor<> S1;
    mat->ComputeStress(S1, StretchFromStrain(E1), 350.0, mp, nullptr);
    mat->ComputeUpdateEndStep(mp, nullptr, 1.0);
    EXPECT_GT(mp->GetAccumulatedPlasticStrain(), 0.0);
    EXPECT_GT(mp->GetPlasticWork(), 0.0);

    // Step 2 multiaxial plastic state at T2 = 480 K
    const double T2 = 480.0;
    ChMatrix33d E2;
    E2 << 5.0e-3, 2.0e-3, -1.0e-3, 2.0e-3, -2.0e-3, 1.0e-3, -1.0e-3, 1.0e-3, -1.5e-3;
    const ChMatrix33d F2 = StretchFromStrain(E2);

    ChStressTensor<> S2;
    ChMatrixNM<double, 6, 6> C;
    ChStressTensor<> dS_dT;
    ChStressTensor<> ddw_p_dE;
    double ddw_p_dT = 0.0;
    mat->ComputeThermoMechanicalResponse(F2, T2, mp, S2, &C, &dS_dT, &ddw_p_dE, &ddw_p_dT);

    // Central finite differences with respect to E2 in Voigt engineering notation
    const int vi[6] = {0, 1, 2, 1, 0, 0};
    const int vj[6] = {0, 1, 2, 2, 2, 1};
    const double hE = 1e-8;
    ChMatrixNM<double, 6, 6> C_fd;
    ChStressTensor<> ddw_p_dE_fd;
    for (int j = 0; j < 6; j++) {
        double dE = (j < 3) ? hE : 0.5 * hE;
        ChMatrix33d Ep = E2;
        ChMatrix33d Em = E2;
        Ep(vi[j], vj[j]) += dE;
        Em(vi[j], vj[j]) -= dE;
        if (j >= 3) {
            Ep(vj[j], vi[j]) += dE;
            Em(vj[j], vi[j]) -= dE;
        }
        ChStressTensor<> Sp, Sm;
        mat->ComputeStress(Sp, StretchFromStrain(Ep), T2, mp, nullptr);
        double wp_p = mp->GetIncrementalPlasticWork();
        mat->ComputeStress(Sm, StretchFromStrain(Em), T2, mp, nullptr);
        double wp_m = mp->GetIncrementalPlasticWork();

        C_fd.col(j) = (Sp - Sm) / (2.0 * hE);
        ddw_p_dE_fd(j) = (wp_p - wp_m) / (2.0 * hE);
    }

    EXPECT_LT((C - C_fd).cwiseAbs().maxCoeff() / C.cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_LT((ddw_p_dE - ddw_p_dE_fd).cwiseAbs().maxCoeff() / ddw_p_dE.cwiseAbs().maxCoeff(), 1e-6);

    // Central finite differences with respect to T2
    const double hT = 1e-4;
    ChStressTensor<> STp, STm;
    mat->ComputeStress(STp, F2, T2 + hT, mp, nullptr);
    double wp_Tp = mp->GetIncrementalPlasticWork();
    mat->ComputeStress(STm, F2, T2 - hT, mp, nullptr);
    double wp_Tm = mp->GetIncrementalPlasticWork();
    ChStressTensor<> dS_dT_fd = (STp - STm) / (2.0 * hT);
    double ddw_p_dT_fd = (wp_Tp - wp_Tm) / (2.0 * hT);

    EXPECT_LT((dS_dT - dS_dT_fd).cwiseAbs().maxCoeff() / dS_dT.cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_NEAR(ddw_p_dT, ddw_p_dT_fd, 1e-6 * std::abs(ddw_p_dT_fd));
}

TEST(FEA_thermo_plastic_j2, coupled_element_tangent_finite_differences) {
    ChVector3d X[8];
    DistortedBox(X);

    auto temperature = chrono_types::make_shared<ChFieldTemperature>();
    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);

    auto mat = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(1e7, 0.3, 4e5);
    mat->SetYoungModulusFunction(chrono_types::make_shared<ChFunctionRamp>(1e7 + 20.0 * 1e4, -1e4));
    mat->SetYieldStressFunction(chrono_types::make_shared<ChFunctionRamp>(4e5 + 20.0 * 1e3, -1e3));
    mat->SetIsotropicHardeningFunction(chrono_types::make_shared<ChFunctionRamp>(5e5 + 20.0 * 1e3, -1e3));
    mat->SetKinematicHardeningFunction(chrono_types::make_shared<ChFunctionRamp>(3e5 + 20.0 * 500.0, -500.0));
    model->material_thermalstress->material_stress = mat;
    model->material_thermalstress->SetThermalExpansionCoefficient(2e-3);
    model->material_thermalstress->SetRestTemperature(20.0);
    model->SetTaylorQuinneyFraction(0.9);
    model->SetAutomaticGravity(false);

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    for (int i = 0; i < 8; i++) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(X[i]);
        nodes.push_back(node);
    }
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    model->AddElement(element);
    for (auto& node : nodes) {
        temperature->AddNode(node);
        displacement->AddNode(node);
    }
    model->InitialDataSetup();

    // Advance model time so dt = 0.1 s > 0 for Taylor-Quinney heating rate
    model->SetChTime(0.1);

    const ChVector3d dx[8] = {ChVector3d(0.002, -0.003, 0.001), ChVector3d(0.004, 0.001, -0.002), ChVector3d(-0.001, 0.003, 0.002),  ChVector3d(0.003, -0.002, -0.001),
                              ChVector3d(-0.002, 0.001, 0.003), ChVector3d(0.001, 0.004, -0.003), ChVector3d(-0.003, -0.001, 0.002), ChVector3d(0.002, 0.002, -0.002)};
    double T[8] = {80.0, 100.0, 120.0, 90.0, 110.0, 70.0, 130.0, 95.0};
    ChVector3d x[8];
    for (int i = 0; i < 8; i++)
        x[i] = ChVector3d(1.18 * X[i].x(), 1.05 * X[i].y(), 1.05 * X[i].z()) + dx[i];

    auto set_state = [&](const ChVector3d x_in[8], const double T_in[8]) {
        for (int i = 0; i < 8; i++) {
            displacement->NodeData(nodes[i]).SetPos(x_in[i]);
            temperature->NodeData(nodes[i]).T() = T_in[i];
        }
    };

    set_state(x, T);
    ChMatrixDynamic<> K(32, 32);
    ChMatrixDynamic<> R(32, 32);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), K, 1.0, 0.0, 0.0);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), R, 0.0, 1.0, 0.0);
    ChMatrixDynamic<> H = K + R;

    ChMatrixDynamic<> H_fd(32, 32);
    const double hT = 1e-5;
    const double hx = 1e-7;
    ChVectorDynamic<> Fp(32), Fm(32);
    for (int j = 0; j < 8; j++) {
        double Tp[8], Tm[8];
        for (int i = 0; i < 8; i++)
            Tp[i] = Tm[i] = T[i];
        Tp[j] += hT;
        Tm[j] -= hT;
        set_state(x, Tp);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fp);
        set_state(x, Tm);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fm);
        H_fd.col(j) = -(Fp - Fm) / (2.0 * hT);
    }
    for (int j = 0; j < 24; j++) {
        ChVector3d xp[8], xm[8];
        for (int i = 0; i < 8; i++)
            xp[i] = xm[i] = x[i];
        xp[j / 3][j % 3] += hx;
        xm[j / 3][j % 3] -= hx;
        set_state(xp, T);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fp);
        set_state(xm, T);
        model->ElementComputeInternalLoads(element, model->ElementData(element), Fm);
        H_fd.col(8 + j) = -(Fp - Fm) / (2.0 * hx);
    }

    // Compare each block normalized by its own magnitude so thermal/mechanical scaling differences don't mask errors
    double err_dd = (H.block(8, 8, 24, 24) - H_fd.block(8, 8, 24, 24)).cwiseAbs().maxCoeff() / H.block(8, 8, 24, 24).cwiseAbs().maxCoeff();
    double err_dt = (H.block(8, 0, 24, 8) - H_fd.block(8, 0, 24, 8)).cwiseAbs().maxCoeff() / H.block(8, 0, 24, 8).cwiseAbs().maxCoeff();
    double err_td = (H.block(0, 8, 8, 24) - H_fd.block(0, 8, 8, 24)).cwiseAbs().maxCoeff() / H.block(0, 8, 8, 24).cwiseAbs().maxCoeff();
    double err_tt = (H.block(0, 0, 8, 8) - H_fd.block(0, 0, 8, 8)).cwiseAbs().maxCoeff() / H.block(0, 0, 8, 8).cwiseAbs().maxCoeff();

    EXPECT_LT(err_dd, 1e-6);
    EXPECT_LT(err_dt, 1e-6);
    EXPECT_LT(err_td, 1e-6);
    EXPECT_LT(err_tt, 1e-6);
    EXPECT_GT(K.block(0, 8, 8, 24).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_GT(R.block(8, 0, 24, 8).cwiseAbs().maxCoeff(), 1e-6);
}

struct AdiabaticRunResult {
    double dT_avg;
    double dT_spread;
    double Wp_total;
    double S_xx_final;
    double alpha_final;
    unsigned int num_terminated;
};

static AdiabaticRunResult RunAdiabaticUniaxialTension(ChTimestepper::Type stepper_type, double beta_tq, double alpha_cte, bool with_thermal_softening) {
    const double E_young = 200e9;
    const double nu = 0.3;
    const double sigma_y0 = 250e6;
    const double H_iso = 2.0e9;
    const double rho = 7800.0;
    const double c_p = 500.0;
    const double k_cond = 45.0;
    const double T0 = 300.0;
    const double E11_max = 0.05;
    const double t_ramp = 20.0;
    const int n_ramp_steps = 20;
    const int n_hold_steps = (stepper_type == ChTimestepper::Type::HHT) ? 6 : 0;
    const int n_steps = n_ramp_steps + n_hold_steps;
    const double dt = t_ramp / n_ramp_steps;
    const double stretch_max = std::sqrt(1.0 + 2.0 * E11_max);
    const double stretch_rate = (stretch_max - 1.0) / t_ramp;

    ChSystemSMC sys;
    sys.SetGravitationalAcceleration(VNULL);
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());

    sys.SetTimestepperType(stepper_type);
    if (auto integrator = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
        integrator->SetMaxIters(20);
        // Velocity/temperature tolerance 1e-8; constraint force multiplier tolerance 1e-2 N
        // (1e-10 of axial load, safely above the K * eps_mach ~ 4e-5 N floor on zero-reaction symmetry constraints).
        integrator->SetAbsTolerances(1e-8, 1e-2);
        integrator->SetStepControl(false);
    }
    if (auto hht = std::dynamic_pointer_cast<ChTimestepperHHT>(sys.GetTimestepper()))
        hht->SetAlpha(-0.2);

    auto temperature = chrono_types::make_shared<ChFieldTemperature>();
    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(temperature);
    sys.Add(displacement);

    auto model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
    auto mat_j2 = chrono_types::make_shared<ChMaterial3DStressPlasticJ2>(E_young, nu, sigma_y0);
    mat_j2->SetIsotropicHardeningModulus(H_iso);
    if (with_thermal_softening) {
        // Linear softening: -0.5 MPa/K above 300 K
        mat_j2->SetYieldStressFunction(chrono_types::make_shared<ChFunctionRamp>(sigma_y0 + T0 * 5e5, -5e5));
    }

    auto mat_th = chrono_types::make_shared<ChMaterial3DThermalLinear>();
    mat_th->SetThermalConductivity(k_cond);
    mat_th->SetSpecificHeatCapacity(c_p);

    model->material_thermalstress->material_stress = mat_j2;
    model->material_thermalstress->material_thermal = mat_th;
    model->material_thermalstress->SetDensity(rho);
    model->material_thermalstress->SetThermalExpansionCoefficient(alpha_cte);
    model->material_thermalstress->SetRestTemperature(T0);
    model->SetTaylorQuinneyFraction(beta_tq);
    model->SetAutomaticGravity(false);
    sys.Add(model);

    const double X[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    for (int i = 0; i < 8; i++) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(ChVector3d(X[i][0], X[i][1], X[i][2]));
        nodes.push_back(node);
    }
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    model->AddElement(element);
    for (auto& node : nodes) {
        temperature->AddNode(node);
        displacement->AddNode(node);
        temperature->NodeData(node).T() = T0;
        displacement->NodeData(node).SetPosDt(ChVector3d(stretch_rate * node->GetReferencePos().x(), 0.0, 0.0));
    }

    auto zero_fn = chrono_types::make_shared<ChFunctionConst>(0.0);
    auto stretch_fn = chrono_types::make_shared<ChFunctionInterp>();
    stretch_fn->AddPoint(0.0, 1.0);
    stretch_fn->AddPoint(t_ramp, stretch_max);

    auto add_constraint = [&](std::shared_ptr<ChNodeFEAfieldXYZ> node, int axis, std::shared_ptr<ChFunction> fn) {
        auto link = chrono_types::make_shared<CoordConstraint>();
        link->Initialize(node, displacement, axis, fn);
        sys.Add(link);
    };

    for (int i : {0, 3, 4, 7})
        add_constraint(nodes[i], 0, zero_fn);
    for (int i : {0, 1, 4, 5})
        add_constraint(nodes[i], 1, zero_fn);
    for (int i : {0, 1, 2, 3})
        add_constraint(nodes[i], 2, zero_fn);
    for (int i : {1, 2, 5, 6})
        add_constraint(nodes[i], 0, stretch_fn);

    double Wp_ref_accum = 0.0;
    double w_p_prev = 0.0;
    for (int step = 0; step < n_steps; step++) {
        sys.DoStepDynamics(dt);
        auto* pd = dynamic_cast<ChFieldDataPlasticJ2*>(model->ElementData(element).matpoints_data[0].get());
        const double w_p_cur = pd->GetPlasticWork();
        const double T_cur = model->ElementData(element).matpoints_data_aux[0].T;
        const double alpha_t_cur = model->material_thermalstress->GetThermalStretch(T_cur);
        Wp_ref_accum += (alpha_t_cur * alpha_t_cur * alpha_t_cur) * (w_p_cur - w_p_prev);
        w_p_prev = w_p_cur;
    }

    double T_min = temperature->NodeData(nodes[0]).T();
    double T_max = T_min;
    double T_sum = 0.0;
    for (auto& node : nodes) {
        double Ti = temperature->NodeData(node).T();
        T_min = std::min(T_min, Ti);
        T_max = std::max(T_max, Ti);
        T_sum += Ti;
    }
    const double T_avg = T_sum / 8.0;

    auto& aux0 = model->ElementData(element).matpoints_data_aux[0];
    auto* pd0 = dynamic_cast<ChFieldDataPlasticJ2*>(model->ElementData(element).matpoints_data[0].get());

    AdiabaticRunResult res;
    res.dT_avg = T_avg - T0;
    res.dT_spread = T_max - T_min;
    res.Wp_total = Wp_ref_accum;
    res.S_xx_final = aux0.S_pk2.XX();
    res.alpha_final = pd0->GetAccumulatedPlasticStrain();
    if (auto integrator = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper()))
        res.num_terminated = integrator->GetNumTerminated();
    else
        res.num_terminated = 0;
    return res;
}

TEST(FEA_thermo_plastic_j2, coupled_adiabatic_taylor_quinney) {
    const double E_young = 200e9;
    const double sigma_y0 = 250e6;
    const double H_iso = 2.0e9;
    const double rho = 7800.0;
    const double c_p = 500.0;
    const double E11_max = 0.05;
    const double eps_y = sigma_y0 / E_young;
    const double beta_tq = 0.9;

    // Closed-form uniaxial plastic strain and plastic work for unit cube (V = 1 m^3, alpha_cte = 0)
    const double alpha_analytic = (E_young / (E_young + H_iso)) * (E11_max - eps_y);
    const double Wp_analytic = sigma_y0 * alpha_analytic + 0.5 * H_iso * alpha_analytic * alpha_analytic;
    const double dT_analytic = (beta_tq * Wp_analytic) / (rho * c_p);

    // 1. Euler implicit with beta = 0.9 matches analytic dT = beta * W_p / (rho * c_p * V)
    {
        auto res = RunAdiabaticUniaxialTension(ChTimestepper::Type::EULER_IMPLICIT, beta_tq, 0.0, false);
        EXPECT_EQ(res.num_terminated, 0u);
        EXPECT_LT(res.dT_spread, 1e-10);
        EXPECT_NEAR(res.alpha_final, alpha_analytic, 1e-8 * alpha_analytic);
        EXPECT_NEAR(res.Wp_total, Wp_analytic, 1e-8 * Wp_analytic);
        EXPECT_NEAR(res.dT_avg, dT_analytic, 1e-6 * dT_analytic);
    }

    // 2. HHT (alpha = -0.2) with beta = 0.9 matches analytic dT
    {
        auto res = RunAdiabaticUniaxialTension(ChTimestepper::Type::HHT, beta_tq, 0.0, false);
        EXPECT_EQ(res.num_terminated, 0u);
        EXPECT_LT(res.dT_spread, 1e-10);
        EXPECT_NEAR(res.alpha_final, alpha_analytic, 1e-8 * alpha_analytic);
        EXPECT_NEAR(res.dT_avg, dT_analytic, 1e-4 * dT_analytic);
    }

    // 3. Disabled Taylor-Quinney (beta = 0.0) leaves temperature strictly unchanged
    {
        auto res = RunAdiabaticUniaxialTension(ChTimestepper::Type::EULER_IMPLICIT, 0.0, 0.0, false);
        EXPECT_EQ(res.num_terminated, 0u);
        EXPECT_NEAR(res.dT_avg, 0.0, 1e-12);
    }

    // 4. Fully coupled thermo-elasto-plastic tension: thermal expansion + yield softening + beta = 0.9
    {
        auto res_iso = RunAdiabaticUniaxialTension(ChTimestepper::Type::EULER_IMPLICIT, 0.0, 1.2e-5, true);
        auto res_tq = RunAdiabaticUniaxialTension(ChTimestepper::Type::EULER_IMPLICIT, beta_tq, 1.2e-5, true);
        EXPECT_EQ(res_tq.num_terminated, 0u);
        EXPECT_GT(res_tq.dT_avg, 1.0);
        EXPECT_LT(res_tq.dT_spread, 1e-10);

        // Energy balance: rho * c_p * dT == beta * W_p_ref
        const double dT_from_wp = (beta_tq * res_tq.Wp_total) / (rho * c_p);
        EXPECT_NEAR(res_tq.dT_avg, dT_from_wp, 1e-7 * dT_from_wp);

        // Self-heating reduces flow stress relative to the isothermal (beta = 0) case
        EXPECT_LT(res_tq.S_xx_final, res_iso.S_xx_final);
    }
}
