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
// Unit tests for the hydraulic actuators (ChHydraulicActuator2, ChHydraulicActuator3).
//
// The oil volume i (hose plus cylinder chamber) has the volume V_i = Vh_i + A_i * L_i and the effective bulk modulus
//    1/Be_i = 1/Bo + (A_i * L_i / V_i) / Bc + (Vh_i / V_i) / Bh
// (a hose volume alone: 1/Be = 1/Bo + 1/Bh), and its pressure rate is dp_i/dt = (Be_i / V_i) * (net inflow).
// The cylinder force is F = p1 * A1 - p2 * A2 - c * sd, with the viscous friction c = 1e5 N*s/m of ChHydraulicCylinder
// (away from the end dampers), sd the actuator rate.
// The valves are orifices with the flow Q = Cv * sign(dp) * sqrt(|dp|) above the laminar limit, with Cv = Q_n/sqrt(dp_n)
// for the directional valve (nominal flow Q_n at dp_n, times the spool position U) and Cv = Cd * A * sqrt(2/rho) for the
// throttle valve (Merritt, Hydraulic Control Systems, 1967, ch. 3).
//
// 1. Initial actuator state: an actuator attached to two bodies reports, before the first update, the length of its
//    initial configuration (chamber lengths L1, L2 as set) and the rate of the body motion along its axis.
// 2. A ChHydraulicActuator2 with a closed directional valve acts on its oil volumes through the actuator rate only:
//       dp1/dt = -(Be1 / V1) * A1 * sd,   dp2/dt = (Be2 / V2) * A2 * sd
//    The pressure rates must be evaluated at the actuator rate of the current body states (as set before the
//    update), not at the one of the previous update.
// 3. ChHydraulicActuator3: the directional valve connects the pump to the hose volume 3 and the rod-side chamber 2 to
//    the tank, and the throttle valve connects volume 3 to the piston-side chamber 1:
//       dp1/dt = (Be1 / V1) * (Q31 - A1 * sd),  dp2/dt = (Be2 / V2) * (A2 * sd - Q2T),  dp3/dt = (Be3 / V3) * (QP3 - Q31)
//    with QP3 = Cv * U * sqrt(pP - p3), Q2T = Cv * U * sqrt(p2 - pT) and Q31 = Cv_t * sign(p3 - p1) * sqrt(|p3 - p1|).
//    The net volume flow of the circuit is QP3 - Q2T.
// 4. Over-travel chamber bounds: when piston displacement pushes either chamber length negative (Lc <= 0), its
//    chamber volume clamps to zero so V = Vh > 0 and Be = 1 / (1/Bo + 1/Bh) > 0, preventing zero-volume poles and
//    negative effective bulk modulus (anti-stiffness blow-up) in both ChHydraulicActuator2 and ChHydraulicActuator3,
//    while EvalForce retains signed penetration for the end-stop dampers.
// 5. Coupled over-travel dynamics: a body driven past L2 = 0 (across both raw V2 = 0 and 1/Be2 = 0) under implicit
//    Euler settles smoothly to the analytic end-stop equilibrium L2_eq = L_end - (pP * A1 - pT * A2 - m * g) / k_end.
// 6. Coupled KRM Jacobians: in a general 3D two-body pose with lever arms, nonzero angular velocities, and active
//    end-stop dampers, the stiffness K = -dQ/dq and damping R = -dQ/dv matrices loaded into the system descriptor
//    (for both ChHydraulicActuator2 and ChHydraulicActuator3) match central finite differences of IntLoadResidual_F,
//    and the mass matrix M carries body inertias plus unit ODE diagonal without double-counting.
// 7. Light-mass implicit stability: for a 50 kg mass with c = 1e5 N*s/m and dt = 1e-3 s (dt * c / m = 2.0 >= 1),
//    EULER_IMPLICIT, EULER_IMPLICIT_LINEARIZED, and HHT remain stable and accurate, and an end-stop impact settles
//    to the analytic end-stop equilibrium.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/physics/ChLinkLock.h"
#include "chrono/physics/ChHydraulicActuator.h"
#include "chrono/functions/ChFunctionConst.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/timestepper/ChTimestepperImplicit.h"
#include "chrono/timestepper/ChTimestepperHHT.h"

#include "gtest/gtest.h"

using namespace chrono;

// Effective bulk modulus of a hose and cylinder chamber volume
static double EffectiveBulkModulus(double Bo, double Bh, double Bc, double Vh, double Vc) {
    double V = Vh + Vc;
    return 1 / (1 / Bo + (Vc / V) / Bc + (Vh / V) / Bh);
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, initial_state) {
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double p1 = 4e6;
    const double p2 = 3e6;
    const double c = 1e5;  // viscous friction of the cylinder

    ChSystemNSC sys;

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    // Actuator from the body at (0.3, 0.4, 0) to the ground at the origin: length 0.5, axis (0.6, 0.8, 0).
    // The body moves at (0.3, 0.4, 0.2), with the component sd = 0.3 * 0.6 + 0.4 * 0.8 = 0.5 along the axis.
    auto body = chrono_types::make_shared<ChBody>();
    body->SetPos(ChVector3d(0.3, 0.4, 0));
    body->SetPosDt(ChVector3d(0.3, 0.4, 0.2));
    sys.AddBody(body);

    auto actuator = chrono_types::make_shared<ChHydraulicActuator2>();
    actuator->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(0.0));
    actuator->Cylinder().SetDimensions(pistonD, rodD);
    actuator->Cylinder().SetInitialChamberLengths(0.2, 0.25);
    actuator->Cylinder().SetInitialChamberPressures(p1, p2);
    actuator->Initialize(body, ground, false, body->GetPos(), ChVector3d(0, 0, 0));
    sys.Add(actuator);

    // Before any update: the actuator is at its initial length (chamber lengths as set) and extends at the rate sd
    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double sd = 0.5;
    const double force = p1 * A1 - p2 * A2 - c * sd;
    EXPECT_NEAR(actuator->GetActuatorForce(), force, 1e-9 * std::abs(force));

    // A stand-alone actuator without prescribed length is at its initial stroke, at rest
    auto standalone = chrono_types::make_shared<ChHydraulicActuator2>();
    standalone->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(0.0));
    standalone->Cylinder().SetDimensions(pistonD, rodD);
    standalone->Cylinder().SetInitialChamberLengths(0.2, 0.25);
    standalone->Cylinder().SetInitialChamberPressures(p1, p2);
    const double force0 = p1 * A1 - p2 * A2;
    EXPECT_NEAR(standalone->GetActuatorForce(), force0, 1e-9 * std::abs(force0));
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, pressure_rates_current_rate) {
    // Circuit and cylinder parameters
    const double Bo = 1500e6;
    const double Bh = 150e6;
    const double Bc = 31500e6;
    const double Vh1 = 3.14e-5;
    const double Vh2 = 7.85e-5;
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double L1 = 0.2;
    const double L2 = 0.25;
    const double p1 = 4e6;
    const double p2 = 3e6;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, 0));

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetPos(ChVector3d(0, 0, 0.5));
    sys.AddBody(body);

    auto actuator = chrono_types::make_shared<ChHydraulicActuator2>();
    actuator->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(0.0));  // closed valve
    actuator->SetBulkModuli(Bo, Bh, Bc);
    actuator->SetHoseVolumes(Vh1, Vh2);
    actuator->Cylinder().SetDimensions(pistonD, rodD);
    actuator->Cylinder().SetInitialChamberLengths(L1, L2);
    actuator->Cylinder().SetInitialChamberPressures(p1, p2);
    actuator->DirectionalValve().SetInitialSpoolPosition(0);
    actuator->Initialize(ground, body, false, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0.5));
    sys.Add(actuator);

    // Expected pressure rates per unit actuator rate (undeformed chamber lengths)
    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double Vc1 = A1 * L1;
    const double Vc2 = A2 * L2;
    const double V1 = Vh1 + Vc1;
    const double V2 = Vh2 + Vc2;
    const double Be1 = 1 / (1 / Bo + (Vc1 / V1) / Bc + (Vh1 / V1) / Bh);
    const double Be2 = 1 / (1 / Bo + (Vc2 / V2) / Bc + (Vh2 / V2) / Bh);

    // Body at rest, then extending the actuator at rate sd (the actuator points from the body to the ground)
    sys.Update();
    EXPECT_NEAR(actuator->GetRHS()(1), 0.0, 1e-6);
    EXPECT_NEAR(actuator->GetRHS()(2), 0.0, 1e-6);

    const double sd = 0.1;
    body->SetPosDt(ChVector3d(0, 0, sd));
    sys.Update();

    const double pd1 = -(Be1 / V1) * A1 * sd;
    const double pd2 = (Be2 / V2) * A2 * sd;
    EXPECT_NEAR(actuator->GetRHS()(0), 0.0, 1e-12);
    EXPECT_NEAR(actuator->GetRHS()(1), pd1, 1e-9 * std::abs(pd1));
    EXPECT_NEAR(actuator->GetRHS()(2), pd2, 1e-9 * std::abs(pd2));

    // The actuator force follows the same actuator rate (pressures unchanged, viscous friction of the cylinder)
    const double c = 1e5;
    const double force = p1 * A1 - p2 * A2 - c * sd;
    EXPECT_NEAR(actuator->GetActuatorForce(), force, 1e-9 * std::abs(force));
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, three_volume_flows) {
    // Circuit and cylinder parameters
    const double Bo = 1500e6;
    const double Bh = 150e6;
    const double Bc = 31500e6;
    const double Vh1 = 3.14e-5;
    const double Vh2 = 7.85e-5;
    const double Vh3 = 4.71e-5;
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double L1 = 0.2;
    const double L2 = 0.25;
    const double p1 = 3e6;
    const double p2 = 2e6;
    const double p3 = 0;  // initial pressure of the hose volume 3 (ChHydraulicActuator3)
    const double pP = 7.6e6;
    const double pT = 0.1e6;
    const double U = 0.5;  // spool position (constant input)

    // Directional valve: 24 l/min at 35 bar; throttle valve: orifice of 6 mm, discharge coefficient 0.8, oil 850 kg/m^3
    const double Qn = 24e-3 / 60;
    const double dpn = 35e5;
    const double Dt = 0.006;
    const double rho = 850;
    const double Cd = 0.8;
    const double limit = 2e5;

    ChSystemNSC sys;

    auto actuator = chrono_types::make_shared<ChHydraulicActuator3>();
    actuator->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(U));
    actuator->SetPressures(pP, pT);
    actuator->SetBulkModuli(Bo, Bh, Bc);
    actuator->SetHoseVolumes(Vh1, Vh2, Vh3);
    actuator->Cylinder().SetDimensions(pistonD, rodD);
    actuator->Cylinder().SetInitialChamberLengths(L1, L2);
    actuator->Cylinder().SetInitialChamberPressures(p1, p2);
    actuator->DirectionalValve().SetCharacteristicParameters(limit, Qn, dpn);
    actuator->DirectionalValve().SetInitialSpoolPosition(U);
    actuator->ThrottleValve().SetParameters(Dt, rho, limit, Cd);
    actuator->SetActuatorInitialLength(0.5);
    sys.Add(actuator);

    sys.Setup();
    sys.Update();
    ASSERT_EQ(actuator->GetRHS().size(), 4);

    // All pressure differences are above the laminar limit
    const double Cv = Qn / std::sqrt(dpn);
    const double Cv_t = Cd * (CH_PI * Dt * Dt / 4) * std::sqrt(2 / rho);
    const double QP3 = Cv * U * std::sqrt(pP - p3);
    const double Q2T = Cv * U * std::sqrt(p2 - pT);
    const double Q31 = Cv_t * std::copysign(std::sqrt(std::abs(p3 - p1)), p3 - p1);

    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double V1 = Vh1 + A1 * L1;
    const double V2 = Vh2 + A2 * L2;
    const double V3 = Vh3;
    const double Be1 = EffectiveBulkModulus(Bo, Bh, Bc, Vh1, A1 * L1);
    const double Be2 = EffectiveBulkModulus(Bo, Bh, Bc, Vh2, A2 * L2);
    const double Be3 = EffectiveBulkModulus(Bo, Bh, Bc, Vh3, 0);

    const double pd1 = (Be1 / V1) * Q31;
    const double pd2 = -(Be2 / V2) * Q2T;
    const double pd3 = (Be3 / V3) * (QP3 - Q31);

    const auto& rhs = actuator->GetRHS();
    EXPECT_NEAR(rhs(0), 0.0, 1e-12);
    EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
    EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));
    EXPECT_NEAR(rhs(3), pd3, 1e-9 * std::abs(pd3));

    // Conservation of the oil volume: the volume changes add up to the net flow from the pump to the tank
    double dV = (V1 / Be1) * rhs(1) + (V2 / Be2) * rhs(2) + (V3 / Be3) * rhs(3);
    EXPECT_NEAR(dV, QP3 - Q2T, 1e-9 * QP3);
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, overtravel_pressure_rates) {
    const double Bo = 1500e6;
    const double Bh = 150e6;
    const double Bc = 31500e6;
    const double Vh1 = 3.14e-5;
    const double Vh2 = 7.85e-5;
    const double Vh3 = 4.71e-5;
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double L1 = 0.2;
    const double L2 = 0.25;
    const double p1 = 3e6;
    const double p2 = 2e6;
    const double p3 = 0;
    const double pP = 7.6e6;
    const double pT = 0.1e6;

    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double Qn = 24e-3 / 60;
    const double dpn = 35e5;
    const double Dt = 0.006;
    const double rho = 850;
    const double Cd = 0.8;
    const double limit = 2e5;
    const double Cv = Qn / std::sqrt(dpn);
    const double Cv_t = Cd * (CH_PI * Dt * Dt / 4) * std::sqrt(2 / rho);
    const double Be_hose = 1 / (1 / Bo + 1 / Bh);

    // ChHydraulicCylinder::ComputeChamberVolumes clamps negative lengths to zero while EvalForce keeps signed L
    ChHydraulicCylinder cyl;
    cyl.SetDimensions(pistonD, rodD);
    cyl.SetInitialChamberLengths(L1, L2);
    const double ds_ext = 0.50;  // Lc = (0.70, -0.25), deep in negative-Be/V regime if unclamped
    auto Lc_ext = cyl.ComputeChamberLengths(ds_ext);
    auto Vc_ext = cyl.ComputeChamberVolumes(Lc_ext);
    EXPECT_NEAR(Vc_ext(0), A1 * (L1 + ds_ext), 1e-12);
    EXPECT_DOUBLE_EQ(Vc_ext(1), 0.0);

    const double ds_ret = -0.45;  // Lc = (-0.25, 0.70)
    auto Lc_ret = cyl.ComputeChamberLengths(ds_ret);
    auto Vc_ret = cyl.ComputeChamberVolumes(Lc_ret);
    EXPECT_DOUBLE_EQ(Vc_ret(0), 0.0);
    EXPECT_NEAR(Vc_ret(1), A2 * (L2 - ds_ret), 1e-12);

    const double k_end = 1e7;
    const double c_end = 5e3;
    const double L_end = 0.008;
    const double c_visc = 1e5;
    const double sd_test = 0.2;
    const double expected_force = (p1 * A1 - p2 * A2) - c_visc * sd_test - k_end * (L_end - Lc_ext(1)) - c_end * sd_test;
    EXPECT_NEAR(cyl.EvalForce(Vec2(p1, p2), ds_ext, sd_test), expected_force, 1e-9 * std::abs(expected_force));

    // ChHydraulicActuator2: extension over-travel (including exact V2=0 crossing) and retraction over-travel
    {
        const double s0 = 0.5;
        const double U_ext = 0.5;
        ChSystemNSC sys;
        auto act = chrono_types::make_shared<ChHydraulicActuator2>();
        act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(U_ext));
        act->SetPressures(pP, pT);
        act->SetBulkModuli(Bo, Bh, Bc);
        act->SetHoseVolumes(Vh1, Vh2);
        act->Cylinder().SetDimensions(pistonD, rodD);
        act->Cylinder().SetInitialChamberLengths(L1, L2);
        act->Cylinder().SetInitialChamberPressures(p1, p2);
        act->DirectionalValve().SetCharacteristicParameters(limit, Qn, dpn);
        act->DirectionalValve().SetInitialSpoolPosition(U_ext);
        act->SetActuatorInitialLength(s0);
        sys.Add(act);
        sys.Setup();

        // Deep extension over-travel: collapsed chamber 2 has V2 = Vh2 and Be2 = Be_hose
        act->SetActuatorLength(s0 + ds_ext, sd_test);
        sys.Update();
        {
            const double V1 = Vh1 + A1 * (L1 + ds_ext);
            const double Be1 = EffectiveBulkModulus(Bo, Bh, Bc, Vh1, A1 * (L1 + ds_ext));
            const double Q1 = Cv * U_ext * std::sqrt(pP - p1);
            const double Q2 = Cv * U_ext * std::sqrt(p2 - pT);
            const double pd1 = (Be1 / V1) * (Q1 - A1 * sd_test);
            const double pd2 = (Be_hose / Vh2) * (A2 * sd_test - Q2);
            const auto& rhs = act->GetRHS();
            EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
            EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));
        }

        // Exact raw zero-volume crossing ds = L2 + Vh2 / A2 (where Vh2 + A2 * L2 == 0)
        const double ds_pole = L2 + Vh2 / A2;
        act->SetActuatorLength(s0 + ds_pole, sd_test);
        sys.Update();
        {
            const double V1 = Vh1 + A1 * (L1 + ds_pole);
            const double Be1 = EffectiveBulkModulus(Bo, Bh, Bc, Vh1, A1 * (L1 + ds_pole));
            const double Q1 = Cv * U_ext * std::sqrt(pP - p1);
            const double Q2 = Cv * U_ext * std::sqrt(p2 - pT);
            const double pd1 = (Be1 / V1) * (Q1 - A1 * sd_test);
            const double pd2 = (Be_hose / Vh2) * (A2 * sd_test - Q2);
            const auto& rhs = act->GetRHS();
            EXPECT_TRUE(rhs.allFinite());
            EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
            EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));
        }

        // Implicit Euler integration at frozen extension over-travel: pressure decays monotonically toward pT
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
        sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
        act->SetActuatorLength(s0 + ds_ext, 0.0);
        for (int i = 0; i < 20; i++) {
            sys.DoStepDynamics(1e-3);
        }
        auto p_after = act->GetCylinderPressures();
        EXPECT_TRUE(std::isfinite(p_after[0]) && std::isfinite(p_after[1]));
        EXPECT_GT(p_after[0], p1);
        EXPECT_LE(p_after[0], pP + 1.0);
        EXPECT_LT(p_after[1], p2);
        EXPECT_GE(p_after[1], pT - 1.0);
    }

    // ChHydraulicActuator2: retraction over-travel (Lc(0) < 0) and zero-hose edge case
    {
        const double s0 = 0.5;
        const double U_ret = -0.5;
        ChSystemNSC sys;
        auto act = chrono_types::make_shared<ChHydraulicActuator2>();
        act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(U_ret));
        act->SetPressures(pP, pT);
        act->SetBulkModuli(Bo, Bh, Bc);
        act->SetHoseVolumes(Vh1, Vh2);
        act->Cylinder().SetDimensions(pistonD, rodD);
        act->Cylinder().SetInitialChamberLengths(L1, L2);
        act->Cylinder().SetInitialChamberPressures(p1, p2);
        act->DirectionalValve().SetCharacteristicParameters(limit, Qn, dpn);
        act->DirectionalValve().SetInitialSpoolPosition(U_ret);
        act->SetActuatorInitialLength(s0);
        sys.Add(act);
        sys.Setup();

        act->SetActuatorLength(s0 + ds_ret, -sd_test);
        sys.Update();
        const double V2 = Vh2 + A2 * (L2 - ds_ret);
        const double Be2 = EffectiveBulkModulus(Bo, Bh, Bc, Vh2, A2 * (L2 - ds_ret));
        const double Q1 = U_ret * Cv * std::sqrt(p1 - pT);
        const double Q2 = U_ret * Cv * std::sqrt(pP - p2);
        const double pd1 = (Be_hose / Vh1) * (Q1 - A1 * (-sd_test));
        const double pd2 = (Be2 / V2) * (A2 * (-sd_test) - Q2);
        const auto& rhs = act->GetRHS();
        EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
        EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));

        // Zero hose volume with collapsed chamber does not produce NaN/Inf
        act->SetHoseVolumes(0.0, 0.0);
        act->SetActuatorLength(s0 + ds_ext, sd_test);
        sys.Update();
        EXPECT_TRUE(act->GetRHS().allFinite());
        EXPECT_DOUBLE_EQ(act->GetRHS()(2), 0.0);
    }

    // ChHydraulicActuator3: extension and retraction over-travel
    {
        const double s0 = 0.5;
        const double U_ext = 0.5;
        ChSystemNSC sys;
        auto act = chrono_types::make_shared<ChHydraulicActuator3>();
        act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(U_ext));
        act->SetPressures(pP, pT);
        act->SetBulkModuli(Bo, Bh, Bc);
        act->SetHoseVolumes(Vh1, Vh2, Vh3);
        act->Cylinder().SetDimensions(pistonD, rodD);
        act->Cylinder().SetInitialChamberLengths(L1, L2);
        act->Cylinder().SetInitialChamberPressures(p1, p2);
        act->DirectionalValve().SetCharacteristicParameters(limit, Qn, dpn);
        act->DirectionalValve().SetInitialSpoolPosition(U_ext);
        act->ThrottleValve().SetParameters(Dt, rho, limit, Cd);
        act->SetActuatorInitialLength(s0);
        sys.Add(act);
        sys.Setup();

        act->SetActuatorLength(s0 + ds_ext, sd_test);
        sys.Update();
        {
            const double V1 = Vh1 + A1 * (L1 + ds_ext);
            const double Be1 = EffectiveBulkModulus(Bo, Bh, Bc, Vh1, A1 * (L1 + ds_ext));
            const double QP3 = Cv * U_ext * std::sqrt(pP - p3);
            const double Q2T = Cv * U_ext * std::sqrt(p2 - pT);
            const double Q31 = Cv_t * std::copysign(std::sqrt(std::abs(p3 - p1)), p3 - p1);
            const double pd1 = (Be1 / V1) * (Q31 - A1 * sd_test);
            const double pd2 = (Be_hose / Vh2) * (A2 * sd_test - Q2T);
            const double pd3 = (Be_hose / Vh3) * (QP3 - Q31);
            const auto& rhs = act->GetRHS();
            EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
            EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));
            EXPECT_NEAR(rhs(3), pd3, 1e-9 * std::abs(pd3));
        }

        // Implicit Euler integration at frozen extension over-travel stays finite and bounded
        sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
        sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
        act->SetActuatorLength(s0 + ds_ext, 0.0);
        for (int i = 0; i < 20; i++) {
            sys.DoStepDynamics(1e-3);
        }
        auto p_after = act->GetCylinderPressures();
        EXPECT_TRUE(std::isfinite(p_after[0]) && std::isfinite(p_after[1]) && std::isfinite(act->GetStates()(3)));
        EXPECT_LT(p_after[1], p2);
        EXPECT_GE(p_after[1], pT - 1.0);
    }

    // ChHydraulicActuator3: retraction over-travel (Lc(0) < 0) and zero-hose edge case
    {
        const double s0 = 0.5;
        const double U_ret = -0.5;
        ChSystemNSC sys;
        auto act = chrono_types::make_shared<ChHydraulicActuator3>();
        act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(U_ret));
        act->SetPressures(pP, pT);
        act->SetBulkModuli(Bo, Bh, Bc);
        act->SetHoseVolumes(Vh1, Vh2, Vh3);
        act->Cylinder().SetDimensions(pistonD, rodD);
        act->Cylinder().SetInitialChamberLengths(L1, L2);
        act->Cylinder().SetInitialChamberPressures(p1, p2);
        act->DirectionalValve().SetCharacteristicParameters(limit, Qn, dpn);
        act->DirectionalValve().SetInitialSpoolPosition(U_ret);
        act->ThrottleValve().SetParameters(Dt, rho, limit, Cd);
        act->SetActuatorInitialLength(s0);
        sys.Add(act);
        sys.Setup();

        act->SetActuatorLength(s0 + ds_ret, -sd_test);
        sys.Update();
        const double V2 = Vh2 + A2 * (L2 - ds_ret);
        const double Be2 = EffectiveBulkModulus(Bo, Bh, Bc, Vh2, A2 * (L2 - ds_ret));
        // |p3 - pT| = 0.1e6 < limit = 2e5 (laminar branch); |pP - p2| > limit (turbulent branch)
        const double Q0 = -Cv * std::abs(U_ret) * std::sqrt(limit) * ((p3 - pT) / limit);
        const double Q1 = U_ret * Cv * std::sqrt(pP - p2);
        const double Q31 = Cv_t * std::copysign(std::sqrt(std::abs(p3 - p1)), p3 - p1);
        const double pd1 = (Be_hose / Vh1) * (Q31 - A1 * (-sd_test));
        const double pd2 = (Be2 / V2) * (A2 * (-sd_test) - Q1);
        const double pd3 = (Be_hose / Vh3) * (Q0 - Q31);
        const auto& rhs = act->GetRHS();
        EXPECT_NEAR(rhs(1), pd1, 1e-9 * std::abs(pd1));
        EXPECT_NEAR(rhs(2), pd2, 1e-9 * std::abs(pd2));
        EXPECT_NEAR(rhs(3), pd3, 1e-9 * std::abs(pd3));

        // Zero hose volumes with collapsed chamber do not produce NaN/Inf
        act->SetHoseVolumes(0.0, 0.0, 0.0);
        act->SetActuatorLength(s0 + ds_ext, sd_test);
        sys.Update();
        EXPECT_TRUE(act->GetRHS().allFinite());
        EXPECT_DOUBLE_EQ(act->GetRHS()(2), 0.0);
        EXPECT_DOUBLE_EQ(act->GetRHS()(3), 0.0);
    }
}

// -----------------------------------------------------------------------------

TEST(ChHydraulicActuator, overtravel_coupled_dynamics) {
    const double pistonD = 0.14;
    const double rodD = 0.05;
    const double L1 = 0.20;
    const double L2 = 0.002;
    const double Vh1 = 3.14e-5;
    const double Vh2 = 1.0e-5;
    const double pP = 20.0e6;
    const double pT = 0.1e6;
    const double p1_0 = 20.0e6;
    const double p2_0 = 2.0e6;
    const double mass = 200.0;
    const double g = 9.81;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(mass);
    body->SetPos(ChVector3d(0, 0, 0.5));
    sys.AddBody(body);

    auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
    guide->Initialize(body, ground, ChFrame<>(ChVector3d(0, 0, 0.5), QUNIT));
    sys.AddLink(guide);

    auto act = chrono_types::make_shared<ChHydraulicActuator2>();
    act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(1.0));
    act->SetPressures(pP, pT);
    act->SetHoseVolumes(Vh1, Vh2);
    act->Cylinder().SetDimensions(pistonD, rodD);
    act->Cylinder().SetInitialChamberLengths(L1, L2);
    act->Cylinder().SetInitialChamberPressures(p1_0, p2_0);
    act->DirectionalValve().SetInitialSpoolPosition(1.0);
    act->Initialize(ground, body, false, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0.5));
    sys.Add(act);

    // Partial-pivoted LU handles the multi-scale mechanical-pressure Jacobian without unscaled QR rank truncation
    // when small collapsed chamber volumes (Vh2 = 1e-5 m^3) produce large dp2/dvz coupling (~3e7 Pa/(m/s)).
    auto solver = chrono_types::make_shared<ChSolverSparseLU>();
    sys.SetSolver(solver);
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT);
    auto integrator = std::static_pointer_cast<ChTimestepperEulerImplicit>(sys.GetTimestepper());
    integrator->SetMaxIters(50);
    integrator->SetAbsTolerances(1e-4, 1e-4);

    // Actuator force exceeds end-damper force at L2 = 0, driving L2 past V2 = 0 and 1/Be2 = 0 into
    // negative chamber length before settling at the analytic end-stop equilibrium.
    const double dt = 2e-4;
    const int num_steps = 10000;  // 2.0 s
    for (int i = 0; i < num_steps; i++) {
        sys.DoStepDynamics(dt);
    }

    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double k_end = 1e7;
    const double L_end = 0.008;
    const double L2_eq = L_end - (pP * A1 - pT * A2 - mass * g) / k_end;
    const double z_eq = 0.5 + (L2 - L2_eq);

    auto p = act->GetCylinderPressures();
    EXPECT_TRUE(std::isfinite(body->GetPos().z()) && std::isfinite(body->GetPosDt().z()));
    EXPECT_TRUE(std::isfinite(p[0]) && std::isfinite(p[1]));
    EXPECT_NEAR(body->GetPos().z(), z_eq, 1e-5);
    EXPECT_NEAR(body->GetPosDt().z(), 0.0, 1e-4);
    EXPECT_NEAR(p[0], pP, 1e-4 * pP);
    EXPECT_NEAR(p[1], pT, 1e-3 * pT);
}

// -----------------------------------------------------------------------------

static ChVectorDynamic<> ActuatorForces(ChSystem& sys, ChHydraulicActuatorBase& act, const ChState& x, const ChStateDelta& v, double time) {
    sys.StateScatter(x, v, time, UpdateFlags::UPDATE_ALL);
    ChVectorDynamic<> Q(sys.GetNumCoordsVelLevel());
    Q.setZero();
    static_cast<ChPhysicsItem&>(act).IntLoadResidual_F(act.GetOffset_w(), Q, 1.0);
    return Q;
}

template <typename ActuatorT>
static void VerifyActuatorJacobiansFD(double L1, double L2, const std::string& label) {
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(VNULL);

    auto body1 = chrono_types::make_shared<ChBody>();
    body1->SetMass(2.0);
    body1->SetInertiaXX(ChVector3d(0.1, 0.2, 0.3));
    body1->SetPos(ChVector3d(0.3, -0.2, 0.7));
    body1->SetRot(QuatFromAngleAxis(0.6, ChVector3d(1.0, 2.0, -0.5).GetNormalized()));
    body1->SetPosDt(ChVector3d(0.4, -0.3, 0.8));
    body1->SetAngVelLocal(ChVector3d(0.5, -1.2, 0.7));
    sys.AddBody(body1);

    auto body2 = chrono_types::make_shared<ChBody>();
    body2->SetMass(3.0);
    body2->SetInertiaXX(ChVector3d(0.2, 0.3, 0.4));
    body2->SetPos(ChVector3d(-0.1, 0.4, 0.1));
    body2->SetRot(QuatFromAngleAxis(0.9, ChVector3d(-0.4, 1.1, 0.9).GetNormalized()));
    body2->SetPosDt(ChVector3d(-0.2, 0.6, -0.5));
    body2->SetAngVelLocal(ChVector3d(-0.8, 0.3, 1.1));
    sys.AddBody(body2);

    auto act = chrono_types::make_shared<ActuatorT>();
    act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(0.5));
    act->Cylinder().SetInitialChamberLengths(L1, L2);
    act->Cylinder().SetInitialChamberPressures(4.1e6, 3.4e6);
    act->DirectionalValve().SetInitialSpoolPosition(0.5);
    act->Initialize(body1, body2, true, ChVector3d(0.12, -0.05, 0.08), ChVector3d(-0.07, 0.09, -0.04));
    sys.Add(act);

    sys.Setup();
    sys.Update(UpdateFlags::UPDATE_ALL);
    sys.DescriptorPrepareInject();

    ChSparseMatrix M_sp, K_sp, R_sp;
    sys.GetMassMatrix(M_sp);
    sys.GetStiffnessMatrix(K_sp);
    sys.GetDampingMatrix(R_sp);
    ChMatrixDynamic<> M(M_sp);
    ChMatrixDynamic<> K(K_sp);
    ChMatrixDynamic<> R(R_sp);

    const int nq = sys.GetNumCoordsPosLevel();
    const int nv = sys.GetNumCoordsVelLevel();
    const int node = static_cast<int>(nv - 12);

    // Mass matrix must carry body masses/inertias and unit diagonal on ODE states (no double-counting)
    for (int i = 0; i < node; i++) {
        EXPECT_NEAR(M(12 + i, 12 + i), 1.0, 1e-12) << label;
    }

    ChState x(nq, &sys);
    ChStateDelta v(nv, &sys);
    double time = 0.0;
    sys.StateGather(x, v, time);

    ChMatrixDynamic<> K_fd(nv, nv);
    ChMatrixDynamic<> R_fd(nv, nv);
    K_fd.setZero();
    R_fd.setZero();

    const double h_pos = 1e-6;
    ChState x_pert(nq, &sys);
    ChStateDelta dx(nv, &sys);
    for (int j = 0; j < 12; j++) {
        dx.setZero(nv, &sys);
        dx(j) = h_pos;
        sys.StateIncrementX(x_pert, x, dx);
        auto Qp = ActuatorForces(sys, *act, x_pert, v, time);
        dx(j) = -h_pos;
        sys.StateIncrementX(x_pert, x, dx);
        auto Qm = ActuatorForces(sys, *act, x_pert, v, time);
        K_fd.col(j) = -(Qp - Qm) / (2.0 * h_pos);
    }

    ChStateDelta v_pert(nv, &sys);
    for (int j = 0; j < nv; j++) {
        double h_vel = (j >= 13) ? 1.0 : 1e-6;  // 1 Pa step for MPa-scale pressure states
        v_pert = v;
        v_pert(j) += h_vel;
        auto Qp = ActuatorForces(sys, *act, x, v_pert, time);
        v_pert(j) -= 2.0 * h_vel;
        auto Qm = ActuatorForces(sys, *act, x, v_pert, time);
        R_fd.col(j) = -(Qp - Qm) / (2.0 * h_vel);
    }
    sys.StateScatter(x, v, time, UpdateFlags::UPDATE_ALL);

    // Check K (all columns) and R (mechanical 12x12 and mechanical-ODE coupling blocks) against central FD
    double k_scale = std::max(1.0, K_fd.cwiseAbs().maxCoeff());
    EXPECT_LE((K - K_fd).cwiseAbs().maxCoeff(), 1e-6 * k_scale) << label << ": K mismatch";

    double r_mech_scale = std::max(1.0, R_fd.topLeftCorner(12, 12).cwiseAbs().maxCoeff());
    EXPECT_LE((R.topLeftCorner(12, 12) - R_fd.topLeftCorner(12, 12)).cwiseAbs().maxCoeff(), 1e-6 * r_mech_scale) << label << ": R_mech mismatch";

    double r_mo_scale = std::max(1.0, R_fd.topRightCorner(12, node).cwiseAbs().maxCoeff());
    EXPECT_LE((R.topRightCorner(12, node) - R_fd.topRightCorner(12, node)).cwiseAbs().maxCoeff(), 1e-6 * r_mo_scale) << label << ": R_mech_ode mismatch";

    double r_om_scale = std::max(1.0, R_fd.bottomLeftCorner(node, 12).cwiseAbs().maxCoeff());
    EXPECT_LE((R.bottomLeftCorner(node, 12) - R_fd.bottomLeftCorner(node, 12)).cwiseAbs().maxCoeff(), 1e-6 * r_om_scale) << label << ": R_ode_mech mismatch";
}

TEST(ChHydraulicActuator, jacobians_fd) {
    VerifyActuatorJacobiansFD<ChHydraulicActuator2>(0.221, 0.221, "Actuator2 normal");
    VerifyActuatorJacobiansFD<ChHydraulicActuator2>(0.221, 0.004, "Actuator2 end-stop");
    VerifyActuatorJacobiansFD<ChHydraulicActuator3>(0.221, 0.221, "Actuator3 normal");
    VerifyActuatorJacobiansFD<ChHydraulicActuator3>(0.221, 0.004, "Actuator3 end-stop");
}

// -----------------------------------------------------------------------------

static void RunLightMassCase(ChTimestepper::Type stepper_type,
                             double dt,
                             double duration,
                             double L2,
                             double p1_0,
                             double p2_0,
                             double U0,
                             double Uref,
                             double& out_z,
                             double& out_vz,
                             std::array<double, 2>& out_p,
                             double& out_avg_iters) {
    const double mass = 50.0;
    const double g = 9.81;

    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0, 0, -g));

    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(mass);
    body->SetPos(ChVector3d(0, 0, 0.5));
    sys.AddBody(body);

    auto guide = chrono_types::make_shared<ChLinkLockPrismatic>();
    guide->Initialize(body, ground, ChFrame<>(ChVector3d(0, 0, 0.5), QUNIT));
    sys.AddLink(guide);

    auto act = chrono_types::make_shared<ChHydraulicActuator2>();
    act->SetInputFunction(chrono_types::make_shared<ChFunctionConst>(Uref));
    act->Cylinder().SetInitialChamberLengths(0.5, L2);
    act->Cylinder().SetInitialChamberPressures(p1_0, p2_0);
    act->DirectionalValve().SetInitialSpoolPosition(U0);
    act->Initialize(ground, body, false, ChVector3d(0, 0, 0), ChVector3d(0, 0, 0.5));
    sys.Add(act);

    sys.SetSolver(chrono_types::make_shared<ChSolverSparseQR>());
    sys.SetTimestepperType(stepper_type);
    if (auto imp = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
        imp->SetMaxIters(50);
        imp->SetAbsTolerances(1e-4, 1e-4);
    }

    const int nsteps = static_cast<int>(std::llround(duration / dt));
    unsigned int total_iters = 0;
    for (int i = 0; i < nsteps; i++) {
        sys.DoStepDynamics(dt);
        if (auto imp = std::dynamic_pointer_cast<ChTimestepperImplicit>(sys.GetTimestepper())) {
            total_iters += imp->GetNumStepIterations();
        }
    }

    out_z = body->GetPos().z();
    out_vz = body->GetPosDt().z();
    out_p = act->GetCylinderPressures();
    out_avg_iters = static_cast<double>(total_iters) / nsteps;
}

TEST(ChHydraulicActuator, light_mass_step_stability) {
    // m = 50 kg, c = 1e5 N*s/m, dt = 1e-3 s gives dt * c / m = 2.0 > 1 (diverges without body KRM Jacobian).
    const double pistonD = 0.08;
    const double rodD = 0.035;
    const double A1 = CH_PI * pistonD * pistonD / 4;
    const double A2 = A1 - CH_PI * rodD * rodD / 4;
    const double p2_0 = 3.461e6;
    const double p1_0 = (4905.0 + p2_0 * A2) / A1;  // 10x weight initial force

    double z_ref = 0, vz_ref = 0, avg_it_ref = 0;
    std::array<double, 2> p_ref{};
    RunLightMassCase(ChTimestepper::Type::EULER_IMPLICIT, 1e-4, 1.0, 0.5, p1_0, p2_0, 0.0, 0.5, z_ref, vz_ref, p_ref, avg_it_ref);

    double z_ei = 0, vz_ei = 0, avg_it_ei = 0;
    std::array<double, 2> p_ei{};
    RunLightMassCase(ChTimestepper::Type::EULER_IMPLICIT, 1e-3, 1.0, 0.5, p1_0, p2_0, 0.0, 0.5, z_ei, vz_ei, p_ei, avg_it_ei);
    EXPECT_TRUE(std::isfinite(z_ei) && std::isfinite(vz_ei));
    EXPECT_TRUE(std::isfinite(p_ei[0]) && std::isfinite(p_ei[1]));
    EXPECT_LE(avg_it_ei, 5.0);
    EXPECT_NEAR(z_ei, z_ref, 1e-4);
    EXPECT_NEAR(vz_ei, vz_ref, 1e-4);
    EXPECT_NEAR(p_ei[0], p_ref[0], 1e-3 * p_ref[0]);
    EXPECT_NEAR(p_ei[1], p_ref[1], 1e-3 * p_ref[1]);

    double z_lin = 0, vz_lin = 0, avg_it_lin = 0;
    std::array<double, 2> p_lin{};
    RunLightMassCase(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED, 1e-3, 1.0, 0.5, p1_0, p2_0, 0.0, 0.5, z_lin, vz_lin, p_lin, avg_it_lin);
    EXPECT_TRUE(std::isfinite(z_lin) && std::isfinite(vz_lin));
    EXPECT_NEAR(z_lin, z_ref, 1e-3);

    double z_hht = 0, vz_hht = 0, avg_it_hht = 0;
    std::array<double, 2> p_hht{};
    RunLightMassCase(ChTimestepper::Type::HHT, 1e-3, 1.0, 0.5, p1_0, p2_0, 0.0, 0.5, z_hht, vz_hht, p_hht, avg_it_hht);
    EXPECT_TRUE(std::isfinite(z_hht) && std::isfinite(vz_hht));
    EXPECT_LE(avg_it_hht, 5.0);
    EXPECT_NEAR(z_hht, z_ref, 1e-3);

    // Light mass hitting the end-stop at dt = 1e-3 s settles to the analytic end-stop equilibrium
    double z_end = 0, vz_end = 0, avg_it_end = 0;
    std::array<double, 2> p_end{};
    const double pP = 7.6e6;
    const double pT = 0.1e6;
    const double L2 = 0.015;
    RunLightMassCase(ChTimestepper::Type::EULER_IMPLICIT, 1e-3, 0.5, L2, pP, pT, 1.0, 1.0, z_end, vz_end, p_end, avg_it_end);
    const double L2_eq = 0.008 - (pP * A1 - pT * A2 - 50.0 * 9.81) / 1e7;
    const double z_eq = 0.5 + (L2 - L2_eq);
    EXPECT_TRUE(std::isfinite(z_end) && std::isfinite(vz_end));
    EXPECT_LE(avg_it_end, 6.0);
    EXPECT_NEAR(z_end, z_eq, 1e-5);
    EXPECT_NEAR(vz_end, 0.0, 1e-4);
    EXPECT_NEAR(p_end[0], pP, 1e-4 * pP);
    EXPECT_NEAR(p_end[1], pT, 1e-3 * pT);
}
