// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2023 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: Radu Serban
// =============================================================================

#include <algorithm>

#include "chrono/utils/ChUtils.h"
#include "chrono/physics/ChHydraulicActuator.h"

namespace chrono {

namespace {

// Compute Be / V for a lumped oil volume composed of a hose volume Vh and a cylinder chamber volume Vc.
// Clamping Vc >= 0 avoids negative chamber volumes, zero-volume poles, and negative effective bulk moduli
// when piston over-travel pushes the displacement beyond the chamber length.
double ComputeHydraulicStiffness(double Bo, double Bh, double Bc, double Vh, double Vc) {
    double Vc_pos = std::max(0.0, Vc);
    double Vh_pos = std::max(0.0, Vh);
    double V = Vh_pos + Vc_pos;
    if (V <= 0.0)
        return 0.0;
    double ooBe = 1.0 / Bo + (Vc_pos / V) / Bc + (Vh_pos / V) / Bh;
    return (1.0 / ooBe) / V;
}

}  // namespace

ChHydraulicActuatorBase::ChHydraulicActuatorBase()
    : is_attached(false), m_body1(nullptr), m_body2(nullptr), s_0(0), s(0), sd(0), pP(7.6e6), pT(0.1e6), calculate_consistent_IC(false), F0(0) {}

void ChHydraulicActuatorBase::SetPressures(double pump_pressure, double tank_pressure) {
    pP = pump_pressure;
    pT = tank_pressure;
}

void ChHydraulicActuatorBase::SetActuatorInitialLength(double len) {
    s_0 = len;
    s = len;
    sd = 0;
}

void ChHydraulicActuatorBase::SetActuatorLength(double len, double vel) {
    // Do nothing if not attached to bodies
    if (is_attached)
        return;

    s = len;
    sd = vel;
}

void ChHydraulicActuatorBase::SetInitialLoad(double initial_load) {
    calculate_consistent_IC = true;
    F0 = initial_load;
}

void ChHydraulicActuatorBase::SetupInitial() {
    ChExternalDynamicsODE::SetupInitial();

    if (is_attached) {
        m_KRM_coupled.SetVariables({&m_body1->Variables(), &m_body2->Variables(), &Variables()});
        unsigned int n = 12 + GetNumStates();
        m_K.setZero(n, n);
        m_R.setZero(n, n);
    }
}

void ChHydraulicActuatorBase::SetupInitialState() {
    OnInitialize(cyl.p0, cyl.L0, dvalve.U0);

    // Load the initial conditions of the external dynamics
    ChExternalDynamicsODE::SetupInitialState();
}

void ChHydraulicActuatorBase::Initialize(std::shared_ptr<ChBody> body1,  // first connected body
                                         std::shared_ptr<ChBody> body2,  // second connected body
                                         bool local,                     // true if locations given in body local frames
                                         ChVector3d loc1,                // location of connection point on body 1
                                         ChVector3d loc2                 // location of connection point on body 2
) {
    is_attached = true;
    ResetInitialization();

    // Cache connected bodies and body local connection points
    m_body1 = body1.get();
    m_body2 = body2.get();

    if (local) {
        m_loc1 = loc1;
        m_loc2 = loc2;
        m_aloc1 = body1->TransformPointLocalToParent(loc1);
        m_aloc2 = body2->TransformPointLocalToParent(loc2);
    } else {
        m_loc1 = body1->TransformPointParentToLocal(loc1);
        m_loc2 = body2->TransformPointParentToLocal(loc2);
        m_aloc1 = loc1;
        m_aloc2 = loc2;
    }

    // Initial actuator length and rate (current values until the first update)
    s_0 = (m_aloc1 - m_aloc2).Length();
    s = s_0;
    sd = Vdot((m_aloc1 - m_aloc2).GetNormalized(), body1->PointSpeedLocalToParent(m_loc1) - body2->PointSpeedLocalToParent(m_loc2));

    // Resize temporary vector of generalized body forces
    m_Qforce.resize(12);
}

// The actuator states are allocated and set to their initial conditions during initialization. If the system was not
// initialized yet (before the first step), initialize the actuator now so that the initial values are reported.

double ChHydraulicActuatorBase::GetValvePosition() {
    if (!IsInitialized())
        InitializePhase(InitPhase::STATE);
    return ExtractValveSpoolPosition();
}

std::array<double, 2> ChHydraulicActuatorBase::GetCylinderPressures() {
    if (!IsInitialized())
        InitializePhase(InitPhase::STATE);
    Vec2 p = ExtractCylinderPressures();
    return {p(0), p(1)};
}

double ChHydraulicActuatorBase::GetActuatorForce() {
    if (!IsInitialized())
        InitializePhase(InitPhase::STATE);
    Vec2 p = ExtractCylinderPressures();
    return cyl.EvalForce(p, s - s_0, sd);
}

double ChHydraulicActuatorBase::GetInput(double t) const {
    return ChClamp(ref_fun->GetVal(t), -1.0, +1.0);
}

void ChHydraulicActuatorBase::Update(double time, UpdateFlags update_flags) {
    // If the actuator is attached to bodies, update its length and rate from the body states.
    // This must be done before updating the external dynamics, so that the pressure rates (and their Jacobian) are
    // evaluated at the current actuator length and rate.
    ChVector3d dir;
    ChVector3d vrel;
    if (is_attached) {
        m_aloc1 = m_body1->TransformPointLocalToParent(m_loc1);
        m_aloc2 = m_body2->TransformPointLocalToParent(m_loc2);

        auto avel1 = m_body1->PointSpeedLocalToParent(m_loc1);
        auto avel2 = m_body2->PointSpeedLocalToParent(m_loc2);
        vrel = avel1 - avel2;

        auto d = m_aloc1 - m_aloc2;
        s = d.Length();
        dir = (s > 1e-12) ? (d / s) : VNULL;
        sd = Vdot(dir, vrel);

        ////std::cout << "time = " << time << "    s=" << s << "   sd=" << sd << std::endl;
    }

    // Update the external dynamics
    ChExternalDynamicsODE::Update(time, update_flags);

    // If the actuator is attached to bodies, calculate the generated force and Jacobians for the two bodies.
    if (is_attached) {
        // Actuator force
        auto f = GetActuatorForce();
        ChVector3d force = f * dir;

        // Force and moment acting on body 1
        auto atorque1 = Vcross(m_aloc1 - m_body1->GetPos(), force);          // applied torque (absolute frame)
        auto ltorque1 = m_body1->TransformDirectionParentToLocal(atorque1);  // applied torque (local frame)
        m_Qforce.segment(0, 3) = force.eigen();
        m_Qforce.segment(3, 3) = ltorque1.eigen();

        // Force and moment acting on body 2
        auto atorque2 = Vcross(m_aloc2 - m_body2->GetPos(), -force);         // applied torque (absolute frame)
        auto ltorque2 = m_body2->TransformDirectionParentToLocal(atorque2);  // applied torque (local frame)
        m_Qforce.segment(6, 3) = -force.eigen();
        m_Qforce.segment(9, 3) = ltorque2.eigen();

        if (m_KRM_coupled.GetNumVariables() > 0) {
            ComputeJacobians(f, dir, force, vrel);
        }
    }
}

void ChHydraulicActuatorBase::ComputeJacobians(double f, const ChVector3d& dir, const ChVector3d& force, const ChVector3d& vrel) {
    if (s <= 1e-12) {
        m_K.setZero();
        m_R.setZero();
        return;
    }

    const auto& R1 = m_body1->GetRotMat();
    const auto& R2 = m_body2->GetRotMat();

    // Point displacement Jacobians: delta(p_i) = Jp_i * delta(q_i), with delta(q_i) = [delta(x_i); delta(theta_local_i)]
    ChMatrixNM<double, 3, 6> Jp1;
    Jp1.block<3, 3>(0, 0).setIdentity();
    Jp1.block<3, 3>(0, 3) = -R1 * ChStarMatrix33<>(m_loc1);

    ChMatrixNM<double, 3, 6> Jp2;
    Jp2.block<3, 3>(0, 0).setIdentity();
    Jp2.block<3, 3>(0, 3) = -R2 * ChStarMatrix33<>(m_loc2);

    ChMatrixNM<double, 3, 12> Jp;
    Jp.block<3, 6>(0, 0) = Jp1;
    Jp.block<3, 6>(0, 6) = -Jp2;

    // Generalized direction vector g = [g1; g2] such that sd = g^T * w and Q_mech = f * g
    ChVectorN<double, 12> g = Jp.transpose() * dir.eigen();

    double df_ds = 0.0;
    double df_dsd = 0.0;
    cyl.EvalForceDerivatives(s - s_0, df_ds, df_dsd);

    m_R.setZero();
    m_R.topLeftCorner<12, 12>() = df_dsd * (g * g.transpose());

    // Position Jacobian K_mech = dQ_mech/dq
    m_K.setZero();
    ChMatrix33<> P = (ChMatrix33<>(1.0) - dir.eigen() * dir.eigen().transpose()) / s;
    ChVectorN<double, 12> dsd_dq = Jp.transpose() * (P * vrel).eigen();
    dsd_dq.segment<3>(3) += Vcross(Vcross(m_body1->GetAngVelLocal(), m_loc1), m_body1->TransformDirectionParentToLocal(dir)).eigen();
    dsd_dq.segment<3>(9) -= Vcross(Vcross(m_body2->GetAngVelLocal(), m_loc2), m_body2->TransformDirectionParentToLocal(dir)).eigen();

    ChMatrixNM<double, 3, 12> dF1_dq = dir.eigen() * (df_ds * g + df_dsd * dsd_dq).transpose() + f * (P * Jp);
    m_K.block<6, 12>(0, 0) = Jp1.transpose() * dF1_dq;
    m_K.block<6, 12>(6, 0) = -Jp2.transpose() * dF1_dq;
    m_K.block<3, 3>(3, 3) += ChStarMatrix33<>(m_loc1) * ChStarMatrix33<>(m_body1->TransformDirectionParentToLocal(force));
    m_K.block<3, 3>(9, 9) += ChStarMatrix33<>(m_loc2) * ChStarMatrix33<>(m_body2->TransformDirectionParentToLocal(-force));

    // Mechanical-ODE pressure coupling blocks (ODE states: U, p1, p2[, p3])
    const auto& Ac = cyl.GetAreas();
    m_R.block<12, 1>(0, 12 + 1) = Ac(0) * g;
    m_R.block<12, 1>(0, 12 + 2) = -Ac(1) * g;

    double Bo_c = 0.0;
    double Bc_c = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    if (GetChamberCouplingParameters(Bo_c, Bc_c, k1, k2)) {
        m_R.block<1, 12>(12 + 1, 0) = (-k1 * Ac(0)) * g.transpose();
        m_R.block<1, 12>(12 + 2, 0) = (k2 * Ac(1)) * g.transpose();

        auto Lc = cyl.ComputeChamberLengths(s - s_0);
        const auto& rhs = GetRHS();
        double dp1d_ds = (Lc(0) > 0.0) ? (-k1 * Ac(0) * (1.0 / Bo_c + 1.0 / Bc_c) * rhs(1)) : 0.0;
        double dp2d_ds = (Lc(1) > 0.0) ? (k2 * Ac(1) * (1.0 / Bo_c + 1.0 / Bc_c) * rhs(2)) : 0.0;
        m_K.block<1, 12>(12 + 1, 0) = dp1d_ds * g.transpose() + (-k1 * Ac(0)) * dsd_dq.transpose();
        m_K.block<1, 12>(12 + 2, 0) = dp2d_ds * g.transpose() + (k2 * Ac(1)) * dsd_dq.transpose();
    }
}

void ChHydraulicActuatorBase::InjectKRMMatrices(ChSystemDescriptor& descriptor) {
    ChExternalDynamicsODE::InjectKRMMatrices(descriptor);
    if (is_attached && m_KRM_coupled.GetNumVariables() > 0) {
        descriptor.InsertKRMBlock(&m_KRM_coupled);
    }
}

void ChHydraulicActuatorBase::LoadKRMMatrices(double Kfactor, double Rfactor, double Mfactor) {
    ChExternalDynamicsODE::LoadKRMMatrices(Kfactor, Rfactor, Mfactor);
    if (is_attached && m_KRM_coupled.GetNumVariables() > 0) {
        if (!IsActive()) {
            m_KRM_coupled.GetMatrix().setZero();
            return;
        }
        // Recall to flip sign to load K = -dQ/dq and R = -dQ/dv (the ODE diagonal block is loaded by ChExternalDynamicsODE).
        m_KRM_coupled.GetMatrix() = -Kfactor * m_K - Rfactor * m_R;
    }
}

void ChHydraulicActuatorBase::IntLoadResidual_F(const unsigned int off, ChVectorDynamic<>& R, const double c) {
    if (!IsActive())
        return;

    // Load external dynamics
    ChExternalDynamicsODE::IntLoadResidual_F(off, R, c);

    if (is_attached) {
        // Add forces to connected bodies (calculated in Update)
        if (m_body1->Variables().IsActive()) {
            R.segment(m_body1->Variables().GetOffset() + 0, 3) += c * m_Qforce.segment(0, 3);
            R.segment(m_body1->Variables().GetOffset() + 3, 3) += c * m_Qforce.segment(3, 3);
        }
        if (m_body2->Variables().IsActive()) {
            R.segment(m_body2->Variables().GetOffset() + 0, 3) += c * m_Qforce.segment(6, 3);
            R.segment(m_body2->Variables().GetOffset() + 3, 3) += c * m_Qforce.segment(9, 3);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------

ChHydraulicActuator2::ChHydraulicActuator2() : hose1V(3.14e-5), hose2V(7.85e-5), Bo(1500e6), Bh(150e6), Bc(31500e6) {}

void ChHydraulicActuator2::SetBulkModuli(double oil_bulk_modulus, double hose_bulk_modulus, double cyl_bulk_modulus) {
    Bo = oil_bulk_modulus;
    Bh = hose_bulk_modulus;
    Bc = cyl_bulk_modulus;
}

void ChHydraulicActuator2::SetHoseVolumes(double hose_dvalve_piston, double hose_dvalve_rod) {
    hose1V = hose_dvalve_piston;
    hose2V = hose_dvalve_rod;
}

void ChHydraulicActuator2::SetInitialConditions(ChVectorDynamic<>& y0) {
    y0(0) = U0;
    y0(1) = pc0(0);
    y0(2) = pc0(1);
}

void ChHydraulicActuator2::CalculateRHS(double time,                 // current time
                                        const ChVectorDynamic<>& y,  // current ODE states
                                        ChVectorDynamic<>& rhs       // output ODE right-hand side vector
) {
    // Extract state
    double U = y(0);
    Vec2 p = y.segment(1, 2);

    // Get input signal
    double Uref = GetInput(time);

    ////std::cout << "      t=" << time << "  U=" << U << "  Uref=" << Uref << std::endl;

    // Evaluate state derivatives
    auto Ud = dvalve.EvaluateSpoolPositionRate(time, U, Uref);
    auto pd = EvaluatePressureRates(time, p, U);

    // Load right-hand side
    rhs(0) = Ud;
    rhs(1) = pd(0);
    rhs(2) = pd(1);
}

bool ChHydraulicActuator2::CalculateJac(double time,                   // current time
                                        const ChVectorDynamic<>& y,    // current ODE states
                                        const ChVectorDynamic<>& rhs,  // current ODE right-hand side vector
                                        ChMatrixDynamic<>& J           // output Jacobian matrix
) {
    // Do not provide Jacobian information if problem not stiff
    if (!IsStiff())
        return false;

    //// TODO: analytical Jacobian
    return false;
}

void ChHydraulicActuator2::OnInitialize(const Vec2& cyl_p0, const Vec2& cyl_L0, double dvalve_U0) {
    pc0 = cyl_p0;
    U0 = dvalve_U0;

    if (!calculate_consistent_IC)
        return;

    // Change pc0 and U0 so that it is consistent with cylinder L0.
    // Solve for U0 and pc0 from the following non-linear system:
    //   A * (p1 - p2) - F0 = 0
    //   dp1/dt = 0
    //   dp2/dt = 0

    //// TODO
    /*
    const auto& Ac = cyl.GetAreas();

    ChMatrixNM<double, 3, 3> dF;
    Vec3 F;

    auto pc0_d = EvaluatePressureRates(0, pc0, U0);
    F(0) = (pc0(0) * Ac(0) - pc0(1) * Ac(1)) - F0;
    F(1) = pc0_d(0);
    F(2) = pc0_d(1);

    dF(0, 0) = Ac(0);
    dF(0, 1) = -Ac(1);
    dF(0, 2) = 0;
    */
}

double ChHydraulicActuator2::ExtractValveSpoolPosition() const {
    const auto& y = GetStates();
    return y(0);
}

Vec2 ChHydraulicActuator2::ExtractCylinderPressures() const {
    const auto& y = GetStates();
    return Vec2(y(1), y(2));
}

bool ChHydraulicActuator2::GetChamberCouplingParameters(double& Bo_out, double& Bc_out, double& k1_out, double& k2_out) const {
    auto Lc = cyl.ComputeChamberLengths(s - s_0);
    auto Vc = cyl.ComputeChamberVolumes(Lc);
    Bo_out = Bo;
    Bc_out = Bc;
    k1_out = ComputeHydraulicStiffness(Bo, Bh, Bc, hose1V, Vc(0));
    k2_out = ComputeHydraulicStiffness(Bo, Bh, Bc, hose2V, Vc(1));
    return true;
}

Vec2 ChHydraulicActuator2::EvaluatePressureRates(double t, const Vec2& p, double U) {
    const auto& Ac = cyl.GetAreas();
    auto Lc = cyl.ComputeChamberLengths(s - s_0);
    auto Vc = cyl.ComputeChamberVolumes(Lc);

    // Compute effective hydraulic stiffness (Be / V)
    double k1 = ComputeHydraulicStiffness(Bo, Bh, Bc, hose1V, Vc(0));
    double k2 = ComputeHydraulicStiffness(Bo, Bh, Bc, hose2V, Vc(1));

    // Compute volume flows
    auto Q = dvalve.ComputeVolumeFlows(U, p.segment(0, 2), pP, pT);

    // Compute pressure rates
    Vec2 pd;
    pd(0) = k1 * (Q(0) - Ac(0) * sd);
    pd(1) = k2 * (Ac(1) * sd - Q(1));
    return pd;
}

// ---------------------------------------------------------------------------------------------------------------------

ChHydraulicActuator3::ChHydraulicActuator3()
    : hose1V(3.14e-5), hose2V(7.85e-5), hose3V(4.71e-5), Bo(1500e6), Bh(150e6), Bc(31500e6) {}

void ChHydraulicActuator3::SetBulkModuli(double oil_bulk_modulus, double hose_bulk_modulus, double cyl_bulk_modulus) {
    Bo = oil_bulk_modulus;
    Bh = hose_bulk_modulus;
    Bc = cyl_bulk_modulus;
}

void ChHydraulicActuator3::SetHoseVolumes(double hose_tvalve_piston,
                                          double hose_dvalve_rod,
                                          double hose_dvalve_tvalve) {
    hose1V = hose_tvalve_piston;
    hose2V = hose_dvalve_rod;
    hose3V = hose_dvalve_tvalve;
}

void ChHydraulicActuator3::SetInitialConditions(ChVectorDynamic<>& y0) {
    y0(0) = U0;
    y0(1) = pc0(0);
    y0(2) = pc0(1);
    y0(3) = 0.0;  //// TODO
}

void ChHydraulicActuator3::CalculateRHS(double time,                 // current time
                                        const ChVectorDynamic<>& y,  // current ODE states
                                        ChVectorDynamic<>& rhs       // output ODE right-hand side vector
) {
    // Extract state
    double U = y(0);
    Vec3 p = y.segment(1, 3);

    // Get input signal
    double Uref = GetInput(time);

    // Evaluate state derivatives
    auto Ud = dvalve.EvaluateSpoolPositionRate(time, U, Uref);
    auto pd = EvaluatePressureRates(time, p, U);

    // Load right-hand side
    rhs(0) = Ud;
    rhs(1) = pd(0);
    rhs(2) = pd(1);
    rhs(3) = pd(2);
}

bool ChHydraulicActuator3::CalculateJac(double time,                   // current time
                                        const ChVectorDynamic<>& y,    // current ODE states
                                        const ChVectorDynamic<>& rhs,  // current ODE right-hand side vector
                                        ChMatrixDynamic<>& J           // output Jacobian matrix
) {
    // Do not provide Jacobian information if problem not stiff
    if (!IsStiff())
        return false;

    //// TODO: analytical Jacobian
    return false;
}

void ChHydraulicActuator3::OnInitialize(const Vec2& cyl_p0, const Vec2& cyl_L0, double dvalve_U0) {
    pc0 = cyl_p0;
    U0 = dvalve_U0;

    if (!calculate_consistent_IC)
        return;

    //// TODO: Change pc0 and U0 so that it is consistent with cylinder L_0
}

double ChHydraulicActuator3::ExtractValveSpoolPosition() const {
    const auto& y = GetStates();
    return y(0);
}

Vec2 ChHydraulicActuator3::ExtractCylinderPressures() const {
    const auto& y = GetStates();
    return Vec2(y(1), y(2));
}

bool ChHydraulicActuator3::GetChamberCouplingParameters(double& Bo_out, double& Bc_out, double& k1_out, double& k2_out) const {
    auto Lc = cyl.ComputeChamberLengths(s - s_0);
    auto Vc = cyl.ComputeChamberVolumes(Lc);
    Bo_out = Bo;
    Bc_out = Bc;
    k1_out = ComputeHydraulicStiffness(Bo, Bh, Bc, hose1V, Vc(0));
    k2_out = ComputeHydraulicStiffness(Bo, Bh, Bc, hose2V, Vc(1));
    return true;
}

Vec3 ChHydraulicActuator3::EvaluatePressureRates(double t, const Vec3& p, double U) {
    const auto& Ac = cyl.GetAreas();
    auto Lc = cyl.ComputeChamberLengths(s - s_0);
    auto Vc = cyl.ComputeChamberVolumes(Lc);

    // Compute effective hydraulic stiffness (Be / V)
    double k1 = ComputeHydraulicStiffness(Bo, Bh, Bc, hose1V, Vc(0));
    double k2 = ComputeHydraulicStiffness(Bo, Bh, Bc, hose2V, Vc(1));
    double k3 = ComputeHydraulicStiffness(Bo, Bh, Bc, hose3V, 0.0);

    // Compute volume flows
    auto Q = dvalve.ComputeVolumeFlows(U, Vec2(p(2), p(1)), pP, pT);
    double Q31 = tvalve.ComputeVolumeFlow(p(2), p(0));

    // Compute pressure rates
    Vec3 pd;
    pd(0) = k1 * (Q31 - Ac(0) * sd);
    pd(1) = k2 * (Ac(1) * sd - Q(1));
    pd(2) = k3 * (Q(0) - Q31);
    return pd;
}

// ---------------------------------------------------------------------------------------------------------------------

}  // end namespace chrono
