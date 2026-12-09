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

#include <algorithm>
#include <stdexcept>

#include "chrono/fea/ChLinkNodeSetFrame.h"

namespace chrono {
namespace fea {

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChLinkNodeSetFrame)

ChLinkNodeSetFrame::ChLinkNodeSetFrame() : m_dc(VNULL), m_react_force(VNULL), m_react_torque(VNULL) {
    m_Jinv.setIdentity();
}

ChLinkNodeSetFrame::ChLinkNodeSetFrame(const ChLinkNodeSetFrame& other) : ChLinkBase(other) {
    m_nodes = other.m_nodes;
    m_weights = other.m_weights;
    m_r0 = other.m_r0;
    m_dc = other.m_dc;
    m_Jinv = other.m_Jinv;
    m_body = other.m_body;
    for (int k = 0; k < 6; k++)
        m_constraints[k] = other.m_constraints[k];
    m_react_force = other.m_react_force;
    m_react_torque = other.m_react_torque;
}

void ChLinkNodeSetFrame::Initialize(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes, std::shared_ptr<ChBodyFrame> reference, const std::vector<double>& weights) {
    if (!reference)
        throw std::invalid_argument("ChLinkNodeSetFrame: no reference frame");
    if (nodes.size() < 3)
        throw std::invalid_argument("ChLinkNodeSetFrame: at least three nodes are needed");
    if (!weights.empty() && weights.size() != nodes.size())
        throw std::invalid_argument("ChLinkNodeSetFrame: the number of weights differs from the number of nodes");
    for (const auto& node : nodes) {
        if (!node)
            throw std::invalid_argument("ChLinkNodeSetFrame: null node");
    }

    // Normalized weights
    std::vector<double> w_norm(nodes.size(), 1.0);
    if (!weights.empty())
        w_norm = weights;
    double wsum = 0;
    for (double w : w_norm) {
        if (!(w > 0))
            throw std::invalid_argument("ChLinkNodeSetFrame: the weights must be positive");
        wsum += w;
    }
    for (double& w : w_norm)
        w /= wsum;

    // Weighted centroid and node offsets, in the reference frame
    ChMatrix33d RT = reference->GetRotMat().transpose();
    ChVector3d centroid = VNULL;
    for (size_t i = 0; i < nodes.size(); i++)
        centroid += w_norm[i] * nodes[i]->GetPos();
    std::vector<ChVector3d> r0(nodes.size());
    ChMatrix33d J;
    J.setZero();
    for (size_t i = 0; i < nodes.size(); i++) {
        r0[i] = RT * (nodes[i]->GetPos() - centroid);
        J += w_norm[i] * (r0[i].Length2() * ChMatrix33d::Identity() - r0[i].eigen() * r0[i].eigen().transpose());
    }

    // The node set must define a rotation: J is singular for collinear nodes
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(J);
    if (!(eig.eigenvalues()(0) > 1e-10 * eig.eigenvalues()(2)))
        throw std::invalid_argument("ChLinkNodeSetFrame: the nodes are collinear");

    // All checks passed: set the coupling
    m_nodes = nodes;
    m_body = reference;
    m_weights = w_norm;
    m_r0 = r0;
    m_dc = RT * (centroid - m_body->GetPos());
    m_Jinv = J.inverse();

    std::vector<ChVariables*> vars;
    for (auto& node : m_nodes)
        vars.push_back(&node->Variables());
    vars.push_back(&m_body->Variables());
    for (int k = 0; k < 6; k++)
        m_constraints[k].SetVariables(vars);

    // SetVariables zeroes the Jacobians: refresh them
    LoadConstraintJacobians();
}

ChVector3d ChLinkNodeSetFrame::GetCentroid() const {
    ChVector3d centroid = VNULL;
    for (size_t i = 0; i < m_nodes.size(); i++)
        centroid += m_weights[i] * m_nodes[i]->GetPos();
    return centroid;
}

ChVector3d ChLinkNodeSetFrame::GetNodeForce(size_t i) const {
    // f_i = Cq_i^T * lambda = w_i * R * (force + (J^-1 * torque) x r_i)
    ChVector3d mu = m_Jinv * m_react_torque.eigen();
    return m_body->GetRotMat() * (m_weights[i] * (m_react_force + Vcross(mu, m_r0[i])));
}

ChFramed ChLinkNodeSetFrame::GetFrame1Abs() const {
    return ChFramed(GetCentroid(), m_body->GetRot());
}

ChFramed ChLinkNodeSetFrame::GetFrame2Abs() const {
    return ChFramed(m_body->TransformPointLocalToParent(m_dc), m_body->GetRot());
}

ChVectorN<double, 6> ChLinkNodeSetFrame::ComputeConstraintViolation() const {
    ChMatrix33d RT = m_body->GetRotMat().transpose();
    ChVector3d translation = RT * (GetCentroid() - m_body->GetPos()) - m_dc;
    ChVector3d moment = VNULL;
    for (size_t i = 0; i < m_nodes.size(); i++)
        moment += m_weights[i] * Vcross(m_r0[i], RT * (m_nodes[i]->GetPos() - m_body->GetPos()));
    ChVector3d rotation = m_Jinv * moment.eigen();

    ChVectorN<double, 6> res;
    res << translation.eigen(), rotation.eigen();
    return res;
}

void ChLinkNodeSetFrame::Update(double time, UpdateFlags update_flags) {
    // Inherit time changes of parent class
    ChPhysicsItem::Update(time, update_flags);
}

//// STATE BOOKKEEPING FUNCTIONS

void ChLinkNodeSetFrame::IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) {
    L.segment(off_L + 0, 3) = m_react_force.eigen();
    L.segment(off_L + 3, 3) = m_react_torque.eigen();
}

void ChLinkNodeSetFrame::IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) {
    m_react_force = L.segment(off_L + 0, 3);
    m_react_torque = L.segment(off_L + 3, 3);
}

void ChLinkNodeSetFrame::IntLoadResidual_CqL(const unsigned int off_L,    // offset in L multipliers
                                             ChVectorDynamic<>& R,        // result: the R residual, R += c*Cq'*L
                                             const ChVectorDynamic<>& L,  // the L vector
                                             const double c               // a scaling factor
) {
    if (!IsActive())
        return;

    for (int k = 0; k < 6; k++)
        m_constraints[k].AddJacobianTransposedTimesScalarInto(R, L(off_L + k) * c);
}

void ChLinkNodeSetFrame::IntLoadConstraint_C(const unsigned int off_L,  // offset in Qc residual
                                             ChVectorDynamic<>& Qc,     // result: the Qc residual, Qc += c*C
                                             const double c,            // a scaling factor
                                             const double c_vel,        // the scaling factor if the constraint is at speed level
                                             bool do_clamp,             // apply clamping to c*C?
                                             double recovery_clamp      // value for min/max clamping of c*C
) {
    if (!IsActive())
        return;

    ChVectorN<double, 6> cres = ComputeConstraintViolation() * c;
    for (int k = 0; k < 6; k++) {
        if (do_clamp)
            cres(k) = std::min(std::max(cres(k), -recovery_clamp), recovery_clamp);
        Qc(off_L + k) += cres(k);
    }
}

void ChLinkNodeSetFrame::IntToDescriptor(const unsigned int off_v,
                                         const ChStateDelta& v,
                                         const ChVectorDynamic<>& R,
                                         const unsigned int off_L,
                                         const ChVectorDynamic<>& L,
                                         const ChVectorDynamic<>& Qc) {
    if (!IsActive())
        return;

    for (int k = 0; k < 6; k++) {
        m_constraints[k].SetLagrangeMultiplier(L(off_L + k));
        m_constraints[k].SetRightHandSide(Qc(off_L + k));
    }
}

void ChLinkNodeSetFrame::IntFromDescriptor(const unsigned int off_v, ChStateDelta& v, const unsigned int off_L, ChVectorDynamic<>& L) {
    if (!IsActive())
        return;

    for (int k = 0; k < 6; k++)
        L(off_L + k) = m_constraints[k].GetLagrangeMultiplier();
}

// SOLVER INTERFACES

void ChLinkNodeSetFrame::InjectConstraints(ChSystemDescriptor& descriptor) {
    if (!IsActive())
        return;

    for (int k = 0; k < 6; k++)
        descriptor.InsertConstraint(&m_constraints[k]);
}

void ChLinkNodeSetFrame::ConstraintsBiReset() {
    for (int k = 0; k < 6; k++)
        m_constraints[k].SetRightHandSide(0.);
}

void ChLinkNodeSetFrame::ConstraintsBiLoad_C(double factor, double recovery_clamp, bool do_clamp) {
    if (!IsActive())
        return;

    ChVectorN<double, 6> res = ComputeConstraintViolation() * factor;
    for (int k = 0; k < 6; k++) {
        if (do_clamp)
            res(k) = std::min(std::max(res(k), -recovery_clamp), recovery_clamp);
        m_constraints[k].SetRightHandSide(m_constraints[k].GetRightHandSide() + res(k));
    }
}

void ChLinkNodeSetFrame::ConstraintsBiLoad_Ct(double factor) {
    // the constraints are scleronomic: nothing to do
}

void ChLinkNodeSetFrame::LoadConstraintJacobians() {
    if (m_nodes.empty())
        return;

    ChMatrix33d R = m_body->GetRotMat();
    ChMatrix33d RT = R.transpose();
    size_t n = m_nodes.size();

    // Translation rows: d/dt [R^T (sum w_i x_i - p)] = R^T (sum w_i v_i - v_p) + [rho_c]x * w_loc,
    // with rho_c = R^T (sum w_i x_i - p) and w_loc the angular velocity of the reference in its own frame
    ChStarMatrix33<> rho_c_tilde(RT * (GetCentroid() - m_body->GetPos()));

    // Rotation rows: d/dt [J^-1 sum w_i r_i x rho_i] = J^-1 sum w_i [r_i]x R^T (v_i - v_p) + J^-1 sum w_i [r_i]x [rho_i]x w_loc,
    // with rho_i = R^T (x_i - p)
    ChMatrix33d Jw;
    Jw.setZero();
    ChVector3d r_sum = VNULL;
    for (size_t i = 0; i < n; i++) {
        ChStarMatrix33<> r_tilde(m_r0[i]);
        ChStarMatrix33<> rho_tilde(RT * (m_nodes[i]->GetPos() - m_body->GetPos()));
        ChMatrix33d Jx_trans = m_weights[i] * RT;
        ChMatrix33d Jx_rot = m_Jinv * (m_weights[i] * r_tilde) * RT;
        Jw += m_weights[i] * r_tilde * rho_tilde;
        r_sum += m_weights[i] * m_r0[i];
        for (int k = 0; k < 3; k++) {
            m_constraints[k].Get_Cq_N(i).segment(0, 3) = Jx_trans.row(k);
            m_constraints[3 + k].Get_Cq_N(i).segment(0, 3) = Jx_rot.row(k);
        }
    }
    Jw = m_Jinv * Jw;

    ChMatrix33d Jp_trans = -RT;
    ChMatrix33d Jp_rot = -m_Jinv * ChStarMatrix33<>(r_sum) * RT;
    for (int k = 0; k < 3; k++) {
        m_constraints[k].Get_Cq_N(n).segment(0, 3) = Jp_trans.row(k);
        m_constraints[k].Get_Cq_N(n).segment(3, 3) = rho_c_tilde.row(k);
        m_constraints[3 + k].Get_Cq_N(n).segment(0, 3) = Jp_rot.row(k);
        m_constraints[3 + k].Get_Cq_N(n).segment(3, 3) = Jw.row(k);
    }
}

void ChLinkNodeSetFrame::ConstraintsFetch_react(double factor) {
    for (int k = 0; k < 3; k++) {
        m_react_force[k] = m_constraints[k].GetLagrangeMultiplier() * factor;
        m_react_torque[k] = m_constraints[3 + k].GetLagrangeMultiplier() * factor;
    }
}

// FILE I/O

void ChLinkNodeSetFrame::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChLinkNodeSetFrame>();

    // serialize parent class
    ChLinkBase::ArchiveOut(archive_out);

    // serialize all member data:
    archive_out << CHNVP(m_nodes, "nodes");
    archive_out << CHNVP(m_body, "reference");
    archive_out << CHNVP(m_weights, "weights");
    archive_out << CHNVP(m_r0, "node_offsets");
    archive_out << CHNVP(m_dc, "centroid_offset");
    archive_out << CHNVP(m_Jinv, "inertia_inv");
}

void ChLinkNodeSetFrame::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    /*int version =*/archive_in.VersionRead<ChLinkNodeSetFrame>();

    // deserialize parent class
    ChLinkBase::ArchiveIn(archive_in);

    // deserialize all member data:
    archive_in >> CHNVP(m_nodes, "nodes");
    archive_in >> CHNVP(m_body, "reference");
    archive_in >> CHNVP(m_weights, "weights");
    archive_in >> CHNVP(m_r0, "node_offsets");
    archive_in >> CHNVP(m_dc, "centroid_offset");
    archive_in >> CHNVP(m_Jinv, "inertia_inv");

    // Bind the constraints to the variables of the restored nodes and reference.
    // A reference that is a ChBody is restored; other ChBodyFrame types (e.g. ChNodeFEAxyzrot) are not registered in
    // the class factory and cannot be recreated from an archive.
    m_react_force = VNULL;
    m_react_torque = VNULL;
    if (!m_body || m_nodes.empty())
        return;
    std::vector<ChVariables*> vars;
    for (auto& node : m_nodes)
        vars.push_back(&node->Variables());
    vars.push_back(&m_body->Variables());
    for (int k = 0; k < 6; k++)
        m_constraints[k].SetVariables(vars);

    // SetVariables zeroes the Jacobians: refresh them
    LoadConstraintJacobians();
}

}  // end namespace fea
}  // end namespace chrono
