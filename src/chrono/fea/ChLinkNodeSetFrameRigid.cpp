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

#include "chrono/fea/ChLinkNodeSetFrameRigid.h"

namespace chrono {
namespace fea {

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChLinkNodeSetFrameRigid)

ChLinkNodeSetFrameRigid::ChLinkNodeSetFrameRigid() {
    for (int k = 0; k < 6; k++)
        m_c[k] = true;
}

ChLinkNodeSetFrameRigid::ChLinkNodeSetFrameRigid(const ChLinkNodeSetFrameRigid& other) : ChLinkBase(other) {
    m_nodes = other.m_nodes;
    m_nodes_rot = other.m_nodes_rot;
    m_body = other.m_body;
    for (int k = 0; k < 6; k++)
        m_c[k] = other.m_c[k];
    m_offsets = other.m_offsets;
    m_rot_offs = other.m_rot_offs;
    m_constraints = other.m_constraints;
    m_react = other.m_react;
}

void ChLinkNodeSetFrameRigid::SetConstrainedCoords(bool c_x, bool c_y, bool c_z, bool c_rx, bool c_ry, bool c_rz) {
    m_c[0] = c_x;
    m_c[1] = c_y;
    m_c[2] = c_z;
    m_c[3] = c_rx;
    m_c[4] = c_ry;
    m_c[5] = c_rz;
    std::fill(m_react.begin(), m_react.end(), 0.0);
}

void ChLinkNodeSetFrameRigid::Initialize(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes,
                                         const std::vector<std::shared_ptr<ChNodeFEAxyzrot>>& nodes_rot,
                                         std::shared_ptr<ChBodyFrame> reference) {
    if (!reference)
        throw std::invalid_argument("ChLinkNodeSetFrameRigid: no reference frame");
    if (nodes.empty() && nodes_rot.empty())
        throw std::invalid_argument("ChLinkNodeSetFrameRigid: no nodes");
    for (const auto& node : nodes) {
        if (!node)
            throw std::invalid_argument("ChLinkNodeSetFrameRigid: null node");
    }
    for (const auto& node : nodes_rot) {
        if (!node)
            throw std::invalid_argument("ChLinkNodeSetFrameRigid: null node");
        if (static_cast<ChBodyFrame*>(node.get()) == reference.get())
            throw std::invalid_argument("ChLinkNodeSetFrameRigid: the reference is one of the nodes");
    }

    m_nodes = nodes;
    m_nodes_rot = nodes_rot;
    m_body = reference;

    size_t n = GetNumNodes();
    m_offsets.resize(n);
    for (size_t i = 0; i < n; i++)
        m_offsets[i] = m_body->TransformPointParentToLocal(GetNodePos(i));
    m_rot_offs.resize(m_nodes_rot.size());
    for (size_t j = 0; j < m_nodes_rot.size(); j++)
        m_rot_offs[j] = m_nodes_rot[j]->GetRot().GetConjugate() * m_body->GetRot();

    m_constraints.clear();
    m_constraints.resize(6 * n);
    m_react.assign(6 * n, 0.0);
    for (size_t i = 0; i < n; i++) {
        ChVariables* vars = i < m_nodes.size() ? &m_nodes[i]->Variables() : &m_nodes_rot[i - m_nodes.size()]->Variables();
        for (int k = 0; k < GetNumComponents(i); k++)
            m_constraints[6 * i + k].SetVariables(vars, &m_body->Variables());
    }

    // SetVariables zeroes the Jacobians: refresh them
    LoadConstraintJacobians();
}

unsigned int ChLinkNodeSetFrameRigid::GetNumConstraintsBilateral() {
    unsigned int nt = (unsigned int)m_c[0] + (unsigned int)m_c[1] + (unsigned int)m_c[2];
    unsigned int nr = (unsigned int)m_c[3] + (unsigned int)m_c[4] + (unsigned int)m_c[5];
    return nt * (unsigned int)m_nodes.size() + (nt + nr) * (unsigned int)m_nodes_rot.size();
}

ChVector3d ChLinkNodeSetFrameRigid::GetNodePos(size_t i) const {
    return i < m_nodes.size() ? m_nodes[i]->GetPos() : m_nodes_rot[i - m_nodes.size()]->GetPos();
}

ChQuaterniond ChLinkNodeSetFrameRigid::GetNodeRelRot(size_t i) const {
    size_t j = i - m_nodes.size();
    return m_body->GetRot().GetConjugate() * m_nodes_rot[j]->GetRot() * m_rot_offs[j];
}

ChVectorN<double, 6> ChLinkNodeSetFrameRigid::ComputeConstraintViolation(size_t i) const {
    ChVectorN<double, 6> res;
    res.setZero();
    res.segment(0, 3) = (m_body->TransformPointParentToLocal(GetNodePos(i)) - m_offsets[i]).eigen();
    if (GetNumComponents(i) == 6)
        res.segment(3, 3) = 2.0 * GetNodeRelRot(i).GetVector().eigen();
    return res;
}

ChVectorDynamic<> ChLinkNodeSetFrameRigid::GetConstraintViolation() const {
    std::vector<double> res;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        ChVectorN<double, 6> violation = ComputeConstraintViolation(i);
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k])
                res.push_back(violation(k));
        }
    }
    ChVectorDynamic<> C((int)res.size());
    for (size_t j = 0; j < res.size(); j++)
        C((int)j) = res[j];
    return C;
}

ChVector3d ChLinkNodeSetFrameRigid::GetReactionForce() const {
    ChVector3d force = VNULL;
    for (size_t i = 0; i < GetNumNodes(); i++)
        force += ChVector3d(m_react[6 * i + 0], m_react[6 * i + 1], m_react[6 * i + 2]);
    return force;
}

ChVector3d ChLinkNodeSetFrameRigid::GetReactionTorque() const {
    // Torque about the reference origin, in the reference frame: sum rho_i x f_i + G_i^T * m_i,
    // with rho_i = R^T (x_i - p), f_i and m_i the multipliers of the translation and rotation constraints of the node
    // and G_i = s I - [v]x for the relative rotation (s, v) of the node (see LoadConstraintJacobians).
    ChVector3d torque = VNULL;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        ChVector3d rho = m_body->TransformPointParentToLocal(GetNodePos(i));
        torque += Vcross(rho, ChVector3d(m_react[6 * i + 0], m_react[6 * i + 1], m_react[6 * i + 2]));
        if (GetNumComponents(i) == 6) {
            ChQuaterniond qr = GetNodeRelRot(i);
            ChMatrix33d G = ChMatrix33d(qr.e0()) - ChStarMatrix33<>(qr.GetVector());
            torque += ChVector3d(G.transpose() * ChVector3d(m_react[6 * i + 3], m_react[6 * i + 4], m_react[6 * i + 5]).eigen());
        }
    }
    return torque;
}

ChVector3d ChLinkNodeSetFrameRigid::GetNodeForce(size_t i) const {
    // f_i = Cq_i^T * lambda = R * lambda
    return m_body->GetRotMat() * ChVector3d(m_react[6 * i + 0], m_react[6 * i + 1], m_react[6 * i + 2]);
}

ChVector3d ChLinkNodeSetFrameRigid::GetNodeTorque(size_t i) const {
    if (GetNumComponents(i) < 6)
        return VNULL;
    ChQuaterniond qr = GetNodeRelRot(i);
    ChMatrix33d G = ChMatrix33d(qr.e0()) - ChStarMatrix33<>(qr.GetVector());
    ChVector3d torque = G.transpose() * ChVector3d(m_react[6 * i + 3], m_react[6 * i + 4], m_react[6 * i + 5]).eigen();
    return m_body->GetRotMat() * torque;
}

ChFramed ChLinkNodeSetFrameRigid::GetFrame1Abs() const {
    return ChFramed(m_body->GetPos(), m_body->GetRot());
}

ChFramed ChLinkNodeSetFrameRigid::GetFrame2Abs() const {
    return ChFramed(m_body->GetPos(), m_body->GetRot());
}

void ChLinkNodeSetFrameRigid::Update(double time, UpdateFlags update_flags) {
    // Inherit time changes of parent class
    ChPhysicsItem::Update(time, update_flags);
}

//// STATE BOOKKEEPING FUNCTIONS

void ChLinkNodeSetFrameRigid::IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) {
    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k])
                L(off_L + cnt++) = m_react[6 * i + k];
        }
    }
}

void ChLinkNodeSetFrameRigid::IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) {
    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++)
            m_react[6 * i + k] = m_c[k] ? L(off_L + cnt++) : 0.0;
    }
}

void ChLinkNodeSetFrameRigid::IntLoadResidual_CqL(const unsigned int off_L,    // offset in L multipliers
                                                  ChVectorDynamic<>& R,        // result: the R residual, R += c*Cq'*L
                                                  const ChVectorDynamic<>& L,  // the L vector
                                                  const double c               // a scaling factor
) {
    if (!IsActive())
        return;

    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k]) {
                m_constraints[6 * i + k].AddJacobianTransposedTimesScalarInto(R, L(off_L + cnt) * c);
                cnt++;
            }
        }
    }
}

void ChLinkNodeSetFrameRigid::IntLoadConstraint_C(const unsigned int off_L,  // offset in Qc residual
                                                  ChVectorDynamic<>& Qc,     // result: the Qc residual, Qc += c*C
                                                  const double c,            // a scaling factor
                                                  const double c_vel,        // the scaling factor if the constraint is at speed level
                                                  bool do_clamp,             // apply clamping to c*C?
                                                  double recovery_clamp      // value for min/max clamping of c*C
) {
    if (!IsActive())
        return;

    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        ChVectorN<double, 6> cres = ComputeConstraintViolation(i) * c;
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k]) {
                if (do_clamp)
                    cres(k) = std::min(std::max(cres(k), -recovery_clamp), recovery_clamp);
                Qc(off_L + cnt) += cres(k);
                cnt++;
            }
        }
    }
}

void ChLinkNodeSetFrameRigid::IntToDescriptor(const unsigned int off_v,
                                              const ChStateDelta& v,
                                              const ChVectorDynamic<>& R,
                                              const unsigned int off_L,
                                              const ChVectorDynamic<>& L,
                                              const ChVectorDynamic<>& Qc) {
    if (!IsActive())
        return;

    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k]) {
                m_constraints[6 * i + k].SetLagrangeMultiplier(L(off_L + cnt));
                m_constraints[6 * i + k].SetRightHandSide(Qc(off_L + cnt));
                cnt++;
            }
        }
    }
}

void ChLinkNodeSetFrameRigid::IntFromDescriptor(const unsigned int off_v, ChStateDelta& v, const unsigned int off_L, ChVectorDynamic<>& L) {
    if (!IsActive())
        return;

    unsigned int cnt = 0;
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k])
                L(off_L + cnt++) = m_constraints[6 * i + k].GetLagrangeMultiplier();
        }
    }
}

// SOLVER INTERFACES

void ChLinkNodeSetFrameRigid::InjectConstraints(ChSystemDescriptor& descriptor) {
    if (!IsActive())
        return;

    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (m_c[k])
                descriptor.InsertConstraint(&m_constraints[6 * i + k]);
        }
    }
}

void ChLinkNodeSetFrameRigid::ConstraintsBiReset() {
    for (auto& constraint : m_constraints)
        constraint.SetRightHandSide(0.);
}

void ChLinkNodeSetFrameRigid::ConstraintsBiLoad_C(double factor, double recovery_clamp, bool do_clamp) {
    if (!IsActive())
        return;

    for (size_t i = 0; i < GetNumNodes(); i++) {
        ChVectorN<double, 6> res = ComputeConstraintViolation(i) * factor;
        for (int k = 0; k < GetNumComponents(i); k++) {
            if (do_clamp)
                res(k) = std::min(std::max(res(k), -recovery_clamp), recovery_clamp);
            m_constraints[6 * i + k].SetRightHandSide(m_constraints[6 * i + k].GetRightHandSide() + res(k));
        }
    }
}

void ChLinkNodeSetFrameRigid::ConstraintsBiLoad_Ct(double factor) {
    // the constraints are scleronomic: nothing to do
}

void ChLinkNodeSetFrameRigid::LoadConstraintJacobians() {
    if (!m_body)
        return;

    ChMatrix33d RT = m_body->GetRotMat().transpose();

    for (size_t i = 0; i < GetNumNodes(); i++) {
        ChConstraintTwoGeneric* constraints = &m_constraints[6 * i];

        // Translation: d/dt [R^T (x_i - p)] = R^T (v_i - v_p) + [rho_i]x * w_loc,
        // with rho_i = R^T (x_i - p) and w_loc the angular velocity of the reference in its own frame
        ChStarMatrix33<> rho_tilde(RT * (GetNodePos(i) - m_body->GetPos()));
        for (int k = 0; k < 3; k++) {
            constraints[k].Get_Cq_a().segment(0, 3) = RT.row(k);
            constraints[k].Get_Cq_b().segment(0, 3) = -RT.row(k);
            constraints[k].Get_Cq_b().segment(3, 3) = rho_tilde.row(k);
        }

        if (GetNumComponents(i) < 6)
            continue;

        // Rotation: with q_r = (s, v) = q^* q_i q_i0^* q_0, d/dt [2 v] = G (R^T R_i w_i - w_loc), G = s I - [v]x,
        // with w_i the angular velocity of the node in its own frame
        ChQuaterniond qr = GetNodeRelRot(i);
        ChMatrix33d G = ChMatrix33d(qr.e0()) - ChStarMatrix33<>(qr.GetVector());
        ChMatrix33d Jw_node = G * RT * m_nodes_rot[i - m_nodes.size()]->GetRotMat();
        for (int k = 0; k < 3; k++) {
            constraints[3 + k].Get_Cq_a().segment(3, 3) = Jw_node.row(k);
            constraints[3 + k].Get_Cq_b().segment(3, 3) = -G.row(k);
        }
    }
}

void ChLinkNodeSetFrameRigid::ConstraintsFetch_react(double factor) {
    for (size_t i = 0; i < GetNumNodes(); i++) {
        for (int k = 0; k < GetNumComponents(i); k++)
            m_react[6 * i + k] = m_c[k] ? m_constraints[6 * i + k].GetLagrangeMultiplier() * factor : 0.0;
    }
}

// FILE I/O

void ChLinkNodeSetFrameRigid::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChLinkNodeSetFrameRigid>();

    // serialize parent class
    ChLinkBase::ArchiveOut(archive_out);

    // serialize all member data:
    archive_out << CHNVP(m_c[0], "c_x");
    archive_out << CHNVP(m_c[1], "c_y");
    archive_out << CHNVP(m_c[2], "c_z");
    archive_out << CHNVP(m_c[3], "c_rx");
    archive_out << CHNVP(m_c[4], "c_ry");
    archive_out << CHNVP(m_c[5], "c_rz");
    archive_out << CHNVP(m_nodes, "nodes");
    archive_out << CHNVP(m_nodes_rot, "nodes_rot");
    archive_out << CHNVP(m_body, "reference");
    archive_out << CHNVP(m_offsets, "node_offsets");
    archive_out << CHNVP(m_rot_offs, "node_rot_offsets");
}

void ChLinkNodeSetFrameRigid::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    /*int version =*/archive_in.VersionRead<ChLinkNodeSetFrameRigid>();

    // deserialize parent class
    ChLinkBase::ArchiveIn(archive_in);

    // deserialize all member data:
    archive_in >> CHNVP(m_c[0], "c_x");
    archive_in >> CHNVP(m_c[1], "c_y");
    archive_in >> CHNVP(m_c[2], "c_z");
    archive_in >> CHNVP(m_c[3], "c_rx");
    archive_in >> CHNVP(m_c[4], "c_ry");
    archive_in >> CHNVP(m_c[5], "c_rz");
    archive_in >> CHNVP(m_nodes, "nodes");
    archive_in >> CHNVP(m_nodes_rot, "nodes_rot");
    archive_in >> CHNVP(m_body, "reference");
    archive_in >> CHNVP(m_offsets, "node_offsets");
    archive_in >> CHNVP(m_rot_offs, "node_rot_offsets");

    // Bind the constraints to the variables of the restored nodes and reference.
    // A reference that is a ChBody is restored; other ChBodyFrame types (e.g. ChNodeFEAxyzrot) are not registered in
    // the class factory and cannot be recreated from an archive.
    size_t n = GetNumNodes();
    m_constraints.clear();
    m_constraints.resize(6 * n);
    m_react.assign(6 * n, 0.0);
    if (!m_body)
        return;
    for (size_t i = 0; i < n; i++) {
        ChVariables* vars = i < m_nodes.size() ? &m_nodes[i]->Variables() : &m_nodes_rot[i - m_nodes.size()]->Variables();
        for (int k = 0; k < GetNumComponents(i); k++)
            m_constraints[6 * i + k].SetVariables(vars, &m_body->Variables());
    }

    // SetVariables zeroes the Jacobians: refresh them
    LoadConstraintJacobians();
}

}  // end namespace fea
}  // end namespace chrono
