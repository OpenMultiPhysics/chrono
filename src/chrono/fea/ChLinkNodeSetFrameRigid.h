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

#ifndef CHLINKNODESETFRAMERIGID_H
#define CHLINKNODESETFRAMERIGID_H

#include <vector>

#include "chrono/physics/ChBodyFrame.h"
#include "chrono/physics/ChLinkBase.h"
#include "chrono/solver/ChConstraintTwoGeneric.h"
#include "chrono/fea/ChNodeFEAxyz.h"
#include "chrono/fea/ChNodeFEAxyzrot.h"

namespace chrono {
namespace fea {

/// @addtogroup fea_constraints
/// @{

/// Rigid (kinematic) coupling, of the RBE2 type, between a set of FEA nodes and a reference ChBodyFrame.
/// The nodes follow the reference as if they were points of a rigid body attached to it: the position x_i of each node
/// is constrained to
///     R^T * (x_i - p) - d_i = 0,
/// with p, R the position and rotation of the reference and d_i the initial position of the node in the reference
/// frame. ChNodeFEAxyzrot nodes may also have their rotation q_i tied to the reference rotation q, by
///     2 * Im(q^* * q_i * q_i0^* * q_0) = 0,
/// with q_0, q_i0 the initial rotations, i.e. the small relative rotation of the node, expressed in the reference frame.
/// Each scalar constraint (x, y, z and, for ChNodeFEAxyzrot nodes, rx, ry, rz in the axes of the reference) can be
/// turned off; a free component leaves the node free to move along (or rotate about) that axis of the reference.
/// This is equivalent to a ChLinkNodeFrameGeneric (or a ChLinkMateGeneric) for each node, gathered in one item that
/// reports the total force and torque transmitted between the reference and the node set. Unlike the distributing
/// coupling ChLinkNodeSetFrame, it stiffens the node set, which moves as a rigid body.
/// The Lagrange multipliers are the forces (and torques) on the nodes, expressed in the reference frame.
class ChApi ChLinkNodeSetFrameRigid : public ChLinkBase {
  public:
    ChLinkNodeSetFrameRigid();
    ChLinkNodeSetFrameRigid(const ChLinkNodeSetFrameRigid& other);
    ~ChLinkNodeSetFrameRigid() {}

    /// "Virtual" copy constructor (covariant return type).
    virtual ChLinkNodeSetFrameRigid* Clone() const override { return new ChLinkNodeSetFrameRigid(*this); }

    /// Get the number of scalar variables affected by constraints in this link.
    virtual unsigned int GetNumAffectedCoords() override { return 3 * (unsigned int)m_nodes.size() + 7 * (unsigned int)m_nodes_rot.size() + 7; }

    /// Number of scalar constraints.
    virtual unsigned int GetNumConstraintsBilateral() override;

    /// Get the constraint violations: the constrained components of each node, in the node order of GetNumNodes.
    virtual ChVectorDynamic<> GetConstraintViolation() const override;

    /// Set which components of the motion of the nodes relative to the reference are constrained, in the axes of the
    /// reference frame. The rotational components apply to ChNodeFEAxyzrot nodes only. By default, all are constrained.
    /// Call this before the simulation starts, as it changes the number of constraints.
    /// Note that a ChNodeFEAxyzrot node has no rotational inertia of its own (elements supply it): a node held only by
    /// this link, with a rotational component left free, is undetermined about that axis and makes the system matrix
    /// singular, unless elements or other links act on its rotation.
    void SetConstrainedCoords(bool c_x, bool c_y, bool c_z, bool c_rx = true, bool c_ry = true, bool c_rz = true);

    bool IsConstrainedX() const { return m_c[0]; }
    bool IsConstrainedY() const { return m_c[1]; }
    bool IsConstrainedZ() const { return m_c[2]; }
    bool IsConstrainedRx() const { return m_c[3]; }
    bool IsConstrainedRy() const { return m_c[4]; }
    bool IsConstrainedRz() const { return m_c[5]; }

    /// Initialize the coupling between the nodes and the reference frame, at their current positions (and rotations).
    /// Throws std::invalid_argument if there are no nodes or no reference, or if the reference is one of the nodes.
    void Initialize(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes,         ///< nodes with position only
                    const std::vector<std::shared_ptr<ChNodeFEAxyzrot>>& nodes_rot,  ///< nodes with position and rotation
                    std::shared_ptr<ChBodyFrame> reference                           ///< reference body or node
    );

    /// Initialize the coupling between ChNodeFEAxyz nodes and the reference frame, at their current positions.
    void Initialize(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes, std::shared_ptr<ChBodyFrame> reference) { Initialize(nodes, {}, reference); }

    /// Get the coupled ChNodeFEAxyz nodes.
    const std::vector<std::shared_ptr<ChNodeFEAxyz>>& GetNodes() const { return m_nodes; }

    /// Get the coupled ChNodeFEAxyzrot nodes.
    const std::vector<std::shared_ptr<ChNodeFEAxyzrot>>& GetNodesRot() const { return m_nodes_rot; }

    /// Get the total number of coupled nodes.
    /// In the per-node accessors below, node i < GetNodes().size() is a ChNodeFEAxyz node, the next ones are the
    /// ChNodeFEAxyzrot nodes, in the order given at initialization.
    size_t GetNumNodes() const { return m_nodes.size() + m_nodes_rot.size(); }

    /// Get the reference body (frame).
    std::shared_ptr<ChBodyFrame> GetReferenceFrame() const { return m_body; }

    /// Get the position of the i-th node relative to the reference, in the reference frame, as set at initialization.
    const ChVector3d& GetNodeOffset(size_t i) const { return m_offsets[i]; }

    /// Get the total force transmitted by the coupling to the node set, expressed in the reference frame.
    ChVector3d GetReactionForce() const;

    /// Get the total torque transmitted by the coupling to the node set, about the origin of the reference and
    /// expressed in the reference frame.
    ChVector3d GetReactionTorque() const;

    /// Get the force applied by the coupling to the i-th node, in absolute coordinates.
    ChVector3d GetNodeForce(size_t i) const;

    /// Get the torque applied by the coupling to the i-th node, in absolute coordinates (zero for a ChNodeFEAxyz node).
    ChVector3d GetNodeTorque(size_t i) const;

    /// Update all auxiliary data of the coupling at given time.
    virtual void Update(double time, UpdateFlags update_flags) override;

    /// Method to allow serialization of transient data to archives.
    virtual void ArchiveOut(ChArchiveOut& archive_out) override;

    /// Method to allow deserialization of transient data from archives.
    /// The nodes and the reference are restored with the link; a reference other than a ChBody (e.g. a
    /// ChNodeFEAxyzrot) is not registered in the class factory and cannot be recreated.
    virtual void ArchiveIn(ChArchiveIn& archive_in) override;

    // Override/implement interfaces for global state vectors, see ChPhysicsItem for comments.

    virtual void IntStateGatherReactions(const unsigned int off_L, ChVectorDynamic<>& L) override;
    virtual void IntStateScatterReactions(const unsigned int off_L, const ChVectorDynamic<>& L) override;
    virtual void IntLoadResidual_CqL(const unsigned int off_L, ChVectorDynamic<>& R, const ChVectorDynamic<>& L, const double c) override;
    virtual void IntLoadConstraint_C(const unsigned int off, ChVectorDynamic<>& Qc, const double c, const double c_vel, bool do_clamp, double recovery_clamp) override;
    virtual void IntToDescriptor(const unsigned int off_v,
                                 const ChStateDelta& v,
                                 const ChVectorDynamic<>& R,
                                 const unsigned int off_L,
                                 const ChVectorDynamic<>& L,
                                 const ChVectorDynamic<>& Qc) override;
    virtual void IntFromDescriptor(const unsigned int off_v, ChStateDelta& v, const unsigned int off_L, ChVectorDynamic<>& L) override;

    // Override/implement system functions of ChPhysicsItem
    // (to assemble/manage data for system solver)

    virtual void InjectConstraints(ChSystemDescriptor& descriptor) override;
    virtual void ConstraintsBiReset() override;
    virtual void ConstraintsBiLoad_C(double factor = 1, double recovery_clamp = 0.1, bool do_clamp = false) override;
    virtual void ConstraintsBiLoad_Ct(double factor = 1) override;
    virtual void LoadConstraintJacobians() override;
    virtual void ConstraintsFetch_react(double factor = 1) override;

  private:
    /// Number of constraint components of the i-th node: 3 for a ChNodeFEAxyz node, 6 for a ChNodeFEAxyzrot node.
    int GetNumComponents(size_t i) const { return i < m_nodes.size() ? 3 : 6; }

    /// Get the absolute position of the i-th node.
    ChVector3d GetNodePos(size_t i) const;

    /// Get the rotation of the i-th node (a ChNodeFEAxyzrot node) relative to its initial rotation relative to the
    /// reference, as the quaternion q^* * q_i * q_i0^* * q_0.
    ChQuaterniond GetNodeRelRot(size_t i) const;

    /// Compute the violation of the six constraint components of the i-th node (the last three for ChNodeFEAxyzrot
    /// nodes only).
    ChVectorN<double, 6> ComputeConstraintViolation(size_t i) const;

    std::vector<std::shared_ptr<ChNodeFEAxyz>> m_nodes;
    std::vector<std::shared_ptr<ChNodeFEAxyzrot>> m_nodes_rot;
    std::shared_ptr<ChBodyFrame> m_body;

    bool m_c[6];                            ///< constrained components x, y, z, rx, ry, rz
    std::vector<ChVector3d> m_offsets;      ///< initial node positions d_i, in the reference frame
    std::vector<ChQuaterniond> m_rot_offs;  ///< q_i0^* * q_0 for the ChNodeFEAxyzrot nodes

    std::vector<ChConstraintTwoGeneric> m_constraints;  ///< six per node (component k of node i at 6 * i + k)
    std::vector<double> m_react;                        ///< Lagrange multipliers, zero for free components (same layout)

    /// Get the link frame 1, at the reference, expressed in the absolute frame.
    virtual ChFramed GetFrame1Abs() const override;

    /// Get the link frame 2, at the reference, expressed in the absolute frame.
    virtual ChFramed GetFrame2Abs() const override;

    /// Get reaction force and torque on the node set, expressed in link frame 1.
    virtual ChWrenchd GetReaction1() const override { return {GetReactionForce(), GetReactionTorque()}; }

    /// Get reaction force and torque on the reference, expressed in link frame 2.
    virtual ChWrenchd GetReaction2() const override { return {-GetReactionForce(), -GetReactionTorque()}; }
};

/// @} fea_constraints

}  // end namespace fea

CH_CLASS_VERSION(fea::ChLinkNodeSetFrameRigid, 0)

}  // end namespace chrono

#endif
