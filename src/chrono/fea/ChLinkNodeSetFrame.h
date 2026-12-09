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

#ifndef CHLINKNODESETFRAME_H
#define CHLINKNODESETFRAME_H

#include <vector>

#include "chrono/physics/ChBodyFrame.h"
#include "chrono/physics/ChLinkBase.h"
#include "chrono/solver/ChConstraintNgeneric.h"
#include "chrono/fea/ChNodeFEAxyz.h"

namespace chrono {
namespace fea {

/// @addtogroup fea_constraints
/// @{

/// Distributing coupling (of the RBE3 type) between a set of ChNodeFEAxyz nodes and a reference ChBodyFrame.
/// The reference follows the weighted mean motion of the nodes: its position is tied to the weighted centroid of the
/// nodes and its rotation to the weighted best-fit rotation of the node set. A force and torque applied to the
/// reference are thus distributed to the nodes as
///     f_i = w_i * (F + (J^-1 * M) x r_i),     J = sum w_i * (|r_i|^2 * I - r_i * r_i^T),
/// with w_i the normalized weights, r_i the node offsets from the weighted centroid, F the force and M the torque about
/// the centroid. Unlike a rigid coupling (ChLinkNodeFrame for each node), the coupling does not stiffen the node set:
/// its six scalar constraints involve the six degrees of freedom of the reference and leave the relative motion of
/// the nodes free.
/// The constraints, expressed in the frame R, p of the reference, are
///     R^T * (sum w_i x_i - p) - d_c = 0                           (translation)
///     J^-1 * sum w_i r_i x (R^T * (x_i - p)) = 0                 (rotation)
/// with d_c the initial offset of the centroid from the reference and r_i, J computed in the initial configuration.
/// The rotation constraint is the stationarity of the weighted least-squares fit of a rotation to the node positions.
/// Its multipliers are the torque about the centroid, those of the translation are the force, both transmitted to
/// the node set and expressed in the reference frame. The nodes must not be collinear.
class ChApi ChLinkNodeSetFrame : public ChLinkBase {
  public:
    ChLinkNodeSetFrame();
    ChLinkNodeSetFrame(const ChLinkNodeSetFrame& other);
    ~ChLinkNodeSetFrame() {}

    /// "Virtual" copy constructor (covariant return type).
    virtual ChLinkNodeSetFrame* Clone() const override { return new ChLinkNodeSetFrame(*this); }

    /// Get the number of scalar variables affected by constraints in this link.
    virtual unsigned int GetNumAffectedCoords() override { return 3 * (unsigned int)m_nodes.size() + 7; }

    /// Number of scalar constraints.
    virtual unsigned int GetNumConstraintsBilateral() override { return 6; }

    /// Initialize the coupling between the nodes and the reference frame, at their current positions.
    /// The weights are normalized; with an empty weight vector, all nodes have the same weight.
    /// Throws std::invalid_argument for fewer than three nodes, non-positive weights or collinear nodes.
    void Initialize(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes,  ///< coupled nodes
                    std::shared_ptr<ChBodyFrame> reference,                   ///< reference body or node
                    const std::vector<double>& weights = {}                   ///< node weights (optional)
    );

    /// Get the coupled nodes.
    const std::vector<std::shared_ptr<ChNodeFEAxyz>>& GetNodes() const { return m_nodes; }

    /// Get the normalized node weights.
    const std::vector<double>& GetWeights() const { return m_weights; }

    /// Get the reference body (frame).
    std::shared_ptr<ChBodyFrame> GetReferenceFrame() const { return m_body; }

    /// Get the current weighted centroid of the nodes, in absolute coordinates.
    ChVector3d GetCentroid() const;

    /// Get the force transmitted by the coupling to the node set, expressed in the reference frame.
    const ChVector3d& GetReactionForce() const { return m_react_force; }

    /// Get the torque about the centroid transmitted by the coupling to the node set, expressed in the reference frame.
    const ChVector3d& GetReactionTorque() const { return m_react_torque; }

    /// Get the force applied by the coupling to the i-th node, in absolute coordinates.
    ChVector3d GetNodeForce(size_t i) const;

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
    /// Compute the constraint violation: translation in the first three entries, rotation in the last three.
    ChVectorN<double, 6> ComputeConstraintViolation() const;

    std::vector<std::shared_ptr<ChNodeFEAxyz>> m_nodes;
    std::vector<double> m_weights;  ///< normalized weights
    std::vector<ChVector3d> m_r0;   ///< initial node offsets from the centroid, in the reference frame
    ChVector3d m_dc;                ///< initial centroid offset from the reference, in the reference frame
    ChMatrix33d m_Jinv;             ///< inverse of the weighted inertia of the offsets m_r0
    std::shared_ptr<ChBodyFrame> m_body;

    ChConstraintNgeneric m_constraints[6];

    ChVector3d m_react_force;
    ChVector3d m_react_torque;

    /// Get the link frame 1, at the centroid of the nodes, expressed in the absolute frame.
    virtual ChFramed GetFrame1Abs() const override;

    /// Get the link frame 2, on the reference, expressed in the absolute frame.
    virtual ChFramed GetFrame2Abs() const override;

    /// Get reaction force and torque on the node set, expressed in link frame 1.
    virtual ChWrenchd GetReaction1() const override { return {m_react_force, m_react_torque}; }

    /// Get reaction force and torque on the reference, expressed in link frame 2 (at the centroid offset).
    virtual ChWrenchd GetReaction2() const override { return {-m_react_force, -m_react_torque}; }
};

/// @} fea_constraints

}  // end namespace fea

CH_CLASS_VERSION(fea::ChLinkNodeSetFrame, 0)

}  // end namespace chrono

#endif
