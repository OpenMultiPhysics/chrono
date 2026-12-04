// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: Radu Serban, Alessandro Tasora
// =============================================================================
//
// Smooth (penalty-based) contact between two generic contactable objects.
//
// =============================================================================

#ifndef CH_CONTACT_SMC_H
#define CH_CONTACT_SMC_H

#include <cmath>
#include <algorithm>
#include <limits>

#include "chrono/collision/ChCollisionModel.h"
#include "chrono/core/ChFrame.h"
#include "chrono/core/ChMatrix.h"
#include "chrono/solver/ChKRMBlock.h"
#include "chrono/solver/ChSystemDescriptor.h"
#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChContact.h"
#include "chrono/physics/ChContactMaterialSMC.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/timestepper/ChState.h"

namespace chrono {

/// Default implementation of the SMC normal and tangential force calculation.
class ChApi ChDefaultContactForceTorqueSMC : public ChSystemSMC::ChContactForceTorqueSMC {
  public:
    /// Default SMC force calculation algorithm.
    /// This implementation depends on various settings specified at the ChSystemSMC level (such as normal force model,
    /// tangential force model, use of material physical properties, etc).
    /// If the composite material has non-zero rolling or spinning friction coefficients, a torque opposing the relative
    /// rolling angular velocity (in the contact plane) and spinning angular velocity (about the contact normal) of the
    /// two objects is also returned, with magnitude mu_r * |Fn| and mu_s * |Fn|, respectively. As in the NSC formulation,
    /// these coefficients have units of length. The torques decrease linearly to zero below the angular velocity
    /// v / eff_radius, with v the slip velocity threshold. The angular velocity is taken into account for contactables
    /// that are moving frames (e.g., bodies); others are treated as non-rotating.
    virtual ChWrenchd CalculateForceTorque(
        const ChSystemSMC& sys,                    ///< containing system
        const ChVector3d& normal_dir,              ///< normal contact direction (expressed in global frame)
        const ChVector3d& p1,                      ///< most penetrated point on obj1 (expressed in global frame)
        const ChVector3d& p2,                      ///< most penetrated point on obj2 (expressed in global frame)
        const ChVector3d& vel1,                    ///< velocity of contact point on obj1 (expressed in global frame)
        const ChVector3d& vel2,                    ///< velocity of contact point on obj2 (expressed in global frame)
        const ChContactMaterialCompositeSMC& mat,  ///< composite material for contact pair
        double delta,                              ///< overlap in normal direction
        double eff_radius,                         ///< effective radius of curvature at contact
        double mass1,                              ///< mass of obj1
        double mass2,                              ///< mass of obj2
        ChContactable* objA,                       ///< pointer to contactable obj1
        ChContactable* objB                        ///< pointer to contactable obj2
    ) const override;
};

// -----------------------------------------------------------------------------

/// Class for smooth (penalty-based) contact between two generic contactable objects.
class ChApi ChContactSMC : public ChContact {
  public:
    ChContactSMC();

    ChContactSMC(ChContactContainer* contact_container,    ///< contact container
                 ChContactable* obj_A,                     ///< contactable object A
                 ChContactable* obj_B,                     ///< contactable object B
                 const ChCollisionInfo& cinfo,             ///< data for the collision pair
                 const ChContactMaterialCompositeSMC& mat  ///< composite material
    );

    ~ChContactSMC() { delete m_Jac; }

    /// Get the contact force, if computed, in contact coordinate system
    virtual ChVector3d GetContactForce() const override { return this->contact_plane.transpose() * m_force; }

    /// Get the contact torque, if computed, in contact coordinate system
    virtual ChVector3d GetContactTorque() const override { return this->contact_plane.transpose() * m_torque; }

    /// Get the contact penetration (positive if there is overlap).
    double GetContactPenetration() const { return -this->norm_dist; }

    /// Get the contact force, expressed in the absolute frame
    ChVector3d GetContactForceAbs() const { return m_force; }

    /// Get the contact torque, expressed in the absolute frame
    ChVector3d GetContactTorqueAbs() const { return m_torque; }

    /// Access the proxy to the Jacobian.
    const ChKRMBlock* GetJacobianKRM() const { return m_Jac ? &(m_Jac->m_KRM) : NULL; }
    const ChMatrixDynamic<double>* GetJacobianK() const { return m_Jac ? &(m_Jac->m_K) : NULL; }
    const ChMatrixDynamic<double>* GetJacobianR() const { return m_Jac ? &(m_Jac->m_R) : NULL; }

    /// Reinitialize this contact for reuse.
    void Reset(ChContactable* obj_A,                     ///< contactable object A
               ChContactable* obj_B,                     ///< contactable object B
               const ChCollisionInfo& cinfo,             ///< data for the collision pair
               const ChContactMaterialCompositeSMC& mat  ///< composite material
    );

    /// Calculate contact force, and maybe torque too, expressed in absolute coordinates.
    ChWrenchd CalculateForceTorque(
        double delta,                             ///< overlap in normal direction
        const ChVector3d& normal_dir,             ///< normal contact direction (expressed in global frame)
        const ChVector3d& vel1,                   ///< velocity of contact point on objA (expressed in global frame)
        const ChVector3d& vel2,                   ///< velocity of contact point on objB (expressed in global frame)
        const ChContactMaterialCompositeSMC& mat  ///< composite material for contact pair
    );

    /// Compute all forces in a contiguous array.
    /// Used in finite-difference Jacobian approximation. The contact force is evaluated with the given states, keeping
    /// the contact normal, and mapped to generalized forces at the contact points in the current configuration.
    void CalculateQ(const ChState& stateA_x,                   ///< state positions for objA
                    const ChStateDelta& stateA_w,              ///< state velocities for objA
                    const ChState& stateB_x,                   ///< state positions for objB
                    const ChStateDelta& stateB_w,              ///< state velocities for objB
                    const ChContactMaterialCompositeSMC& mat,  ///< composite material for contact pair
                    ChVectorDynamic<>& Q                       ///< output generalized forces
    );

    /// Create the Jacobian matrices.
    /// These matrices are created/resized as needed.
    void CreateJacobians();

    /// Calculate Jacobian of generalized contact forces.
    void CalculateJacobians(const ChContactMaterialCompositeSMC& mat);

    /// Apply contact forces to the two objects.
    /// (new version, for interfacing to ChTimestepper and ChIntegrable)
    /// With stiff contact, HHT or Newmark, the force is evaluated in the current state of the objects (consistently with
    /// its Jacobian for stiff contact); otherwise the force computed at the beginning of the step is applied.
    virtual void ContIntLoadResidual_F(ChVectorDynamic<>& R, const double c) override;

    /// Inject Jacobian blocks into the system descriptor.
    /// Tell to a system descriptor that there are item(s) of type ChKRMBlock in this object
    /// (for further passing it to a solver)
    virtual void ContInjectKRMmatrices(ChSystemDescriptor& mdescriptor) override;

    /// Compute Jacobian of contact forces.
    virtual void ContKRMmatricesLoad(double Kfactor, double Rfactor) override;

  private:
    /// Compute all forces in a contiguous array, mapped to generalized forces in the configuration given by the current
    /// state positions stateA_x0 and stateB_x0.
    void CalculateQ(const ChState& stateA_x,                   ///< state positions for objA
                    const ChStateDelta& stateA_w,              ///< state velocities for objA
                    const ChState& stateB_x,                   ///< state positions for objB
                    const ChStateDelta& stateB_w,              ///< state velocities for objB
                    const ChState& stateA_x0,                  ///< current state positions for objA
                    const ChState& stateB_x0,                  ///< current state positions for objB
                    const ChContactMaterialCompositeSMC& mat,  ///< composite material for contact pair
                    ChVectorDynamic<>& Q                       ///< output generalized forces
    );

    struct ChContactJacobian {
        ChKRMBlock m_KRM;             ///< sum of scaled K and R, with pointers to sparse variables
        ChMatrixDynamic<double> m_K;  ///< K = dQ/dx
        ChMatrixDynamic<double> m_R;  ///< R = dQ/dv
    };

    /// Calculate the contact force and torque in the current state of the two objects, with the contact normal held
    /// fixed. The penetration is updated with the displacement of the contact points along the normal, to first order
    /// in the change of state; in the state in which the contact was created, this is the force of Reset.
    /// Also return the points (expressed in global frame) at which the force is applied in the current state.
    ChWrenchd CalculateForceTorqueCurrentState(ChVector3d& p1_app, ChVector3d& p2_app);

    ChContactMaterialCompositeSMC m_mat;  ///< composite material for contact pair
    ChVector3d m_p1_loc;                  ///< contact point on objA, in local coordinates (see GetContactPoint)
    ChVector3d m_p2_loc;                  ///< contact point on objB, in local coordinates (see GetContactPoint)
    ChState m_stateA_x_ref;               ///< state positions of objA when the contact was created
    ChState m_stateB_x_ref;               ///< state positions of objB when the contact was created
    ChState m_stateA_x;                   ///< work buffer for the current state positions of objA
    ChState m_stateB_x;                   ///< work buffer for the current state positions of objB
    ChVector3d m_force;                   ///< contact force on objB, at the beginning of the step
    ChVector3d m_torque;                  ///< contact torque on objB, at the beginning of the step
    ChContactJacobian* m_Jac;             ///< contact Jacobian data
};

}  // end namespace chrono

#endif
