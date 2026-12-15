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

#include <algorithm>

#include "chrono/core/ChFrameMoving.h"
#include "chrono/physics/ChContactSMC.h"

namespace chrono {

// Damping ratio zeta of a linear spring-dashpot contact, m * x'' + c * x' + k * x = 0 with c = 2 * zeta * sqrt(m * k),
// that results in the coefficient of restitution cr when the contact force k * x + c * x' is not allowed to become
// attractive, so that the objects separate as soon as this force vanishes (Schwager and Poschel, 2007):
//     -ln(cr) = 2 * theta * cot(theta),  zeta = cos(theta),   for cr >= exp(-2),
//     -ln(cr) = 2 * tau * coth(tau),     zeta = cosh(tau),    for cr <  exp(-2).
// The relation ln(cr) = -pi * zeta / sqrt(1 - zeta^2), valid if the force may become attractive, underestimates the
// damping and yields a larger restitution coefficient (e.g., 0.32 instead of 0.2), and no value below exp(-2).
// The Hertzian contact with the damping coefficient 2 * sqrt(5/6) * zeta * sqrt(Sn * m) maps exactly onto the same
// linear oscillator (with u = delta^(5/4) and the time scaled by delta^(1/4)), so the same relation applies to it.
// The equation G(q) = -ln(cr), with G(q) = 2 * sqrt(q) * cot(sqrt(q)) and q = theta^2 = -tau^2, is solved with Newton
// iterations. G is concave and decreasing, and the starting value obtained from the relation without clamping,
// -ln(cr) = pi * cot(theta), is not smaller than the solution, so the iteration converges monotonically.
static double ContactDampingRatio(double cr) {
    if (cr >= 1)
        return 0;
    // Vanishing restitution coefficients require unbounded damping (zeta ~ 1 / (2 * sqrt(cr))), so limit cr as in the
    // Flores model. Note that a strongly overdamped contact approaches its static equilibrium slowly.
    double L = -std::log(std::max(cr, 0.01));
    double q = std::atan(CH_PI / L);
    q *= q;
    for (int i = 0; i < 50; i++) {
        double G, dG;
        if (q > 1e-6) {
            double x = std::sqrt(q);
            double cot = 1 / std::tan(x);
            G = 2 * x * cot;
            dG = (cot - x * (1 + cot * cot)) / x;
        } else if (q < -1e-6) {
            double x = std::sqrt(-q);
            double coth = 1 / std::tanh(x);
            G = 2 * x * coth;
            dG = -(coth - x * (coth * coth - 1)) / x;
        } else {
            G = 2 - 2 * q / 3;
            dG = -2.0 / 3 - 4 * q / 45;
        }
        double dq = (G - L) / dG;
        q -= dq;
        if (std::abs(dq) < 1e-12 * (1 + std::abs(q)))
            break;
    }
    return q >= 0 ? std::cos(std::sqrt(q)) : std::cosh(std::sqrt(-q));
}

// Angular velocity (expressed in global frame) of a contactable object.
// Contactables that are not moving frames (e.g., FEA contact surfaces and nodes) are treated as non-rotating.
static ChVector3d ContactableAngVel(ChContactable* obj) {
    if (auto frame = dynamic_cast<ChFrameMoving<double>*>(obj))
        return frame->GetAngVelParent();
    return VNULL;
}

// Local coordinates of a point of a contactable object, as interpreted by GetContactPoint and GetContactPointSpeed for
// a given state. For a moving frame (e.g., a body), these are coordinates in the frame itself, which differs from the
// frame of the collision model for a body with an auxiliary reference frame.
static ChVector3d ContactableLocalPoint(ChContactable* obj, const ChVector3d& abs_point) {
    if (auto frame = dynamic_cast<ChFrameMoving<double>*>(obj))
        return frame->TransformPointParentToLocal(abs_point);
    return obj->GetCollisionModelFrame().TransformPointParentToLocal(abs_point);
}

static ChVector3d ContactableLocalPoint(ChContactable* obj, const ChVector3d& abs_point, const ChState& state_x) {
    if (dynamic_cast<ChFrameMoving<double>*>(obj)) {
        ChCoordsys<> csys(state_x.segment(0, 7));
        return csys.TransformPointParentToLocal(abs_point);
    }
    return obj->GetCollisionModelFrame().TransformPointParentToLocal(abs_point);
}

// Displacement disp of the point of a contactable object with local coordinates loc_point, from the state x_ref to the
// state x, to first order in the change of state, and displacement disp_app of the point at which the contact force is
// applied. For a moving frame (e.g., a body) with position X, rotation q and the arm r = p_ref - X_ref of the point:
//     disp = (X - X_ref) + theta x r,   disp_app = X - X_ref,
// with theta the rotation vector of q * q_ref^-1. The second-order displacement of the point along its arc (towards the
// center, by |theta|^2 * |r| / 2 for theta normal to r) is left out: the contact point of a smooth surface is not fixed
// to the object, and this term would lift a rolling sphere off the surface by R * (w * h)^2 / 2 within a step of size h
// (2.5 mm for R = 0.5 m, w = 20 rad/s and h = 5 ms), more than a typical penetration. The generalized force consistent
// with this displacement is the contact force applied at X + r, a point that translates with the object but does not
// rotate with it (for a sphere, the current contact point). For other contactables (nodes, points of the triangles and
// segments of FE contact surfaces), the point is an affine function of the state, and the force is applied at it.
static void ContactPointDisplacement(ChContactable* obj, const ChVector3d& loc_point, const ChState& state_x, const ChState& state_x_ref, ChVector3d& disp, ChVector3d& disp_app) {
    if (dynamic_cast<ChFrameMoving<double>*>(obj)) {
        // A moving-frame contactable stores its position and rotation quaternion first (as ChBody and ChParticle do)
        ChCoordsys<> csys(state_x.segment(0, 7));
        ChCoordsys<> csys_ref(state_x_ref.segment(0, 7));
        ChVector3d theta = (csys.rot * csys_ref.rot.GetConjugate()).GetRotVec();
        disp_app = csys.pos - csys_ref.pos;
        disp = disp_app + Vcross(theta, csys_ref.TransformDirectionLocalToParent(loc_point));
    } else {
        disp = obj->GetContactPoint(loc_point, state_x) - obj->GetContactPoint(loc_point, state_x_ref);
        disp_app = disp;
    }
}

// True if the contact force applied in a residual evaluation must be evaluated in the current state of the two objects,
// false if the force computed at the beginning of the step can be used.
// - Integrators that evaluate the forces once per step, at the beginning of the step, see the same force either way.
// - With HHT and Newmark, a force frozen at the beginning of the step gives a lagged explicit scheme, unstable for any
//   step size, so the force is evaluated at every iterate.
// - With stiff contact, the force is evaluated at every iterate, consistently with its Jacobian.
// - Otherwise (e.g., Euler implicit without stiff contact) the frozen force gives the symplectic Euler treatment of the
//   contact, stable for h * omega < 2, while the force at the iterate, without its Jacobian, would make the Newton
//   iteration a fixed-point iteration on the contact, converging only for (h * omega)^2 < 1.
static bool EvaluateForceAtIterate(const ChSystem* sys, bool stiff) {
    if (!sys || !sys->GetTimestepper())
        return false;
    switch (sys->GetTimestepperType()) {
        case ChTimestepper::Type::EULER_SEMI_IMPLICIT:
        case ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED:
        case ChTimestepper::Type::EULER_IMPLICIT_PROJECTED:
        case ChTimestepper::Type::TRAPEZOIDAL_LINEARIZED:
            return false;
        case ChTimestepper::Type::NEWMARK:
        case ChTimestepper::Type::HHT:
            return true;
        default:
            return stiff;
    }
}

// Rolling and spinning resistance torque on obj2 (expressed in global frame); obj1 receives the opposite torque.
// The relative angular velocity w = w2 - w1 is split into a rolling part w_r (in the contact plane) and a spinning part
// w_s (along the contact normal). Each part is opposed by a torque of magnitude mu_r * |Fn| and mu_s * |Fn|,
// respectively (constant-torque model, Ai et al., 2011, model A). As in the NSC formulation, the rolling and spinning
// friction coefficients are lengths (the lever arm of the normal force). The torques are regularized near zero velocity:
// they decrease linearly with |w_r| and |w_s| below the angular velocity at which a point at distance eff_radius from the
// axis moves at the slip velocity threshold.
static ChVector3d RollingSpinningTorque(const ChSystemSMC& sys,
                                        const ChVector3d& normal_dir,
                                        const ChContactMaterialCompositeSMC& mat,
                                        double forceN,
                                        double eff_radius,
                                        ChContactable* objA,
                                        ChContactable* objB) {
    ChVector3d torque = VNULL;
    if (mat.muRoll_eff <= 0 && mat.muSpin_eff <= 0)
        return torque;

    double w_ref = sys.GetSlipVelocityThreshold() / eff_radius;

    ChVector3d w = ContactableAngVel(objB) - ContactableAngVel(objA);
    double w_s = w.Dot(normal_dir);
    ChVector3d w_r = w - w_s * normal_dir;
    double w_r_mag = w_r.Length();

    if (mat.muRoll_eff > 0 && w_r_mag > 0)
        torque -= (mat.muRoll_eff * std::abs(forceN) / std::max(w_r_mag, w_ref)) * w_r;
    if (mat.muSpin_eff > 0 && w_s != 0)
        torque -= (mat.muSpin_eff * std::abs(forceN) * w_s / std::max(std::abs(w_s), w_ref)) * normal_dir;

    return torque;
}

ChWrenchd ChDefaultContactForceTorqueSMC::CalculateForceTorque(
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
) const {
    // Set contact force to zero if no penetration.
    if (delta <= 0) {
        return {VNULL, VNULL};
    }

    // Extract parameters from containing system
    double dT = sys.GetStep();
    bool use_mat_props = sys.UsingMaterialProperties();
    ChSystemSMC::ContactForceModel contact_model = sys.GetContactForceModel();
    ChSystemSMC::AdhesionForceModel adhesion_model = sys.GetAdhesionForceModel();
    ChSystemSMC::TangentialDisplacementModel tdispl_model = sys.GetTangentialDisplacementModel();

    // Relative velocity at contact
    ChVector3d relvel = vel2 - vel1;
    double relvel_n_mag = relvel.Dot(normal_dir);
    ChVector3d relvel_n = relvel_n_mag * normal_dir;
    ChVector3d relvel_t = relvel - relvel_n;
    double relvel_t_mag = relvel_t.Length();

    // Calculate effective mass (an object that does not move, such as a fixed body, acts as one of infinite mass)
    double eff_mass = mass1 * mass2 / (mass1 + mass2);
    if (objA && !objA->IsContactActive())
        eff_mass = mass2;
    else if (objB && !objB->IsContactActive())
        eff_mass = mass1;

    // Calculate stiffness and viscous damping coefficients.
    // All models use the following formulas for normal and tangential forces:
    //     Fn = kn * delta_n - gn * v_n
    //     Ft = kt * delta_t - gt * v_t
    double kn = 0;
    double kt = 0;
    double gn = 0;
    double gt = 0;

    constexpr double eps = std::numeric_limits<double>::epsilon();

    switch (contact_model) {
        case ChSystemSMC::Flores:
            // Flores et al. (2011): Hertzian stiffness with hysteresis damping,
            //   Fn = K * delta^(3/2) * (1 + 8 (1 - cr) / (5 cr) * delta_dot / v0),
            // with v0 the characteristic impact velocity. The tangential force is as in the Hertz model.
            if (use_mat_props) {
                double sqrt_Rd = std::sqrt(eff_radius * delta);
                double Sn = 2 * mat.E_eff * sqrt_Rd;
                double St = 8 * mat.G_eff * sqrt_Rd;
                // Same clamping and tangential stiffness as in the Chrono::Multicore implementation of this model
                double cr = std::min(std::max((double)mat.cr_eff, 0.01), 1.0 - eps);
                double loge = std::log(cr);
                double beta = loge / std::sqrt(loge * loge + CH_PI * CH_PI);
                double v0 = std::max(sys.GetCharacteristicImpactVelocity(), eps);
                kn = CH_2_3 * Sn;
                kt = CH_2_3 * St;
                gn = kn * delta * 8 * (1 - cr) / (5 * cr * v0);
                gt = -2 * std::sqrt(5.0 / 6) * beta * std::sqrt(St * eff_mass);
            } else {
                double tmp = eff_radius * std::sqrt(delta);
                kn = tmp * mat.kn;
                kt = tmp * mat.kt;
                gn = tmp * eff_mass * mat.gn * delta;
                gt = tmp * eff_mass * mat.gt;
            }

            break;

        case ChSystemSMC::Hooke:
            if (use_mat_props) {
                double tmp_k = (16.0 / 15) * std::sqrt(eff_radius) * mat.E_eff;
                double v2 = sys.GetCharacteristicImpactVelocity() * sys.GetCharacteristicImpactVelocity();
                double loge = (mat.cr_eff < eps) ? std::log(eps) : std::log(mat.cr_eff);
                loge = (mat.cr_eff > 1 - eps) ? std::log(1 - eps) : loge;
                double tmp_g = 1 + std::pow(CH_PI / loge, 2);
                kn = tmp_k * std::pow(eff_mass * v2 / tmp_k, 1.0 / 5);
                kt = kn;
                gn = 2 * ContactDampingRatio(mat.cr_eff) * std::sqrt(eff_mass * kn);
                gt = std::sqrt(4 * eff_mass * kn / tmp_g);
            } else {
                kn = mat.kn;
                kt = mat.kt;
                gn = eff_mass * mat.gn;
                gt = eff_mass * mat.gt;
            }

            break;

        case ChSystemSMC::Hertz:
            if (use_mat_props) {
                double sqrt_Rd = std::sqrt(eff_radius * delta);
                double Sn = 2 * mat.E_eff * sqrt_Rd;
                double St = 8 * mat.G_eff * sqrt_Rd;
                double loge = (mat.cr_eff < eps) ? std::log(eps) : std::log(mat.cr_eff);
                double beta = loge / std::sqrt(loge * loge + CH_PI * CH_PI);
                kn = CH_2_3 * Sn;
                kt = St;
                gn = 2 * std::sqrt(5.0 / 6) * ContactDampingRatio(mat.cr_eff) * std::sqrt(Sn * eff_mass);
                gt = -2 * std::sqrt(5.0 / 6) * beta * std::sqrt(St * eff_mass);
            } else {
                double tmp = eff_radius * std::sqrt(delta);
                kn = tmp * mat.kn;
                kt = tmp * mat.kt;
                gn = tmp * eff_mass * mat.gn;
                gt = tmp * eff_mass * mat.gt;
            }

            break;

        case ChSystemSMC::PlainCoulomb:
            if (use_mat_props) {
                double sqrt_Rd = std::sqrt(delta);
                double Sn = 2 * mat.E_eff * sqrt_Rd;
                kn = CH_2_3 * Sn;
                gn = 2 * std::sqrt(5.0 / 6) * ContactDampingRatio(mat.cr_eff) * std::sqrt(Sn * eff_mass);
            } else {
                double tmp = std::sqrt(delta);
                kn = tmp * mat.kn;
                gn = tmp * mat.gn;
            }

            kt = 0;
            gt = 0;

            {
                // Limit normal damping for explicit multi-contact stability (4-corner pitch/roll modes)
                if (!sys.IsContactStiff() && dT > 0)
                    gn = std::min(gn, 0.08 * eff_mass / dT);
                double forceN = kn * delta - gn * relvel_n_mag;
                if (forceN < 0)
                    forceN = 0;

                // Coulomb friction with stiff linear stiction below the slip velocity threshold, limited for explicit
                // stability (including 4-corner box yaw) when contact forces are integrated explicitly.
                double c_eff = 0;
                double forceT_limit = mat.mu_eff * forceN;
                if (tdispl_model != ChSystemSMC::None && forceT_limit > 0) {
                    double c_stick = forceT_limit / sys.GetSlipVelocityThreshold();
                    if (!sys.IsContactStiff() && dT > 0)
                        c_stick = std::min(c_stick, 0.16 * eff_mass / dT);
                    c_eff = (c_stick * relvel_t_mag > forceT_limit) ? (forceT_limit / relvel_t_mag) : c_stick;
                }

                switch (adhesion_model) {
                    case ChSystemSMC::AdhesionForceModel::Perko:
                        // Perko et al. (2001): adhesion = adhesionSPerko * R
                        forceN -= mat.adhesionSPerko_eff * eff_radius;
                        break;
                    case ChSystemSMC::AdhesionForceModel::Constant:
                        forceN -= mat.adhesion_eff;
                        break;
                    case ChSystemSMC::AdhesionForceModel::DMT:
                        forceN -= mat.adhesionMultDMT_eff * std::sqrt(eff_radius);
                        break;
                }
                ChVector3d force = forceN * normal_dir - c_eff * relvel_t;

                ChVector3d torque = RollingSpinningTorque(sys, normal_dir, mat, forceN, eff_radius, objA, objB);

                return {force, torque};
            }
    }

    // Tangential displacement (magnitude)
    double delta_t = 0;
    switch (tdispl_model) {
        case ChSystemSMC::OneStep:
            delta_t = relvel_t_mag * dT;
            break;
        case ChSystemSMC::MultiStep:
            //// TODO: implement proper MultiStep mode
            delta_t = relvel_t_mag * dT;
            break;
        default:
            break;
    }

    // Limit the normal damping for the stability of its explicit integration, which requires gn * dT <= 2 * m_c for a
    // single contact, with m_c the effective mass at the contact point. This mass can be as small as eff_mass / 4 (e.g.,
    // at the corner of a box). The limit matters for the strong damping required by small restitution coefficients when
    // the contact is not resolved by the time step. With stiff contact, the damping enters the implicit integration
    // through the contact Jacobians and needs no limit.
    if (!sys.IsContactStiff())
        gn = std::min(gn, eff_mass / (2 * dT));

    // Calculate the magnitudes of the normal and tangential contact forces
    double forceN = kn * delta - gn * relvel_n_mag;
    double forceT = kt * delta_t + gt * relvel_t_mag;

    // If the resulting normal contact force is negative, the two shapes are moving
    // away from each other so fast that no contact force is generated.
    if (forceN < 0) {
        forceN = 0;
        forceT = 0;
    }

    // Include adhesion force
    switch (adhesion_model) {
        case ChSystemSMC::AdhesionForceModel::Perko:
            // Perko et al. (2001): adhesion = adhesionSPerko * R
            forceN -= mat.adhesionSPerko_eff * eff_radius;
            break;
        case ChSystemSMC::AdhesionForceModel::Constant:
            forceN -= mat.adhesion_eff;
            break;
        case ChSystemSMC::AdhesionForceModel::DMT:
            forceN -= mat.adhesionMultDMT_eff * std::sqrt(eff_radius);
            break;
    }

    // Coulomb law
    forceT = std::min<double>(forceT, mat.mu_eff * std::abs(forceN));

    // Accumulate normal and tangential forces
    ChVector3d force = forceN * normal_dir;
    if (relvel_t_mag > 0)
        force -= (forceT / std::max(relvel_t_mag, sys.GetSlipVelocityThreshold())) * relvel_t;

    // Rolling and spinning resistance
    ChVector3d torque = RollingSpinningTorque(sys, normal_dir, mat, forceN, eff_radius, objA, objB);

    return {force, torque};
}

// -----------------------------------------------------------------------------

ChContactSMC::ChContactSMC() : m_Jac(nullptr) {}

ChContactSMC::ChContactSMC(ChContactContainer* contact_container,    // contact container
                           ChContactable* obj_A,                     // contactable object A
                           ChContactable* obj_B,                     // contactable object B
                           const ChCollisionInfo& cinfo,             // data for the collision pair
                           const ChContactMaterialCompositeSMC& mat  // composite material
                           )
    : ChContact(contact_container, obj_A, obj_B), m_Jac(nullptr) {
    Reset(obj_A, obj_B, cinfo, mat);
}

void ChContactSMC::Reset(ChContactable* obj_A,                     // contactable object A
                         ChContactable* obj_B,                     // contactable object B
                         const ChCollisionInfo& cinfo,             // data for the collision pair
                         const ChContactMaterialCompositeSMC& mat  // composite material
) {
    // Reset geometric information
    Reset_cinfo(obj_A, obj_B, cinfo);

    // Note: cinfo.distance is the same as this->norm_dist.
    assert(cinfo.distance < 0);

    // Store the data needed to evaluate the contact force in other states of the two objects: the contact points in
    // local coordinates and the states of the two objects. Some contactables return the underlying material point
    // rather than the contact point (e.g., the plane projection for a sphere-swept triangle, the node for a node with a
    // contact radius), so only the displacement of these points is used to update the penetration.
    m_mat = mat;
    m_p1_loc = ContactableLocalPoint(this->objA, this->p1);
    m_p2_loc = ContactableLocalPoint(this->objB, this->p2);
    m_stateA_x_ref.resize(this->objA->GetContactableNumCoordsPosLevel());
    m_stateB_x_ref.resize(this->objB->GetContactableNumCoordsPosLevel());
    m_stateA_x.resize(m_stateA_x_ref.size());
    m_stateB_x.resize(m_stateB_x_ref.size());
    this->objA->ContactableGetStateBlockPosLevel(m_stateA_x_ref);
    this->objB->ContactableGetStateBlockPosLevel(m_stateB_x_ref);

    // Calculate contact force (CalculateForceTorqueCurrentState gives the same force in this state)
    auto wrench = CalculateForceTorque(-this->norm_dist,                            // overlap (here, always positive)
                                       this->normal,                                // normal contact direction
                                       this->objA->GetContactPointSpeed(this->p1),  // velocity of contact point on objA
                                       this->objB->GetContactPointSpeed(this->p2),  // velocity of contact point on objB
                                       mat  // composite material for contact pair
    );
    m_force = wrench.force;
    m_torque = wrench.torque;

    // Set up and compute Jacobian matrices, or release them if contact is not stiff (anymore).
    if (static_cast<ChSystemSMC*>(this->container->GetSystem())->IsContactStiff()) {
        CreateJacobians();
        CalculateJacobians(mat);
    } else {
        delete m_Jac;
        m_Jac = nullptr;
    }
}

ChWrenchd ChContactSMC::CalculateForceTorque(
    double delta,                             // overlap in normal direction
    const ChVector3d& normal_dir,             // normal contact direction (expressed in global frame)
    const ChVector3d& vel1,                   // velocity of contact point on objA (expressed in global frame)
    const ChVector3d& vel2,                   // velocity of contact point on objB (expressed in global frame)
    const ChContactMaterialCompositeSMC& mat  // composite material for contact pair
) {
    // Set contact force to zero if no penetration.
    if (delta <= 0) {
        return {VNULL, VNULL};
    }

    // Use current SMC algorithm to calculate the force
    ChSystemSMC* sys = static_cast<ChSystemSMC*>(this->container->GetSystem());
    return sys->GetContactForceTorqueAlgorithm().CalculateForceTorque(
        *sys, normal_dir, this->p1, this->p2, vel1, vel2, mat, delta, this->eff_radius,
        this->objA->GetContactableMass(), this->objB->GetContactableMass(), this->objA, this->objB);
}

void ChContactSMC::CalculateQ(const ChState& stateA_x,                   // state positions for objA
                              const ChStateDelta& stateA_w,              // state velocities for objA
                              const ChState& stateB_x,                   // state positions for objB
                              const ChStateDelta& stateB_w,              // state velocities for objB
                              const ChContactMaterialCompositeSMC& mat,  // composite material for contact pair
                              ChVectorDynamic<>& Q                       // output generalized forces
) {
    // Current states of the two objects (configuration in which the generalized forces are evaluated)
    ChState stateA_x0(this->objA->GetContactableNumCoordsPosLevel(), NULL);
    ChState stateB_x0(this->objB->GetContactableNumCoordsPosLevel(), NULL);
    this->objA->ContactableGetStateBlockPosLevel(stateA_x0);
    this->objB->ContactableGetStateBlockPosLevel(stateB_x0);

    CalculateQ(stateA_x, stateA_w, stateB_x, stateB_w, stateA_x0, stateB_x0, mat, Q);
}

void ChContactSMC::CalculateQ(const ChState& stateA_x,                   // state positions for objA
                              const ChStateDelta& stateA_w,              // state velocities for objA
                              const ChState& stateB_x,                   // state positions for objB
                              const ChStateDelta& stateB_w,              // state velocities for objB
                              const ChState& stateA_x0,                  // current state positions for objA
                              const ChState& stateB_x0,                  // current state positions for objB
                              const ChContactMaterialCompositeSMC& mat,  // composite material for contact pair
                              ChVectorDynamic<>& Q                       // output generalized forces
) {
    // Contactables do not necessarily set all their entries (e.g., no rotational entries for a zero torque)
    Q.setZero();

    // Contact points in local frames, assumed to remain fixed to their respective contactable objects
    const ChVector3d& p1_loc = m_p1_loc;
    const ChVector3d& p2_loc = m_p2_loc;

    // Displacements of the contact points from their positions when the contact was created
    ChVector3d d1, d2, d1_app, d2_app;
    ContactPointDisplacement(this->objA, p1_loc, stateA_x, m_stateA_x_ref, d1, d1_app);
    ContactPointDisplacement(this->objB, p2_loc, stateB_x, m_stateB_x_ref, d2, d2_app);

    // Keep the normal direction of the contact and calculate the penetration depth along it.
    // The direction through the two displaced points cannot be used as the perturbed normal: the contact points of
    // smooth surfaces are not fixed to the objects, and a tangential displacement u of one point (e.g., from the
    // rotation of a rolling sphere) would tilt that direction by u / delta, giving a spurious tangential stiffness
    // of the order of the normal force divided by the penetration depth. The change of the penetration depth is
    // correct to first order with the normal held fixed, also for the vertex of a polyhedron or a mesh.
    ChVector3d normal_dir = this->normal;
    double delta = -this->norm_dist + Vdot(d1 - d2, normal_dir);

    // Calculate velocity and application points in the current configuration (stateA_x0, stateB_x0), consistently with
    // ContIntLoadResidual_F.
    ChVector3d d1_0, d2_0, d1_app_0, d2_app_0;
    ContactPointDisplacement(this->objA, p1_loc, stateA_x0, m_stateA_x_ref, d1_0, d1_app_0);
    ContactPointDisplacement(this->objB, p2_loc, stateB_x0, m_stateB_x_ref, d2_0, d2_app_0);
    ChVector3d p1_app = this->p1 + d1_app_0;
    ChVector3d p2_app = this->p2 + d2_app_0;
    ChVector3d p1_app_loc = ContactableLocalPoint(this->objA, p1_app, stateA_x0);
    ChVector3d p2_app_loc = ContactableLocalPoint(this->objB, p2_app, stateB_x0);

    ChVector3d vel1 = this->objA->GetContactPointSpeed(p1_app_loc, stateA_x0, stateA_w);
    ChVector3d vel2 = this->objB->GetContactPointSpeed(p2_app_loc, stateB_x0, stateB_w);

    // Compute the contact force and torque
    auto wrench = CalculateForceTorque(delta, normal_dir, vel1, vel2, mat);
    auto force = wrench.force;
    auto torque = wrench.torque;

    // Compute and load the generalized contact forces.
    // These are evaluated at the contact points and in the configuration of the current state: the Jacobians include
    // the derivatives of the contact force but not those of its lever arm (geometric stiffness). The contact points of
    // smooth surfaces are not fixed to the objects, so rotating the lever arm with an object (e.g., a rolling sphere)
    // would produce a spurious torque of the order of the normal force times the arm.
    this->objA->ContactComputeQ(-force, -torque, p1_app, stateA_x0, Q, 0);
    this->objB->ContactComputeQ(force, torque, p2_app, stateB_x0, Q, this->objA->GetContactableNumCoordsVelLevel());
}

void ChContactSMC::CreateJacobians() {
    delete m_Jac;
    m_Jac = new ChContactJacobian;

    // Set variables and resize Jacobian matrices.
    int ndof_w = objA->GetContactableNumCoordsVelLevel() + objB->GetContactableNumCoordsVelLevel();
    std::vector<ChVariables*> vars;
    vars.insert(vars.end(), objA->m_contactable_variables.begin(), objA->m_contactable_variables.end());
    vars.insert(vars.end(), objB->m_contactable_variables.begin(), objB->m_contactable_variables.end());

    m_Jac->m_KRM.SetVariables(vars);
    m_Jac->m_K.setZero(ndof_w, ndof_w);
    m_Jac->m_R.setZero(ndof_w, ndof_w);
    assert(m_Jac->m_KRM.GetMatrix().cols() == ndof_w);
}

void ChContactSMC::CalculateJacobians(const ChContactMaterialCompositeSMC& mat) {
    // Get states for objA
    int ndofA_x = this->objA->GetContactableNumCoordsPosLevel();
    int ndofA_w = this->objA->GetContactableNumCoordsVelLevel();
    ChState stateA_x(ndofA_x, NULL);
    ChStateDelta stateA_w(ndofA_w, NULL);
    this->objA->ContactableGetStateBlockPosLevel(stateA_x);
    this->objA->ContactableGetStateBlockVelLevel(stateA_w);

    // Get states for objB
    int ndofB_x = this->objB->GetContactableNumCoordsPosLevel();
    int ndofB_w = this->objB->GetContactableNumCoordsVelLevel();
    ChState stateB_x(ndofB_x, NULL);
    ChStateDelta stateB_w(ndofB_w, NULL);
    this->objB->ContactableGetStateBlockPosLevel(stateB_x);
    this->objB->ContactableGetStateBlockVelLevel(stateB_w);

    // Current penetration and application points
    ChVector3d d1_0, d2_0, d1_app_0, d2_app_0;
    ContactPointDisplacement(this->objA, m_p1_loc, stateA_x, m_stateA_x_ref, d1_0, d1_app_0);
    ContactPointDisplacement(this->objB, m_p2_loc, stateB_x, m_stateB_x_ref, d2_0, d2_app_0);
    double delta_0 = -this->norm_dist + Vdot(d1_0 - d2_0, this->normal);

    if (delta_0 <= 0) {
        m_Jac->m_K.setZero();
        m_Jac->m_R.setZero();
        return;
    }

    ChVector3d p1_app = this->p1 + d1_app_0;
    ChVector3d p2_app = this->p2 + d2_app_0;
    ChVector3d p1_app_loc = ContactableLocalPoint(this->objA, p1_app, stateA_x);
    ChVector3d p2_app_loc = ContactableLocalPoint(this->objB, p2_app, stateB_x);

    ChVector3d vel1_0 = this->objA->GetContactPointSpeed(p1_app_loc, stateA_x, stateA_w);
    ChVector3d vel2_0 = this->objB->GetContactPointSpeed(p2_app_loc, stateB_x, stateB_w);

    auto wrench0 = CalculateForceTorque(delta_0, this->normal, vel1_0, vel2_0, mat);
    if (wrench0.force.IsNull() && wrench0.torque.IsNull()) {
        auto wrench_sub = CalculateForceTorque(0.999999 * delta_0, this->normal, vel1_0, vel2_0, mat);
        if (wrench_sub.force.IsNull() && wrench_sub.torque.IsNull()) {
            m_Jac->m_K.setZero();
            m_Jac->m_R.setZero();
            return;
        }
    }

    const int ndof_w = ndofA_w + ndofB_w;
    auto eval_wrench = [&](const ChWrenchd& wrench, ChVectorDynamic<>& Q) {
        Q.setZero();
        this->objA->ContactComputeQ(-wrench.force, -wrench.torque, p1_app, stateA_x, Q, 0);
        this->objB->ContactComputeQ(wrench.force, wrench.torque, p2_app, stateB_x, Q, ndofA_w);
    };
    auto eval_Q = [&](double delta, const ChVector3d& vel1, const ChVector3d& vel2, ChVectorDynamic<>& Q) {
        eval_wrench(CalculateForceTorque(delta, this->normal, vel1, vel2, mat), Q);
    };

    ChVectorDynamic<> Q0(ndof_w), Q_plus(ndof_w), Q_minus(ndof_w);
    eval_wrench(wrench0, Q0);

    // Sample dQ/ddelta once on the active branch (delta > 0, forceN > 0) so every DOF uses the same secant slope,
    // avoiding unilateral threshold crossings and keeping normal stiffness symmetric even at shallow penetration.
    double perturbation = 1e-5;
    ChVectorDynamic<> dQ_ddelta(ndof_w);
    eval_Q(delta_0 + perturbation, vel1_0, vel2_0, Q_plus);
    if (delta_0 > 2 * perturbation) {
        auto wrench_m = CalculateForceTorque(delta_0 - perturbation, this->normal, vel1_0, vel2_0, mat);
        if (!wrench_m.force.IsNull() || !wrench_m.torque.IsNull()) {
            eval_wrench(wrench_m, Q_minus);
            dQ_ddelta = (Q_plus - Q_minus) * (0.5 / perturbation);
        } else {
            dQ_ddelta = (Q_plus - Q0) * (1.0 / perturbation);
        }
    } else {
        dQ_ddelta = (Q_plus - Q0) * (1.0 / perturbation);
    }

    // Velocity Jacobian wrt relvel = vel2 - vel1, evaluated in the orthonormal contact frame.
    // Normal velocity is perturbed in the approaching direction (decreasing relvel_n) so unloading contacts stay on the
    // active branch; using relvel once preserves exact A/B block symmetry in m_R.
    ChVector3d e[3] = {this->normal, this->contact_plane.GetAxisY(), this->contact_plane.GetAxisZ()};
    Eigen::MatrixXd dQ_drelvel(ndof_w, 3);

    eval_Q(delta_0, vel1_0, vel2_0 - perturbation * e[0], Q_minus);
    dQ_drelvel.col(0) = (Q_minus - Q0) * (-1.0 / perturbation);

    for (int k = 1; k < 3; k++) {
        eval_Q(delta_0, vel1_0, vel2_0 + perturbation * e[k], Q_plus);
        eval_Q(delta_0, vel1_0, vel2_0 - perturbation * e[k], Q_minus);
        dQ_drelvel.col(k) = (Q_plus - Q_minus) * (0.5 / perturbation);
    }

    // Project nodal generalized coordinates directly through GetContactPointSpeed (the exact dual of ContactComputeQ),
    // eliminating position finite-difference cancellation on large coordinates.
    ChStateDelta basisA(ndofA_w, NULL);
    for (int i = 0; i < ndofA_w; i++) {
        basisA(i) = 1.0;
        ChVector3d dv = this->objA->GetContactPointSpeed(p1_app_loc, stateA_x, basisA);
        basisA(i) = 0.0;
        ChVector3d dv_c(Vdot(dv, e[0]), Vdot(dv, e[1]), Vdot(dv, e[2]));
        m_Jac->m_K.col(i) = -dQ_ddelta * dv_c.x();
        m_Jac->m_R.col(i) = dQ_drelvel * dv_c.eigen();
    }

    ChStateDelta basisB(ndofB_w, NULL);
    for (int i = 0; i < ndofB_w; i++) {
        basisB(i) = 1.0;
        ChVector3d dv = this->objB->GetContactPointSpeed(p2_app_loc, stateB_x, basisB);
        basisB(i) = 0.0;
        ChVector3d dv_c(Vdot(dv, e[0]), Vdot(dv, e[1]), Vdot(dv, e[2]));
        m_Jac->m_K.col(ndofA_w + i) = dQ_ddelta * dv_c.x();
        m_Jac->m_R.col(ndofA_w + i) = -(dQ_drelvel * dv_c.eigen());
    }
}

ChWrenchd ChContactSMC::CalculateForceTorqueCurrentState(ChVector3d& p1_app, ChVector3d& p2_app) {
    this->objA->ContactableGetStateBlockPosLevel(m_stateA_x);
    this->objB->ContactableGetStateBlockPosLevel(m_stateB_x);
    ChVector3d d1, d2, d1_app, d2_app;
    ContactPointDisplacement(this->objA, m_p1_loc, m_stateA_x, m_stateA_x_ref, d1, d1_app);
    ContactPointDisplacement(this->objB, m_p2_loc, m_stateB_x, m_stateB_x_ref, d2, d2_app);
    double delta = -this->norm_dist + Vdot(d1 - d2, this->normal);

    // Apply the force at the points consistent with the penetration, and use the velocities of these points
    p1_app = this->p1 + d1_app;
    p2_app = this->p2 + d2_app;
    return CalculateForceTorque(delta, this->normal, this->objA->GetContactPointSpeed(p1_app), this->objB->GetContactPointSpeed(p2_app), m_mat);
}

void ChContactSMC::ContIntLoadResidual_F(ChVectorDynamic<>& R, const double c) {
    ChVector3d force = m_force;
    ChVector3d torque = m_torque;
    ChVector3d p1_app = this->p1;
    ChVector3d p2_app = this->p2;

    // Where needed (see EvaluateForceAtIterate), evaluate the force in the current state of the two objects
    // (penetration updated with the displacements of the contact points to first order, contact normal held fixed).
    // At the beginning of the step this is the force computed when the contact was created. Without stiff contact,
    // the HHT and Newmark iterations converge to the implicit solution as long as the contact is resolved by the step
    // (e.g., beta * h^2 * k < m for HHT).
    if (EvaluateForceAtIterate(this->container->GetSystem(), m_Jac != nullptr)) {
        auto wrench = CalculateForceTorqueCurrentState(p1_app, p2_app);
        force = wrench.force;
        torque = wrench.torque;
    }

    ChVector3d abs_force_scaled(force * c);
    ChVector3d abs_torque_scaled(torque * c);

    if (this->objA->IsContactActive())
        this->objA->ContactForceLoadResidual_F(-abs_force_scaled, -abs_torque_scaled, p1_app, R);

    if (this->objB->IsContactActive())
        this->objB->ContactForceLoadResidual_F(abs_force_scaled, abs_torque_scaled, p2_app, R);
}

void ChContactSMC::ContInjectKRMmatrices(ChSystemDescriptor& mdescriptor) {
    if (m_Jac)
        mdescriptor.InsertKRMBlock(&m_Jac->m_KRM);
}

void ChContactSMC::ContKRMmatricesLoad(double Kfactor, double Rfactor) {
    if (m_Jac) {
        if ((Kfactor != 0 || Rfactor != 0) && EvaluateForceAtIterate(this->container->GetSystem(), true))
            CalculateJacobians(m_mat);

        m_Jac->m_KRM.GetMatrix().setZero();

        m_Jac->m_KRM.GetMatrix() += m_Jac->m_K * Kfactor;
        m_Jac->m_KRM.GetMatrix() += m_Jac->m_R * Rfactor;
    }
}

}  // end namespace chrono
