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
// Authors: Alessandro Tasora 
// =============================================================================

#ifndef CHFEMODELDEFORMATION_H
#define CHFEMODELDEFORMATION_H

#include <array>
#include <cmath>
#include <vector>

#include "chrono/fea/multiphysics/ChFEModel.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChMaterial3DStressStVenant.h"
#include "chrono/fea/multiphysics/ChVisualDataExtractor.h"
#include "chrono/fea/ChLoaderGravity.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"

namespace chrono {
namespace fea {


/// @addtogroup chrono_fea
/// @{


/// Auxiliary data stored per each material point during the ChFEModelDeformation
/// computation. This can be plotted in postprocessing, etc.
/// If you need to append additional data per each matpoint, do not modify this, just 
/// define your class with custom data and use it in my_material_class::T_per_materialpoint

class ChFieldDataAuxiliaryDeformation : public ChFieldDataNONE {
public:
  ChMatrix33d F;           /// deformation gradient tensor - can be used to plot Green-Lagrange etc.
  ChStressTensor<> S_pk2;  /// stress as 2nd Piola-Kirchhoff stress tensor in Voigt notation
  ChMatrix33d l;           /// spatial velocity gradient associated with cached S_pk2
  bool has_S = false;

  double ref_s = 0.0;
  ChVector3d ref_eta;
  ChMatrix33d ref_J_X_inv;
  ChRowVectorDynamic<> ref_N;
  ChMatrixDynamic<> ref_dNde;
  ChMatrixDynamic<> ref_dNdX;
  ChRowVectorN<double, 8> ref_N_8;
  ChMatrixNM<double, 3, 8> ref_dNde_8;
  ChMatrixNM<double, 3, 8> ref_dNdX_8;
  bool ref_valid = false;
};


/// Model for FEA large deformations (nonlinear finite strain theory). It is based on a vector field,
/// ChFieldDisplacement3D, that is used to store x, the absolute spatial position of nodes (NOT
/// the displacement from the material reference position, d=x-X, as in some software).
/// Material properties are defined via a material from the ChMaterial3DStress subclasses
/// (the simplest of these materials is the ChMaterial3DStressStVenant, that corresponds to 
/// conventional linear elasticity for small strains). 
/// Not copyable: don't do __declspec(dllexport), ie. "class ChApi ChFEModelDeformation...", just keep all in .h

class ChFEModelDeformation : public ChFEModelIntegrating<
    std::tuple<ChFieldDisplacement3D>, // per each node
    ChFieldDataAuxiliaryDeformation,   // auxiliary scratch data per each quadrature point needed by model algos - materials can add other data too.
    ChElementDataKRM> {                // auxiliary data per each element (defaults to jacobian matrices K, R, M)
public:

    // The following just to provide a shortcut in type naming.
    using Base = ChFEModelIntegrating<
        std::tuple<ChFieldDisplacement3D>, // per each node
        ChFieldDataAuxiliaryDeformation,   // auxiliary scratch data per each quadrature point needed by model algos - materials can add other data too.
        ChElementDataKRM
    >;
    using DataPerElement = typename Base::DataPerElement;

    /// Construct the model
    ChFEModelDeformation(std::shared_ptr<ChFieldDisplacement3D> melasticfield)
        : Base(melasticfield)
    {
        // attach  default materials to simplify user side
        material = chrono_types::make_shared<ChMaterial3DStressStVenant>();

        automatic_gravity_load = false;
        num_points_gravity = 1;
        gravity_G_acceleration.Set(0, -9.81, 0);
    }

    /// Elastic properties of this model 
    std::shared_ptr<ChMaterial3DStress>  material;

    // INTERFACES

    virtual bool InitialDataSetup() override {
        if (!this->Base::InitialDataSetup())
            return false;
        for (auto* mel_ptr : this->element_order) {
            PrecomputeElementReferenceKinematics(mel_ptr->first, mel_ptr->second);
        }
        return true;
    }

    /// Computes the internal loads Fi for a given finite element.
    /// Uses Simo-Taylor / F-bar mean-dilatation (Q1P0) for ChFieldElementHexahedron8 when enabled
    /// (with multi-point quadrature) to avoid volumetric locking in near-incompressible regimes.
    virtual void ElementComputeInternalLoads(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChVectorDynamic<>& Fi) override {
        const int numpoints = melement->GetNumMaterialPoints();
        if (static_cast<int>(data.matpoints_data_aux.size()) == numpoints && numpoints > 0 && !data.matpoints_data_aux[0].ref_valid) {
            PrecomputeElementReferenceKinematics(melement, data);
        }
        if (mean_dilatation && numpoints > 1 && dynamic_cast<const ChFieldElementHexahedron8*>(melement.get())) {
            ElementComputeInternalLoadsMeanDilatation(melement, data, Fi);
            return;
        }
        if (static_cast<int>(data.matpoints_data_aux.size()) == numpoints) {
            const int numelcoords = this->GetNumPerNodeCoordsVelLevel() * melement->GetNumNodes();
            Fi.setZero(numelcoords);
            for (int i_point = 0; i_point < numpoints; ++i_point) {
                auto& aux = data.matpoints_data_aux[i_point];
                PointComputeInternalLoads(melement, data, i_point, aux.ref_eta, aux.ref_s, Fi);
            }
            return;
        }
        this->Base::ElementComputeInternalLoads(melement, data, Fi);
    }

    /// Computes tangent matrix H = Mfactor*M + Rfactor*R + Kfactor*K for a given finite element.
    /// Uses the symmetric consistent F-bar tangent for ChFieldElementHexahedron8 when mean-dilatation is enabled.
    virtual void ElementComputeKRMmatrices(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChMatrixRef H, double Kfactor, double Rfactor = 0, double Mfactor = 0)
        override {
        if (Kfactor == 0 && Rfactor == 0) {
            if (Mfactor == 0) {
                H.setZero();
                return;
            }
            if (data.M_cached_valid) {
                H = Mfactor * data.M_cached;
                return;
            }
        }
        const int numpoints = melement->GetNumMaterialPoints();
        if (static_cast<int>(data.matpoints_data_aux.size()) == numpoints && numpoints > 0 && !data.matpoints_data_aux[0].ref_valid) {
            PrecomputeElementReferenceKinematics(melement, data);
        }
        if (mean_dilatation && (Kfactor != 0 || Rfactor != 0) && numpoints > 1 && dynamic_cast<const ChFieldElementHexahedron8*>(melement.get())) {
            ElementComputeKRMmatricesMeanDilatation(melement, data, H, Kfactor, Rfactor, Mfactor);
            return;
        }
        if (static_cast<int>(data.matpoints_data_aux.size()) == numpoints) {
            H.setZero();
            const bool use_cached_M = (Mfactor != 0.0 && data.M_cached_valid);
            const double m_scale = use_cached_M ? 0.0 : Mfactor;
            for (int i_point = 0; i_point < numpoints; ++i_point) {
                auto& aux = data.matpoints_data_aux[i_point];
                const double s = aux.ref_s;
                PointComputeKRMmatrices(melement, data, i_point, aux.ref_eta, H, Kfactor * s, Rfactor * s, m_scale * s);
            }
            if (use_cached_M) {
                H.noalias() += Mfactor * data.M_cached;
            }
            return;
        }
        this->Base::ElementComputeKRMmatrices(melement, data, H, Kfactor, Rfactor, Mfactor);
    }

    /// Computes the internal loads Fi for one quadrature point, except quadrature weighting, 
    /// and *ADD* the s-scaled result to Fi vector.
    virtual void PointComputeInternalLoads(std::shared_ptr<ChFieldElement> melement,
        DataPerElement& data,
        const int i_point,
        ChVector3d& eta,
        const double s,
        ChVectorDynamic<>& Fi
    ) override {
        const int num_nodes = static_cast<int>(melement->GetNumNodes());
        const bool has_aux = (i_point < static_cast<int>(data.matpoints_data_aux.size()));
        const bool use_cached = has_aux && data.matpoints_data_aux[i_point].ref_valid;
        const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();

        if (num_nodes <= 8 && use_cached) {
            auto& aux = data.matpoints_data_aux[i_point];
            ChMatrixNM<double, 3, 8> x_hh;
            for (int a = 0; a < num_nodes; ++a)
                x_hh.col(a) = data.nodes_data[a][0]->State();

            auto x_sub = x_hh.leftCols(num_nodes);
            auto dNde_sub = aux.ref_dNde_8.leftCols(num_nodes);
            auto dNdX_sub = aux.ref_dNdX_8.leftCols(num_nodes);

            ChMatrix33d J_x = x_sub * dNde_sub.transpose();
            ChMatrix33d F = J_x * aux.ref_J_X_inv;

            ChMatrix33d l;
            ChMatrix33d* a_l = nullptr;
            if (need_vel_grad) {
                ChMatrixNM<double, 3, 8> dot_x_hh;
                for (int a = 0; a < num_nodes; ++a)
                    dot_x_hh.col(a) = data.nodes_data[a][0]->StateDt();
                l = dot_x_hh.leftCols(num_nodes) * dNde_sub.transpose() * J_x.inverse();
                a_l = &l;
            }

            ChStressTensor<> S_pk2;
            material->ComputeStress(S_pk2, F, a_l, data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr, &data.element_data);

            ChMatrixNM<double, 6, 24> B;
            auto B_sub = B.leftCols(3 * num_nodes);
            ComputeBImpl(B_sub, dNdX_sub, F);
            Fi.noalias() -= (B_sub.transpose() * S_pk2) * s;

            aux.F = F;
            aux.S_pk2 = S_pk2;
            if (need_vel_grad)
                aux.l = l;
            aux.has_S = true;
            return;
        }

        // Fallback for general elements or uncached reference kinematics
        ChMatrixDynamic<> dNdX;
        ChMatrixDynamic<> dNde;
        ChMatrix33d J_X_inv;
        if (use_cached) {
            dNdX = data.matpoints_data_aux[i_point].ref_dNdX;
            dNde = data.matpoints_data_aux[i_point].ref_dNde;
            J_X_inv = data.matpoints_data_aux[i_point].ref_J_X_inv;
        } else {
            melement->ComputedNdX(eta, dNdX);
            melement->ComputedNde(eta, dNde);
            melement->ComputeJinv(eta, J_X_inv);
        }

        ChMatrixDynamic<> x_hh(3, num_nodes);
        this->GetFieldPackedStateBlock(melement, data, x_hh, 0);

        ChMatrix33d J_x = x_hh * dNde.transpose();
        ChMatrix33d F = J_x * J_X_inv;

        ChMatrix33d l;
        ChMatrix33d* a_l = nullptr;
        if (need_vel_grad) {
            ChMatrixDynamic<> dot_x_hh(3, num_nodes);
            this->GetFieldPackedStateBlockDt(melement, data, dot_x_hh, 0);
            l = dot_x_hh * dNde.transpose() * J_x.inverse();
            a_l = &l;
        }

        ChStressTensor<> S_pk2;
        material->ComputeStress(S_pk2,
            F,
            a_l,
            data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr,
            &data.element_data);

        ChMatrixDynamic<> B(6, 3 * num_nodes);
        ComputeBImpl(B, dNdX, F);

        Fi.noalias() -= (B.transpose() * S_pk2) * s;

        if (has_aux) {
            data.matpoints_data_aux[i_point].F = F;
            data.matpoints_data_aux[i_point].S_pk2 = S_pk2;
            if (need_vel_grad)
                data.matpoints_data_aux[i_point].l = l;
            data.matpoints_data_aux[i_point].has_S = true;
        }
    }

    /// Sets matrix H = Mfactor*M + Rfactor*dFi/dv + Kfactor*dFi/dx, as scaled sum of the tangent matrices M,R,K,:
    /// H = Mfactor*M + Rfactor*R + Kfactor*K. 
    /// Setting Mfactor=1 and Rfactor=Kfactor=0, it can be used to get just mass matrix, etc.
    virtual void PointComputeKRMmatrices(std::shared_ptr<ChFieldElement> melement,
        DataPerElement& data,
        const int i_point,
        ChVector3d& eta,
        ChMatrixRef H,
        double Kpfactor,
        double Rpfactor = 0,
        double Mpfactor = 0
    ) override {
        const int num_nodes = static_cast<int>(melement->GetNumNodes());
        const bool has_aux = (i_point < static_cast<int>(data.matpoints_data_aux.size()));
        const bool use_cached = has_aux && data.matpoints_data_aux[i_point].ref_valid;
        const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();

        if (num_nodes <= 8 && use_cached) {
            auto& aux = data.matpoints_data_aux[i_point];
            auto dNde_sub = aux.ref_dNde_8.leftCols(num_nodes);
            auto dNdX_sub = aux.ref_dNdX_8.leftCols(num_nodes);
            auto N_sub = aux.ref_N_8.leftCols(num_nodes);

            if (Kpfactor || Rpfactor) {
                ChMatrixNM<double, 3, 8> x_hh;
                for (int a = 0; a < num_nodes; ++a)
                    x_hh.col(a) = data.nodes_data[a][0]->State();

                ChMatrix33d J_x = x_hh.leftCols(num_nodes) * dNde_sub.transpose();
                ChMatrix33d F = J_x * aux.ref_J_X_inv;

                ChMatrix33d l;
                ChMatrix33d* a_l = nullptr;
                ChMatrix66<double> C;
                ChMatrix66<double> D;
                ChMatrix66<double>* a_D = Rpfactor ? &D : nullptr;

                if (need_vel_grad) {
                    ChMatrixNM<double, 3, 8> dot_x_hh;
                    for (int a = 0; a < num_nodes; ++a)
                        dot_x_hh.col(a) = data.nodes_data[a][0]->StateDt();
                    l = dot_x_hh.leftCols(num_nodes) * dNde_sub.transpose() * J_x.inverse();
                    a_l = &l;
                }

                ChFieldData* mp_data = data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr;
                this->material->ComputeTangentModulus(C, a_D, F, a_l, mp_data, &data.element_data);

                ChMatrixNM<double, 6, 24> B;
                auto B_sub = B.leftCols(3 * num_nodes);
                ComputeBImpl(B_sub, dNdX_sub, F);

                if (Kpfactor)
                    H.noalias() += Kpfactor * (B_sub.transpose() * C * B_sub);

                if (Kpfactor && geometric_stiffness) {
                    ChStressTensor<> S_pk2;
                    if (aux.has_S && (aux.F.array() == F.array()).all() && (!need_vel_grad || (aux.l.array() == l.array()).all())) {
                        S_pk2 = aux.S_pk2;
                    } else {
                        material->ComputeStress(S_pk2, F, a_l, mp_data, &data.element_data);
                        aux.F = F;
                        aux.S_pk2 = S_pk2;
                        if (need_vel_grad)
                            aux.l = l;
                        aux.has_S = true;
                    }
                    ChMatrix33d S;
                    S_pk2.ConvertToMatrix(S);
                    ChMatrixNM<double, 8, 8> G;
                    G.topLeftCorner(num_nodes, num_nodes).noalias() = dNdX_sub.transpose() * S * dNdX_sub;
                    for (int i = 0; i < num_nodes; i++) {
                        for (int j = 0; j < num_nodes; j++) {
                            const double g_ij = Kpfactor * G(i, j);
                            H(3 * i + 0, 3 * j + 0) += g_ij;
                            H(3 * i + 1, 3 * j + 1) += g_ij;
                            H(3 * i + 2, 3 * j + 2) += g_ij;
                        }
                    }
                }

                if (Rpfactor)
                    H.noalias() += Rpfactor * (B_sub.transpose() * D * B_sub);
            }

            if (Mpfactor) {
                const double scalar_factor = Mpfactor * this->material->GetDensity();
                for (int i = 0; i < num_nodes; i++) {
                    const int row_start = i * 3;
                    const double s_Ni = scalar_factor * N_sub(i);
                    for (int j = 0; j < num_nodes; j++) {
                        const double scalar_entry = s_Ni * N_sub(j);
                        const int col_start = (lumped_mass ? i : j) * 3;
                        H(row_start, col_start) += scalar_entry;
                        H(row_start + 1, col_start + 1) += scalar_entry;
                        H(row_start + 2, col_start + 2) += scalar_entry;
                    }
                }
            }
            return;
        }

        // Fallback for general elements or uncached reference kinematics
        ChMatrixDynamic<> dNdX;
        ChRowVectorDynamic<> N;
        ChMatrixDynamic<> dNde;
        ChMatrix33d J_X_inv;
        if (use_cached) {
            dNdX = data.matpoints_data_aux[i_point].ref_dNdX;
            N = data.matpoints_data_aux[i_point].ref_N;
            dNde = data.matpoints_data_aux[i_point].ref_dNde;
            J_X_inv = data.matpoints_data_aux[i_point].ref_J_X_inv;
        } else {
            melement->ComputedNdX(eta, dNdX);
            melement->ComputeN(eta, N);
            melement->ComputedNde(eta, dNde);
            melement->ComputeJinv(eta, J_X_inv);
        }

        if (Kpfactor || Rpfactor) {
            ChMatrixDynamic<> x_hh(3, num_nodes);
            this->GetFieldPackedStateBlock(melement, data, x_hh, 0);

            ChMatrix33d J_x = x_hh * dNde.transpose();
            ChMatrix33d F = J_x * J_X_inv;

            ChMatrix33d l;
            ChMatrix33d* a_l = nullptr;
            ChMatrix66<double> C;
            ChMatrix66<double> D;
            ChMatrix66<double>* a_D = nullptr;

            if (need_vel_grad) {
                ChMatrixDynamic<> dot_x_hh(3, num_nodes);
                this->GetFieldPackedStateBlockDt(melement, data, dot_x_hh, 0);
                l = dot_x_hh * dNde.transpose() * J_x.inverse();
                a_l = &l;
            }
            if (Rpfactor)
                a_D = &D;

            ChFieldData* mp_data = data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr;
            this->material->ComputeTangentModulus(C, a_D, F, a_l, mp_data, &data.element_data);

            ChMatrixDynamic<> B(6, 3 * num_nodes);
            ComputeBImpl(B, dNdX, F);

            H += Kpfactor * (B.transpose() * C * B);

            if (Kpfactor && geometric_stiffness) {
                ChStressTensor<> S_pk2;
                if (has_aux && data.matpoints_data_aux[i_point].has_S && (data.matpoints_data_aux[i_point].F.array() == F.array()).all() &&
                    (!need_vel_grad || (data.matpoints_data_aux[i_point].l.array() == l.array()).all())) {
                    S_pk2 = data.matpoints_data_aux[i_point].S_pk2;
                } else {
                    material->ComputeStress(S_pk2, F, a_l, mp_data, &data.element_data);
                    if (has_aux) {
                        data.matpoints_data_aux[i_point].F = F;
                        data.matpoints_data_aux[i_point].S_pk2 = S_pk2;
                        if (need_vel_grad)
                            data.matpoints_data_aux[i_point].l = l;
                        data.matpoints_data_aux[i_point].has_S = true;
                    }
                }
                ChMatrix33d S;
                S_pk2.ConvertToMatrix(S);
                ChMatrixDynamic<> G = dNdX.transpose() * S * dNdX;
                for (int i = 0; i < G.rows(); i++)
                    for (int j = 0; j < G.cols(); j++)
                        for (int k = 0; k < 3; k++)
                            H(3 * i + k, 3 * j + k) += Kpfactor * G(i, j);
            }

            if (Rpfactor)
                H += Rpfactor * (B.transpose() * D * B);
        }

        if (Mpfactor) {
            double scalar_factor = Mpfactor * this->material->GetDensity();
            for (int i = 0; i < N.cols(); i++) {
                for (int j = 0; j < N.cols(); j++) {
                    double scalar_entry = scalar_factor * N(i) * N(j);
                    int row_start = i * 3;
                    int col_start = (lumped_mass ? i : j) * 3;
                    H(row_start, col_start) += scalar_entry;
                    H(row_start + 1, col_start + 1) += scalar_entry;
                    H(row_start + 2, col_start + 2) += scalar_entry;
                }
            }
        }
    }

    /// Invoked at the end of each time step. If the material has some 
    /// custom handling of auxiliary data (states etc.) it will manage this in ComputeUpdateEndStep()
    virtual void PointUpdateEndStep(std::shared_ptr<ChFieldElement> melement,
        DataPerElement& data,
        const int i_point,
        const double time
    ) override {
        material->ComputeUpdateEndStep(
            data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr,
            &data.element_data,
            time);
        if (i_point < static_cast<int>(data.matpoints_data_aux.size()))
            data.matpoints_data_aux[i_point].has_S = false;
    }

    //
    // INTERFACE to ChPhysicsItem 
    //

    /// Usually not necessary to override ChPhysicsItem because the parent ChFEModelImpl does all needed.
    /// However, HERE WE OVERLOAD THE PARENT IMPLEMENTATION BECAUSE WE MAY ADD AUTOMATIC GRAVITY
    /// PER EACH ELEMENT.
    /// Takes the F force term, scale and adds to R at given offset:
    virtual void IntLoadResidual_F(const unsigned int off,  ///< offset in R residual
        ChVectorDynamic<>& R,    ///< result: the R residual, R += c*F
        const double c           ///< a scaling factor
    ) override {
        // Do usual stuff with computation of R loads
        this->Base::IntLoadResidual_F(off, R, c);

        // Do also gravity, automatic per each element:
        // loads on nodes connected by the elements of the model - here come the internal force vectors!!!
        if (this->automatic_gravity_load) {
            this->LoadAutomaticGravity(R, c);
        }
    }

    /// Utility function that adds gravity force per each element. 
    /// This function can called from the IntLoadResidual_F() function.
    void LoadAutomaticGravity(ChVectorDynamic<>& R,  ///< result: the R residual, R += c*F
                              const double c           ///< a scaling factor
    ) {
        unsigned int i_field = 0; // assume ChFieldDisplacement is the first in the tuple of this model
        int nfield_coords = this->fields[i_field]->GetNumFieldCoordsVelLevel(); // should be 3 anyway

        auto mloadable_uvw = chrono_types::make_shared<ChFieldElementLoadableVolume>(nullptr, this->fields[i_field]);

        fea::ChLoaderGravity mygravity_loader(nullptr, this->material->GetDensity());
        mygravity_loader.SetGravitationalAcceleration(this->gravity_G_acceleration);
        mygravity_loader.SetNumIntPoints(this->num_points_gravity);
        mygravity_loader.SetLoadable(mloadable_uvw);

        for (auto* mel_ptr : this->element_order) {
            auto& mel = *mel_ptr;
            if (auto melement_volume = std::dynamic_pointer_cast<ChFieldElementVolume>(mel.first)) {
                mloadable_uvw->SetElement(melement_volume);
                mygravity_loader.ComputeQ(nullptr, nullptr);
                // Q is contiguous, so must store sparsely in R, per each node 
                unsigned int stride = 0;
                for (unsigned int i_node = 0; i_node < melement_volume->GetNumNodes(); i_node++) {
                    if (ChFieldDataState* mfielddata = dynamic_cast<ChFieldDataState*>(mel.second.nodes_data[i_node][i_field])) {
                        if (!mfielddata->IsFixed()) {
                            R.segment(mfielddata->DataGetOffsetVelLevel(), nfield_coords) += c * mygravity_loader.Q.segment(stride, nfield_coords);
                        }
                        stride += nfield_coords;
                    }
                }
            }
        }
    }


    /// If true, as by default, this mesh will add automatically a gravity load
    /// to all contained elements (that support gravity) using the G value from the ChSystem.
    /// So this saves you from adding many ChLoad<fea::ChLoaderGravity> to all elements.
    void SetAutomaticGravity(bool mg, const ChVector3d G_acc = ChVector3d(0, -9.81, 0), int num_points = 1) {
        automatic_gravity_load = mg;
        num_points_gravity = num_points;
        gravity_G_acceleration = G_acc;
    }

    /// Tell if this mesh will add automatically a gravity load to all contained elements.
    bool GetAutomaticGravity() { return automatic_gravity_load; }

    /// Enable a lumped (diagonal) mass matrix instead of the consistent one (default: consistent).
    /// The mass of a node is the row sum of the consistent mass matrix, i.e. the integral of rho*N_i over
    /// the element, so the total mass, the center of mass and the nodal gravity loads are the same as with the
    /// consistent matrix, while the rotational inertia is somewhat larger (the difference vanishes with mesh
    /// refinement). The lumped matrix has a lower highest frequency, as needed e.g. by explicit penalty contacts.
    /// The row sums are positive for elements with non-negative shape functions, such as the linear
    /// ChFieldElementTetrahedron4 and ChFieldElementHexahedron8, not for higher-order elements.
    void SetLumpedMass(bool lumped) {
        if (lumped_mass != lumped) {
            lumped_mass = lumped;
            this->InvalidateCachedMassMatrices();
        }
    }

    /// Tell if this model uses a lumped (diagonal) mass matrix.
    bool UsingLumpedMass() const { return lumped_mass; }

    /// Enable Simo-Taylor / F-bar mean-dilatation formulation for ChFieldElementHexahedron8 (default: true).
    /// Replaces local dilatation J with the element-averaged dilatation J_bar = (1/V0) * int J dV0
    /// via F_bar = (J_bar / J)^(1/3) * F, eliminating volumetric locking and pressure checkerboarding in
    /// near-incompressible elasticity and elastoplasticity while preserving a symmetric consistent tangent.
    void SetMeanDilatation(bool enable) { mean_dilatation = enable; }

    /// Tell if this model uses mean-dilatation (F-bar) for ChFieldElementHexahedron8.
    bool UsingMeanDilatation() const { return mean_dilatation; }

    /// Enable the geometric (initial stress) part of the tangent stiffness matrix (default: true).
    /// The tangent stiffness K = -dFi/dx is the sum of the material part B' * C * B and of the geometric part
    /// (dN_i/dX' * S * dN_j/dX) * I for the nodes i, j, which depends on the current stress S (with mean dilatation,
    /// all the stress-dependent terms of the F-bar tangent). The complete tangent is needed for the convergence of
    /// Newton iterations and for stress stiffening. Without the geometric part, a linear static analysis about a
    /// prestressed state gives the small-displacement solution, and the material stiffness is available separately,
    /// for example as the reference stiffness of a linearized buckling analysis. The internal forces do not change.
    void SetGeometricStiffness(bool enable) { geometric_stiffness = enable; }

    /// Tell if the tangent stiffness matrix includes the geometric (initial stress) part.
    bool UsingGeometricStiffness() const { return geometric_stiffness; }

    //
    // EXTRACTORS for drawing stuff in postprocessors/visualization:
    //

    /// Extract the unsymmetric F deformation gradient tensor
    class ExtractDeformationGradientF : public ChVisualDataExtractorMatrix33<ExtractDeformationGradientF, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            return fdata->F;
        }
    };

    /// Extract the  C=F^T*F  right Cauchy-Green deformation tensor (should be plotted on material undeformed configuration)
    class ExtractRightCauchyGreenC : public ChVisualDataExtractorMatrix33<ExtractRightCauchyGreenC, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            return fdata->F.transpose() * fdata->F;
        }
    };

    /// Extract the  B=F*F^T left Cauchy-Green deformation tensor (should be plotted on spatial deformed configuration)
    class ExtractLeftCauchyGreenB : public ChVisualDataExtractorMatrix33<ExtractLeftCauchyGreenB, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            return fdata->F * fdata->F.transpose();
        }
    };

    /// Extract the E=1/2(F^T*F - I)  Green-Lagrange strain tensor (should be plotted on material undeformed configuration)
    class ExtractGreenLagrangeStrain : public ChVisualDataExtractorMatrix33<ExtractGreenLagrangeStrain, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            return 0.5 * (fdata->F.transpose() * fdata->F - ChMatrix33d(1));
        }
    };

    /// Extract the e=1/2(I- (F*F^T)^-1)  Euler-Almansi strain tensor (should be plotted on spatial deformed configuration)
    class ExtractEulerAlmansiStrain : public ChVisualDataExtractorMatrix33<ExtractEulerAlmansiStrain, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            return 0.5 * (ChMatrix33d(1) - (fdata->F * fdata->F.transpose()).inverse());
        }
    };

    /// Extract the stress, as 2nd Piola-Kirchhoff tensor (should be plotted on material undeformed configuration)
    class ExtractStress2ndPiolaKirchhoff : public ChVisualDataExtractorMatrix33<ExtractStress2ndPiolaKirchhoff, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            ChMatrix33d S;
            fdata->S_pk2.ConvertToMatrix(S);
            return S;
        }
    };

    /// Extract the stress, as Cauchy true stress tensor (should be plotted on spatial deformed configuration)
    class ExtractStressCauchy : public ChVisualDataExtractorMatrix33<ExtractStressCauchy, ChFieldDataAuxiliaryDeformation, DataAtMaterialpoint> {
        virtual ChMatrix33d ExtractImpl(const ChFieldDataAuxiliaryDeformation* fdata)  const override {
            ChMatrix33d S;
            fdata->S_pk2.ConvertToMatrix(S);
            double det_J = fdata->F.determinant();
            return (1.0/det_J)* fdata->F * S * fdata->F.transpose();
        }
    };

    /// Utility: Compute  B as in  dE = B dx  where dE is variation in Green Lagrange strain (Voigt notation)
    /// and dx is the variation in spatial node coordinates (also works as  dE = B du  with du variation in displacements)
    template <typename DerivedB, typename DerivedD, typename DerivedF>
    static void ComputeBImpl(Eigen::MatrixBase<DerivedB>& B, const Eigen::MatrixBase<DerivedD>& dNdX, const Eigen::MatrixBase<DerivedF>& F) {
        const double F00 = F(0, 0), F10 = F(1, 0), F20 = F(2, 0);
        const double F01 = F(0, 1), F11 = F(1, 1), F21 = F(2, 1);
        const double F02 = F(0, 2), F12 = F(1, 2), F22 = F(2, 2);
        const Eigen::Index n = dNdX.cols();
        for (Eigen::Index i = 0; i < n; ++i) {
            const double g0 = dNdX(0, i);
            const double g1 = dNdX(1, i);
            const double g2 = dNdX(2, i);
            const Eigen::Index c = i * 3;
            B(0, c + 0) = g0 * F00;
            B(0, c + 1) = g0 * F10;
            B(0, c + 2) = g0 * F20;

            B(1, c + 0) = g1 * F01;
            B(1, c + 1) = g1 * F11;
            B(1, c + 2) = g1 * F21;

            B(2, c + 0) = g2 * F02;
            B(2, c + 1) = g2 * F12;
            B(2, c + 2) = g2 * F22;

            B(3, c + 0) = g1 * F02 + g2 * F01;
            B(3, c + 1) = g1 * F12 + g2 * F11;
            B(3, c + 2) = g1 * F22 + g2 * F21;

            B(4, c + 0) = g0 * F02 + g2 * F00;
            B(4, c + 1) = g0 * F12 + g2 * F10;
            B(4, c + 2) = g0 * F22 + g2 * F20;

            B(5, c + 0) = g0 * F01 + g1 * F00;
            B(5, c + 1) = g0 * F11 + g1 * F10;
            B(5, c + 2) = g0 * F21 + g1 * F20;
        }
    }

    static void ComputeB(ChMatrixRef B, ChMatrixConstRef dNdX, ChMatrixConstRef F) {
        if (B.rows() != 6 || B.cols() != 3 * dNdX.cols())
            B.resize(6, 3 * dNdX.cols());
        ComputeBImpl(B, dNdX, F);
    }

protected:
  virtual bool HasConstantMassMatrix() const override { return true; }
  virtual bool SupportsParallelAssembly() const override { return true; }

  void PrecomputeElementReferenceKinematics(std::shared_ptr<ChFieldElement> melement, DataPerElement& data) {
      const int quadorder = melement->GetQuadratureOrder();
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = static_cast<int>(melement->GetNumNodes());
      if (static_cast<int>(data.matpoints_data_aux.size()) != numpoints)
          return;

      ChMatrix33d J_X;
      ChVector3d eta;
      double weight = 0.0;
      for (int q = 0; q < numpoints; ++q) {
          auto& aux = data.matpoints_data_aux[q];
          melement->GetMaterialPointWeight(quadorder, q, weight, eta);
          const double det_J_X = melement->ComputeJ(eta, J_X);
          melement->ComputeJinv(eta, aux.ref_J_X_inv);
          melement->ComputedNde(eta, aux.ref_dNde);
          melement->ComputeN(eta, aux.ref_N);
          aux.ref_eta = eta;
          aux.ref_s = weight * det_J_X;
          aux.ref_dNdX = aux.ref_J_X_inv.transpose() * aux.ref_dNde;
          if (num_nodes <= 8) {
              aux.ref_N_8.leftCols(num_nodes) = aux.ref_N;
              aux.ref_dNde_8.leftCols(num_nodes) = aux.ref_dNde;
              aux.ref_dNdX_8.leftCols(num_nodes) = aux.ref_dNdX;
          }
          aux.has_S = false;
          aux.ref_valid = true;
      }
  }

  template <int N_NODES>
  struct MeanDilatationTypes {
      static constexpr int N_COORDS = (N_NODES == Eigen::Dynamic) ? Eigen::Dynamic : 3 * N_NODES;
      using Mat3N = Eigen::Matrix<double, 3, N_NODES, Eigen::RowMajor>;
      using Vec3N = Eigen::Matrix<double, N_COORDS, 1, Eigen::ColMajor>;
      using Mat6x3N = Eigen::Matrix<double, 6, N_COORDS, Eigen::RowMajor>;
      using Mat3Nx3N = Eigen::Matrix<double, N_COORDS, N_COORDS, Eigen::RowMajor>;
      using MatNN = Eigen::Matrix<double, N_NODES, N_NODES, Eigen::RowMajor>;

      struct Point {
          double s;
          double J;
          double alpha2;
          ChMatrix33d F;
          ChMatrix33d F_bar;
          ChMatrix33d C_bar;
          ChMatrix33d l_q;
          ChMatrix33d l_bar;
          Mat3N m_q;
          Vec3N h_q;
          Vec3N u_q;
          Mat6x3N B_q;
          Mat6x3N B_bar;
      };
  };

  template <int N_NODES, typename PtsArray>
  void ComputeMeanDilatationKinematicsImpl(std::shared_ptr<ChFieldElement> melement,
                                           DataPerElement& data,
                                           bool need_vel_grad,
                                           PtsArray& pts,
                                           double& V0,
                                           double& J_bar,
                                           typename MeanDilatationTypes<N_NODES>::Vec3N& h_bar) {
      using Mat3N = typename MeanDilatationTypes<N_NODES>::Mat3N;

      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = (N_NODES == Eigen::Dynamic) ? static_cast<int>(melement->GetNumNodes()) : N_NODES;
      const int numelcoords = 3 * num_nodes;

      Mat3N x_hh;
      Mat3N dot_x_hh;
      if constexpr (N_NODES == Eigen::Dynamic) {
          x_hh.resize(3, num_nodes);
          if (need_vel_grad)
              dot_x_hh.resize(3, num_nodes);
      }
      for (int a = 0; a < num_nodes; ++a)
          x_hh.col(a) = data.nodes_data[a][0]->State();
      if (need_vel_grad) {
          for (int a = 0; a < num_nodes; ++a)
              dot_x_hh.col(a) = data.nodes_data[a][0]->StateDt();
      }

      V0 = 0.0;
      double V_def = 0.0;
      double V_dot = 0.0;
      h_bar.setZero(numelcoords);

      for (int q = 0; q < numpoints; ++q) {
          auto& pt = pts[q];
          const auto& aux = data.matpoints_data_aux[q];
          pt.s = aux.ref_s;

          ChMatrix33d J_x;
          if constexpr (N_NODES <= 8 && N_NODES != Eigen::Dynamic) {
              J_x.noalias() = x_hh * aux.ref_dNde_8.template leftCols<N_NODES>().transpose();
          } else {
              J_x.noalias() = x_hh * aux.ref_dNde.transpose();
          }
          pt.F.noalias() = J_x * aux.ref_J_X_inv;
          pt.J = pt.F.determinant();

          if constexpr (N_NODES == Eigen::Dynamic) {
              pt.m_q.resize(3, num_nodes);
              pt.h_q.resize(numelcoords);
              pt.u_q.resize(numelcoords);
              pt.B_q.resize(6, numelcoords);
              pt.B_bar.resize(6, numelcoords);
          }

          if (std::isfinite(pt.J) && std::abs(pt.J) > 1e-12 && pt.F.allFinite()) {
              ChMatrix33d F_inv_T = pt.F.inverse().transpose();
              if constexpr (N_NODES <= 8 && N_NODES != Eigen::Dynamic) {
                  pt.m_q.noalias() = F_inv_T * aux.ref_dNdX_8.template leftCols<N_NODES>();
              } else {
                  pt.m_q.noalias() = F_inv_T * aux.ref_dNdX;
              }
              for (int a = 0; a < num_nodes; ++a)
                  pt.h_q.template segment<3>(3 * a) = pt.J * pt.m_q.col(a);

              if (need_vel_grad) {
                  if (dot_x_hh.allFinite()) {
                      if constexpr (N_NODES <= 8 && N_NODES != Eigen::Dynamic) {
                          pt.l_q.noalias() = dot_x_hh * aux.ref_dNde_8.template leftCols<N_NODES>().transpose() * J_x.inverse();
                      } else {
                          pt.l_q.noalias() = dot_x_hh * aux.ref_dNde.transpose() * J_x.inverse();
                      }
                      V_dot += pt.s * pt.J * pt.l_q.trace();
                  } else {
                      pt.l_q.setZero();
                  }
              }
          } else {
              if (!pt.F.allFinite())
                  pt.F.setIdentity();
              if (!std::isfinite(pt.J))
                  pt.J = 0.0;
              pt.m_q.setZero(3, num_nodes);
              pt.h_q.setZero();
              if (need_vel_grad)
                  pt.l_q.setZero();
          }

          V0 += pt.s;
          V_def += pt.s * pt.J;
          h_bar += pt.s * pt.h_q;
      }

      J_bar = V0 > 0.0 ? (V_def / V0) : 1.0;
      if (V0 > 0.0)
          h_bar /= V0;
      else
          h_bar.setZero();
      const bool valid_J_bar = std::isfinite(J_bar) && J_bar > 1e-12;
      const double l_vol_bar = (need_vel_grad && valid_J_bar && std::abs(V_def) > 1e-12 * V0) ? (V_dot / V_def) : 0.0;
      const double inv_J_bar = valid_J_bar ? (1.0 / J_bar) : 0.0;

      for (int q = 0; q < numpoints; ++q) {
          auto& pt = pts[q];
          const auto& aux = data.matpoints_data_aux[q];
          const bool valid_J = valid_J_bar && std::isfinite(pt.J) && pt.J > 1e-12;
          const double alpha = valid_J ? std::cbrt(J_bar * (1.0 / pt.J)) : 1.0;
          pt.alpha2 = alpha * alpha;
          pt.F_bar = alpha * pt.F;

          if (need_vel_grad) {
              pt.l_bar = pt.l_q + ((l_vol_bar - pt.l_q.trace()) / 3.0) * ChMatrix33d::Identity();
          }

          if constexpr (N_NODES <= 8 && N_NODES != Eigen::Dynamic) {
              ComputeBImpl(pt.B_q, aux.ref_dNdX_8.template leftCols<N_NODES>(), pt.F);
          } else {
              ComputeBImpl(pt.B_q, aux.ref_dNdX, pt.F);
          }
          if (valid_J)
              pt.u_q = h_bar * inv_J_bar - pt.h_q * (1.0 / pt.J);
          else
              pt.u_q.setZero(numelcoords);

          pt.C_bar.noalias() = pt.F_bar.transpose() * pt.F_bar;
          ChStrainEngTensor<> C_bar_voigt;
          C_bar_voigt.ConvertFromMatrix(pt.C_bar);
          pt.B_bar.noalias() = pt.alpha2 * pt.B_q + (1.0 / 3.0) * (C_bar_voigt * pt.u_q.transpose());
      }
  }

  template <int N_NODES, typename PtsArray>
  void ElementComputeInternalLoadsMeanDilatationImpl(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChVectorDynamic<>& Fi, PtsArray& pts) {
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = (N_NODES == Eigen::Dynamic) ? static_cast<int>(melement->GetNumNodes()) : N_NODES;
      const int numelcoords = 3 * num_nodes;
      Fi.setZero(numelcoords);

      const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();
      double V0 = 0.0;
      double J_bar = 1.0;
      typename MeanDilatationTypes<N_NODES>::Vec3N h_bar;
      ComputeMeanDilatationKinematicsImpl<N_NODES>(melement, data, need_vel_grad, pts, V0, J_bar, h_bar);

      for (int q = 0; q < numpoints; ++q) {
          ChStressTensor<> S_bar;
          material->ComputeStress(S_bar, pts[q].F_bar, need_vel_grad ? &pts[q].l_bar : nullptr, data.matpoints_data.size() ? data.matpoints_data[q].get() : nullptr,
                                  &data.element_data);

          Fi.noalias() -= (pts[q].B_bar.transpose() * S_bar) * pts[q].s;

          auto& aux = data.matpoints_data_aux[q];
          aux.F = pts[q].F_bar;
          aux.S_pk2 = S_bar;
          if (need_vel_grad)
              aux.l = pts[q].l_bar;
          aux.has_S = true;
      }
  }

  template <int N_NODES, typename PtsArray>
  void ElementComputeKRMmatricesMeanDilatationImpl(std::shared_ptr<ChFieldElement> melement,
                                                   DataPerElement& data,
                                                   ChMatrixRef H,
                                                   double Kfactor,
                                                   double Rfactor,
                                                   double Mfactor,
                                                   PtsArray& pts) {
      using Vec3N = typename MeanDilatationTypes<N_NODES>::Vec3N;
      using Mat3Nx3N = typename MeanDilatationTypes<N_NODES>::Mat3Nx3N;
      using MatNN = typename MeanDilatationTypes<N_NODES>::MatNN;

      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = (N_NODES == Eigen::Dynamic) ? static_cast<int>(melement->GetNumNodes()) : N_NODES;
      const int numelcoords = 3 * num_nodes;

      Mat3Nx3N H_loc;
      H_loc.setZero(numelcoords, numelcoords);

      const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();
      double V0 = 0.0;
      double J_bar = 1.0;
      Vec3N h_bar;
      ComputeMeanDilatationKinematicsImpl<N_NODES>(melement, data, need_vel_grad, pts, V0, J_bar, h_bar);

      double Lambda = 0.0;
      ChMatrix66<double> C_bar;
      ChMatrix66<double> D_bar;
      ChMatrix66<double>* a_D = (Rfactor || need_vel_grad) ? &D_bar : nullptr;

      MatNN G;
      Vec3N b_S;
      Vec3N w_u;
      if constexpr (N_NODES == Eigen::Dynamic) {
          G.resize(num_nodes, num_nodes);
          b_S.resize(numelcoords);
          w_u.resize(numelcoords);
      }

      const bool use_cached_M = (Mfactor != 0.0 && data.M_cached_valid);

      for (int q = 0; q < numpoints; ++q) {
          auto& pt = pts[q];
          auto& aux = data.matpoints_data_aux[q];
          ChFieldData* mp_data = data.matpoints_data.size() ? data.matpoints_data[q].get() : nullptr;
          ChMatrix33d* a_l = need_vel_grad ? &pt.l_bar : nullptr;

          this->material->ComputeTangentModulus(C_bar, a_D, pt.F_bar, a_l, mp_data, &data.element_data);

          if (Kfactor)
              H_loc.noalias() += (Kfactor * pt.s) * (pt.B_bar.transpose() * C_bar * pt.B_bar);

          // All the other terms of the F-bar tangent are proportional to the stress (geometric stiffness)
          if (Kfactor && geometric_stiffness) {
              ChStressTensor<> S_bar;
              if (aux.has_S && (aux.F.array() == pt.F_bar.array()).all() && (!need_vel_grad || (aux.l.array() == pt.l_bar.array()).all())) {
                  S_bar = aux.S_pk2;
              } else {
                  material->ComputeStress(S_bar, pt.F_bar, a_l, mp_data, &data.element_data);
                  aux.F = pt.F_bar;
                  aux.S_pk2 = S_bar;
                  if (need_vel_grad)
                      aux.l = pt.l_bar;
                  aux.has_S = true;
              }
              ChMatrix33d S_mat;
              S_bar.ConvertToMatrix(S_mat);

              if constexpr (N_NODES <= 8 && N_NODES != Eigen::Dynamic) {
                  const auto dNdX_sub = aux.ref_dNdX_8.template leftCols<N_NODES>();
                  G.noalias() = dNdX_sub.transpose() * S_mat * dNdX_sub;
              } else {
                  G.noalias() = aux.ref_dNdX.transpose() * S_mat * aux.ref_dNdX;
              }
              const double c_geo = Kfactor * pt.s * pt.alpha2;
              for (int i = 0; i < num_nodes; i++) {
                  for (int j = 0; j < num_nodes; j++) {
                      const double g_ij = c_geo * G(i, j);
                      H_loc(3 * i + 0, 3 * j + 0) += g_ij;
                      H_loc(3 * i + 1, 3 * j + 1) += g_ij;
                      H_loc(3 * i + 2, 3 * j + 2) += g_ij;
                  }
              }

              const double lambda_q = (1.0 / 3.0) * pt.C_bar.cwiseProduct(S_mat).sum();
              Lambda += pt.s * lambda_q;

              b_S.noalias() = pt.B_q.transpose() * S_bar;
              const double ks = Kfactor * pt.s;
              w_u.noalias() = (ks * (2.0 / 3.0) * pt.alpha2) * b_S + (ks * (1.0 / 3.0) * lambda_q) * pt.u_q;
              H_loc.noalias() += w_u * pt.u_q.transpose() + pt.u_q * w_u.transpose();

              const double c_lam = ks * lambda_q;
              for (int a = 0; a < num_nodes; ++a) {
                  const double ma0 = pt.m_q(0, a), ma1 = pt.m_q(1, a), ma2 = pt.m_q(2, a);
                  const int ra = 3 * a;
                  for (int b = 0; b < num_nodes; ++b) {
                      const double mb0 = c_lam * pt.m_q(0, b);
                      const double mb1 = c_lam * pt.m_q(1, b);
                      const double mb2 = c_lam * pt.m_q(2, b);
                      const int cb = 3 * b;
                      H_loc(ra + 0, cb + 0) += mb0 * ma0;
                      H_loc(ra + 0, cb + 1) += mb0 * ma1;
                      H_loc(ra + 0, cb + 2) += mb0 * ma2;
                      H_loc(ra + 1, cb + 0) += mb1 * ma0;
                      H_loc(ra + 1, cb + 1) += mb1 * ma1;
                      H_loc(ra + 1, cb + 2) += mb1 * ma2;
                      H_loc(ra + 2, cb + 0) += mb2 * ma0;
                      H_loc(ra + 2, cb + 1) += mb2 * ma1;
                      H_loc(ra + 2, cb + 2) += mb2 * ma2;
                  }
              }
          }

          if (Rfactor) {
              H_loc.noalias() += (Rfactor * pt.s) * (pt.B_bar.transpose() * D_bar * pt.B_bar);
          }

          if (Mfactor && !use_cached_M) {
              const double scalar_factor = Mfactor * pt.s * this->material->GetDensity();
              for (int i = 0; i < num_nodes; i++) {
                  const double Ni = (N_NODES <= 8 && N_NODES != Eigen::Dynamic) ? aux.ref_N_8(i) : aux.ref_N(i);
                  const double s_Ni = scalar_factor * Ni;
                  const int row_start = i * 3;
                  for (int j = 0; j < num_nodes; j++) {
                      const double Nj = (N_NODES <= 8 && N_NODES != Eigen::Dynamic) ? aux.ref_N_8(j) : aux.ref_N(j);
                      const double scalar_entry = s_Ni * Nj;
                      const int col_start = (lumped_mass ? i : j) * 3;
                      H_loc(row_start, col_start) += scalar_entry;
                      H_loc(row_start + 1, col_start + 1) += scalar_entry;
                      H_loc(row_start + 2, col_start + 2) += scalar_entry;
                  }
              }
          }
      }

      if (Kfactor && geometric_stiffness && std::isfinite(J_bar) && J_bar > 1e-12 && std::isfinite(Lambda)) {
          Mat3Nx3N H_bar;
          H_bar.setZero(numelcoords, numelcoords);
          const double inv_V0 = 1.0 / V0;
          for (int q = 0; q < numpoints; ++q) {
              const double wJ = pts[q].s * pts[q].J * inv_V0;
              for (int a = 0; a < num_nodes; ++a) {
                  const double ma0 = pts[q].m_q(0, a), ma1 = pts[q].m_q(1, a), ma2 = pts[q].m_q(2, a);
                  const int ra = 3 * a;
                  for (int b = a + 1; b < num_nodes; ++b) {
                      const double mb0 = pts[q].m_q(0, b), mb1 = pts[q].m_q(1, b), mb2 = pts[q].m_q(2, b);
                      const int cb = 3 * b;
                      const double d01 = wJ * (ma0 * mb1 - mb0 * ma1);
                      const double d02 = wJ * (ma0 * mb2 - mb0 * ma2);
                      const double d12 = wJ * (ma1 * mb2 - mb1 * ma2);
                      H_bar(ra + 0, cb + 1) += d01;
                      H_bar(ra + 1, cb + 0) -= d01;
                      H_bar(ra + 0, cb + 2) += d02;
                      H_bar(ra + 2, cb + 0) -= d02;
                      H_bar(ra + 1, cb + 2) += d12;
                      H_bar(ra + 2, cb + 1) -= d12;
                  }
              }
          }
          const double c_Hbar = Kfactor * Lambda / J_bar;
          for (int a = 0; a < num_nodes; ++a) {
              const int ra = 3 * a;
              for (int b = a + 1; b < num_nodes; ++b) {
                  const int cb = 3 * b;
                  const double h01 = c_Hbar * H_bar(ra + 0, cb + 1);
                  const double h02 = c_Hbar * H_bar(ra + 0, cb + 2);
                  const double h12 = c_Hbar * H_bar(ra + 1, cb + 2);
                  H_loc(ra + 0, cb + 1) += h01;
                  H_loc(ra + 1, cb + 0) -= h01;
                  H_loc(ra + 0, cb + 2) += h02;
                  H_loc(ra + 2, cb + 0) -= h02;
                  H_loc(ra + 1, cb + 2) += h12;
                  H_loc(ra + 2, cb + 1) -= h12;
                  H_loc(cb + 1, ra + 0) += h01;
                  H_loc(cb + 0, ra + 1) -= h01;
                  H_loc(cb + 2, ra + 0) += h02;
                  H_loc(cb + 0, ra + 2) -= h02;
                  H_loc(cb + 2, ra + 1) += h12;
                  H_loc(cb + 1, ra + 2) -= h12;
              }
          }
          H_loc.noalias() -= (Kfactor * Lambda / (J_bar * J_bar)) * (h_bar * h_bar.transpose());
      }

      if (use_cached_M) {
          H_loc.noalias() += Mfactor * data.M_cached;
      }

      H = H_loc;
  }

  void ElementComputeInternalLoadsMeanDilatation(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChVectorDynamic<>& Fi) {
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = static_cast<int>(melement->GetNumNodes());
      if (num_nodes == 8 && numpoints <= 8) {
          std::array<typename MeanDilatationTypes<8>::Point, 8> pts;
          ElementComputeInternalLoadsMeanDilatationImpl<8>(melement, data, Fi, pts);
      } else {
          thread_local std::vector<typename MeanDilatationTypes<Eigen::Dynamic>::Point> pts_tl;
          pts_tl.resize(numpoints);
          ElementComputeInternalLoadsMeanDilatationImpl<Eigen::Dynamic>(melement, data, Fi, pts_tl);
      }
  }

  void ElementComputeKRMmatricesMeanDilatation(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChMatrixRef H, double Kfactor, double Rfactor, double Mfactor) {
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = static_cast<int>(melement->GetNumNodes());
      if (num_nodes == 8 && numpoints <= 8) {
          std::array<typename MeanDilatationTypes<8>::Point, 8> pts;
          ElementComputeKRMmatricesMeanDilatationImpl<8>(melement, data, H, Kfactor, Rfactor, Mfactor, pts);
      } else {
          thread_local std::vector<typename MeanDilatationTypes<Eigen::Dynamic>::Point> pts_tl;
          pts_tl.resize(numpoints);
          ElementComputeKRMmatricesMeanDilatationImpl<Eigen::Dynamic>(melement, data, H, Kfactor, Rfactor, Mfactor, pts_tl);
      }
  }

    /// Get the material of the model.
    virtual std::shared_ptr<ChMaterial> GetMaterial() override {
        return material;
    };

    bool automatic_gravity_load;
    int num_points_gravity;
    ChVector3d gravity_G_acceleration;
    bool lumped_mass = false;
    bool mean_dilatation = true;
    bool geometric_stiffness = true;
};



/// @} chrono_fea

}  // end namespace fea

}  // end namespace chrono

#endif
