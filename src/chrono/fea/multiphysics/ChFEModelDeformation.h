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
    ChMatrix33d F;  /// deformation gradient tensor - can be used to plot Green-Lagrange etc. 
    ChStressTensor<> S_pk2; /// stress as 2nd Piola-Kirchhoff stress tensor in Voigt notation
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

    /// Computes the internal loads Fi for a given finite element.
    /// Uses Simo-Taylor / F-bar mean-dilatation (Q1P0) for ChFieldElementHexahedron8 when enabled
    /// (with multi-point quadrature) to avoid volumetric locking in near-incompressible regimes.
    virtual void ElementComputeInternalLoads(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChVectorDynamic<>& Fi) override {
        if (mean_dilatation && melement->GetNumMaterialPoints() > 1 && dynamic_cast<const ChFieldElementHexahedron8*>(melement.get())) {
            ElementComputeInternalLoadsMeanDilatation(melement, data, Fi);
            return;
        }
        this->Base::ElementComputeInternalLoads(melement, data, Fi);
    }

    /// Computes tangent matrix H = Mfactor*M + Rfactor*R + Kfactor*K for a given finite element.
    /// Uses the symmetric consistent F-bar tangent for ChFieldElementHexahedron8 when mean-dilatation is enabled.
    virtual void ElementComputeKRMmatrices(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChMatrixRef H, double Kfactor, double Rfactor = 0, double Mfactor = 0)
        override {
        if (mean_dilatation && (Kfactor != 0 || Rfactor != 0) && melement->GetNumMaterialPoints() > 1 && dynamic_cast<const ChFieldElementHexahedron8*>(melement.get())) {
            ElementComputeKRMmatricesMeanDilatation(melement, data, H, Kfactor, Rfactor, Mfactor);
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
        // Compute shape functions N at eta, and their material derivatives
        ChMatrixDynamic<> dNdX;
        ChRowVectorDynamic<> N;
        melement->ComputedNdX(eta, dNdX);
        melement->ComputeN(eta, N);

        // Compute the matrix  x_hh = [x1|x2|x3|x4..] with discrete values of spatial positions at nodes
        ChMatrixDynamic<> x_hh(3, melement->GetNumNodes());
        this->GetFieldPackedStateBlock(melement, data, x_hh, 0);

        ChMatrixDynamic<> dNde;
        melement->ComputedNde(eta, dNde);

        // F deformation tensor = J_x * J_X^{-1}
        //   J_X: already available via element->ComputeJ()
        //   J_x: compute via   [x1|x2|x3|x4..]*dNde'

        ChMatrix33d J_X_inv;
        melement->ComputeJinv(eta, J_X_inv);

        ChMatrix33d J_x = x_hh * dNde.transpose();

        ChMatrix33d F = J_x * J_X_inv;

        ChMatrix33d l;
        ChMatrix33d* a_l = nullptr;
        if (material->IsSpatialVelocityGradientNeeded()) {
            ChMatrixDynamic<> dot_x_hh(3, melement->GetNumNodes());
            this->GetFieldPackedStateBlockDt(melement, data, dot_x_hh, 0); // dot_x_hh = [v1 | v2 | v3 | v4..]
            l = dot_x_hh * dNde.transpose() * J_x.inverse();
            a_l = &l;
        }

        // Compute  2nd Piola-Kirchhoff tensor S_pk2 in Voigt notation using the constitutive relation of material
        ChStressTensor<> S_pk2;
        material->ComputeStress(S_pk2,
            F,
            a_l,
            data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr,
            &data.element_data);

        ChMatrixDynamic<> B(6, 3 * melement->GetNumNodes());
        ChFEModelDeformation::ComputeB(B, dNdX, F);

        // We have:             Fi = - sum (B' * S * w * |J|)
        // so here we compute  Fi += - B' * S * s
        Fi += -(B.transpose() * S_pk2) * s;

        // Store auxiliary data in material point data (ex. for postprocessing). This is 
        // the F tensor in ChFieldDataAuxiliaryDeformation, the auxiliary data per each quadrature point required by model.
        data.matpoints_data_aux[i_point].F = F;
        data.matpoints_data_aux[i_point].S_pk2 = S_pk2;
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
        ChMatrixDynamic<> dNdX;
        ChRowVectorDynamic<> N;
        melement->ComputedNdX(eta, dNdX);
        melement->ComputeN(eta, N);

        ChMatrixDynamic<> x_hh(3, melement->GetNumNodes());   // x_hh = [x1 | x2 | x3 | x4..]
        this->GetFieldPackedStateBlock(melement, data, x_hh, 0);

        ChMatrixDynamic<> dNde;
        melement->ComputedNde(eta, dNde);

        // F deformation tensor = J_x * J_X^{-1}
        //   J_X: already available via element->ComputeJ()
        //   J_x: compute via   [x1|x2|x3|x4..]*dNde'

        ChMatrix33d J_X_inv;
        melement->ComputeJinv(eta, J_X_inv);

        ChMatrix33d J_x = x_hh * dNde.transpose();

        ChMatrix33d F = J_x * J_X_inv;


        // K  matrix 
        // K = sum (B' * C * B  * w * |J|)  
        if (Kpfactor || Rpfactor) {

            ChMatrix33d l;
            ChMatrix33d* a_l = nullptr;
            ChMatrix66<double> C;
            ChMatrix66<double> D;
            ChMatrix66<double>* a_D = nullptr;

            if (material->IsSpatialVelocityGradientNeeded()) {
                ChMatrixDynamic<> dot_x_hh(3, melement->GetNumNodes());
                this->GetFieldPackedStateBlockDt(melement, data, dot_x_hh, 0);  // dot_x_hh = [v1 | v2 | v3 | v4..]
                l = dot_x_hh * dNde.transpose() * J_x.inverse();
                a_l = &l;
            }
            if (Rpfactor)
                a_D = &D;

            // Compute tangent modulus C (assumed: dS=[C]dE with P  2nd Piola-Kirchhoff, E Green-Lagrange)
            // and, in case of viscosity etc, also the damping tangent D (assumed: dS=[D]dE_dot)
            this->material->ComputeTangentModulus(C, a_D,
                F,
                a_l,
                data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr,
                &data.element_data);

            ChMatrixDynamic<> B(6, 3 * melement->GetNumNodes());
            ChFEModelDeformation::ComputeB(B, dNdX, F);

            H += Kpfactor * (B.transpose() * C * B);

            // Geometric (initial stress) stiffness, from the dependence of B on F in Fi = - sum (B' * S * w * |J|):
            // K_geo = (dN_i/dX' * S * dN_j/dX) * I for the nodes i, j, with S at the same F as the internal loads.
            if (Kpfactor) {
                ChStressTensor<> S_pk2;
                material->ComputeStress(S_pk2, F, a_l, data.matpoints_data.size() ? data.matpoints_data[i_point].get() : nullptr, &data.element_data);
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

        // M  matrix : consistent mass matrix:   
        // M = sum (N' * rho * N * w * |J|)
        if (Mpfactor) {
            // If we had the "3 rows" form of the shape function matrix, say N_ where N_=[N(1)*I, N(2)*I, ], it would be
            //   M = sum (N_' * rho * N_ * w * |J|)     that is simply:
            //   H += (Mpfactor * this->material->GetDensity()) * (N_.transpose() * N_);
            // But the N_ matrix would be very sparse, so to speedup computation we unroll it and do:
            double scalar_factor = Mpfactor * this->material->GetDensity();
            for (int i = 0; i < N.cols(); i++) {
                for (int j = 0; j < N.cols(); j++) {
                    // Compute the scalar entry for the 8x8 scalar mass matrix
                    double scalar_entry = scalar_factor * N(i) * N(j);
                    int row_start = i * 3;
                    // with lumped mass, the row sums of the consistent mass matrix go to the diagonal
                    int col_start = (lumped_mass ? i : j) * 3;
                    H(row_start, col_start) += scalar_entry; // xx
                    H(row_start + 1, col_start + 1) += scalar_entry; // yy  
                    H(row_start + 2, col_start + 2) += scalar_entry; // zz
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
    void SetLumpedMass(bool lumped) { lumped_mass = lumped; }

    /// Tell if this model uses a lumped (diagonal) mass matrix.
    bool UsingLumpedMass() const { return lumped_mass; }

    /// Enable Simo-Taylor / F-bar mean-dilatation formulation for ChFieldElementHexahedron8 (default: true).
    /// Replaces local dilatation J with the element-averaged dilatation J_bar = (1/V0) * int J dV0
    /// via F_bar = (J_bar / J)^(1/3) * F, eliminating volumetric locking and pressure checkerboarding in
    /// near-incompressible elasticity and elastoplasticity while preserving a symmetric consistent tangent.
    void SetMeanDilatation(bool enable) { mean_dilatation = enable; }

    /// Tell if this model uses mean-dilatation (F-bar) for ChFieldElementHexahedron8.
    bool UsingMeanDilatation() const { return mean_dilatation; }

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
    static void ComputeB(ChMatrixRef B, ChMatrixConstRef dNdX, ChMatrixConstRef F) {
        B.resize(6, 3 * dNdX.cols());
        B.setZero();
        for (int i = 0; i < dNdX.cols(); ++i) {
            // g = ∇₀ N_i = J_X⁻¹ ∇_ξ N_i = dNdX(:, i)
            //                          g₁* [F₁₁, F₂₁, F₃₁]
            B.block<1, 3>(0, i * 3) = dNdX(0, i) * F.block<3, 1>(0, 0).transpose();
            //                          g₂* [F₁₂, F₂₂, F₃₂]
            B.block<1, 3>(1, i * 3) = dNdX(1, i) * F.block<3, 1>(0, 1).transpose();
            //                          g₃* [F₁₃, F₂₃, F₃₃]
            B.block<1, 3>(2, i * 3) = dNdX(2, i) * F.block<3, 1>(0, 2).transpose();
            //                          g₂* [F₁₃, F₂₃, F₃₃]                             + g₃ * [F₁₂, F₂₂, F₃₂]
            B.block<1, 3>(3, i * 3) = dNdX(1, i) * F.block<3, 1>(0, 2).transpose() + dNdX(2, i) * F.block<3, 1>(0, 1).transpose();
            //                          g₁* [F₁₃, F₂₃, F₃₃]                             + g₃ * [F₁₁, F₂₁, F₃₁]
            B.block<1, 3>(4, i * 3) = dNdX(0, i) * F.block<3, 1>(0, 2).transpose() + dNdX(2, i) * F.block<3, 1>(0, 0).transpose();
            //                          g₁* [F₁₂, F₂₂, F₃₂]                             + g₂ * [F₁₁, F₂₁, F₃₁]
            B.block<1, 3>(5, i * 3) = dNdX(0, i) * F.block<3, 1>(0, 1).transpose() + dNdX(1, i) * F.block<3, 1>(0, 0).transpose();
        }
    }

protected:
  struct MeanDilatationPoint {
      double s;
      double J;
      double alpha2;
      ChRowVectorDynamic<> N;
      ChMatrixDynamic<> dNdX;
      ChMatrix33d F;
      ChMatrix33d F_bar;
      ChMatrix33d C_bar;
      ChMatrix33d l_q;
      ChMatrix33d l_bar;
      ChMatrixDynamic<> m_q;
      ChVectorDynamic<> h_q;
      ChVectorDynamic<> u_q;
      ChMatrixDynamic<> B_q;
      ChMatrixDynamic<> B_bar;
  };

  void ComputeMeanDilatationKinematics(std::shared_ptr<ChFieldElement> melement,
                                       DataPerElement& data,
                                       bool need_vel_grad,
                                       bool need_mass_N,
                                       std::vector<MeanDilatationPoint>& pts,
                                       double& V0,
                                       double& J_bar,
                                       ChVectorDynamic<>& h_bar) {
      const int quadorder = melement->GetQuadratureOrder();
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = static_cast<int>(melement->GetNumNodes());
      const int numelcoords = 3 * num_nodes;

      ChMatrixDynamic<> x_hh(3, num_nodes);
      this->GetFieldPackedStateBlock(melement, data, x_hh, 0);

      ChMatrixDynamic<> dot_x_hh;
      if (need_vel_grad) {
          dot_x_hh.resize(3, num_nodes);
          this->GetFieldPackedStateBlockDt(melement, data, dot_x_hh, 0);
      }

      pts.resize(numpoints);
      V0 = 0.0;
      double V_def = 0.0;
      double V_dot = 0.0;
      h_bar.setZero(numelcoords);

      ChMatrixDynamic<> dNde;
      ChMatrix33d J_X_inv;
      ChVector3d eta;
      double weight = 0.0;

      for (int q = 0; q < numpoints; ++q) {
          MeanDilatationPoint& pt = pts[q];
          melement->GetMaterialPointWeight(quadorder, q, weight, eta);
          melement->ComputedNde(eta, dNde);
          double det_J_X = melement->ComputeJinv(eta, J_X_inv);
          pt.s = weight * det_J_X;
          pt.dNdX = J_X_inv.transpose() * dNde;
          if (need_mass_N)
              melement->ComputeN(eta, pt.N);

          ChMatrix33d J_x = x_hh * dNde.transpose();
          pt.F = J_x * J_X_inv;
          pt.J = pt.F.determinant();

          pt.h_q.resize(numelcoords);
          if (std::isfinite(pt.J) && std::abs(pt.J) > 1e-12 && pt.F.allFinite()) {
              ChMatrix33d F_inv_T = pt.F.inverse().transpose();
              pt.m_q = F_inv_T * pt.dNdX;
              for (int a = 0; a < num_nodes; ++a)
                  pt.h_q.segment<3>(3 * a) = pt.J * pt.m_q.col(a);

              if (need_vel_grad) {
                  if (dot_x_hh.allFinite()) {
                      pt.l_q = dot_x_hh * dNde.transpose() * J_x.inverse();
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

      for (int q = 0; q < numpoints; ++q) {
          MeanDilatationPoint& pt = pts[q];
          const bool valid_J = valid_J_bar && std::isfinite(pt.J) && pt.J > 1e-12;
          const double alpha = valid_J ? std::cbrt(J_bar / pt.J) : 1.0;
          pt.alpha2 = alpha * alpha;
          pt.F_bar = alpha * pt.F;

          if (need_vel_grad) {
              pt.l_bar = pt.l_q + ((l_vol_bar - pt.l_q.trace()) / 3.0) * ChMatrix33d::Identity();
          }

          pt.B_q.resize(6, numelcoords);
          ChFEModelDeformation::ComputeB(pt.B_q, pt.dNdX, pt.F);
          if (valid_J)
              pt.u_q = h_bar / J_bar - pt.h_q / pt.J;
          else
              pt.u_q.setZero(numelcoords);

          pt.C_bar = pt.F_bar.transpose() * pt.F_bar;
          ChStrainEngTensor<> C_bar_voigt;
          C_bar_voigt.ConvertFromMatrix(pt.C_bar);
          pt.B_bar = pt.alpha2 * pt.B_q + (1.0 / 3.0) * (C_bar_voigt * pt.u_q.transpose());
      }
  }

  void ElementComputeInternalLoadsMeanDilatation(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChVectorDynamic<>& Fi) {
      const int numpoints = melement->GetNumMaterialPoints();
      const int numelcoords = this->GetNumPerNodeCoordsVelLevel() * melement->GetNumNodes();
      Fi.setZero(numelcoords);

      const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();
      std::vector<MeanDilatationPoint> pts;
      double V0 = 0.0;
      double J_bar = 1.0;
      ChVectorDynamic<> h_bar;
      ComputeMeanDilatationKinematics(melement, data, need_vel_grad, false, pts, V0, J_bar, h_bar);

      for (int q = 0; q < numpoints; ++q) {
          ChStressTensor<> S_bar;
          material->ComputeStress(S_bar, pts[q].F_bar, need_vel_grad ? &pts[q].l_bar : nullptr, data.matpoints_data.size() ? data.matpoints_data[q].get() : nullptr,
                                  &data.element_data);

          Fi += -(pts[q].B_bar.transpose() * S_bar) * pts[q].s;

          data.matpoints_data_aux[q].F = pts[q].F_bar;
          data.matpoints_data_aux[q].S_pk2 = S_bar;
      }
  }

  void ElementComputeKRMmatricesMeanDilatation(std::shared_ptr<ChFieldElement> melement, DataPerElement& data, ChMatrixRef H, double Kfactor, double Rfactor, double Mfactor) {
      const int numpoints = melement->GetNumMaterialPoints();
      const int num_nodes = static_cast<int>(melement->GetNumNodes());
      const int numelcoords = 3 * num_nodes;
      H.setZero();

      const bool need_vel_grad = material->IsSpatialVelocityGradientNeeded();
      std::vector<MeanDilatationPoint> pts;
      double V0 = 0.0;
      double J_bar = 1.0;
      ChVectorDynamic<> h_bar;
      ComputeMeanDilatationKinematics(melement, data, need_vel_grad, Mfactor != 0, pts, V0, J_bar, h_bar);

      double Lambda = 0.0;
      ChMatrix66<double> C_bar;
      ChMatrix66<double> D_bar;
      ChMatrix66<double>* a_D = (Rfactor || need_vel_grad) ? &D_bar : nullptr;

      for (int q = 0; q < numpoints; ++q) {
          MeanDilatationPoint& pt = pts[q];
          ChFieldData* mp_data = data.matpoints_data.size() ? data.matpoints_data[q].get() : nullptr;
          ChMatrix33d* a_l = need_vel_grad ? &pt.l_bar : nullptr;

          this->material->ComputeTangentModulus(C_bar, a_D, pt.F_bar, a_l, mp_data, &data.element_data);

          if (Kfactor) {
              H += (Kfactor * pt.s) * (pt.B_bar.transpose() * C_bar * pt.B_bar);

              ChStressTensor<> S_bar;
              material->ComputeStress(S_bar, pt.F_bar, a_l, mp_data, &data.element_data);
              ChMatrix33d S_mat;
              S_bar.ConvertToMatrix(S_mat);

              ChMatrixDynamic<> G = pt.dNdX.transpose() * S_mat * pt.dNdX;
              for (int i = 0; i < G.rows(); i++)
                  for (int j = 0; j < G.cols(); j++)
                      for (int k = 0; k < 3; k++)
                          H(3 * i + k, 3 * j + k) += Kfactor * pt.s * pt.alpha2 * G(i, j);

              const double lambda_q = (1.0 / 3.0) * pt.C_bar.cwiseProduct(S_mat).sum();
              Lambda += pt.s * lambda_q;

              ChVectorDynamic<> b_S = pt.B_q.transpose() * S_bar;
              H += (Kfactor * pt.s) * ((2.0 / 3.0) * pt.alpha2 * (b_S * pt.u_q.transpose() + pt.u_q * b_S.transpose()) + (2.0 / 3.0) * lambda_q * (pt.u_q * pt.u_q.transpose()));

              for (int a = 0; a < num_nodes; ++a)
                  for (int b = 0; b < num_nodes; ++b)
                      H.block<3, 3>(3 * a, 3 * b) += (Kfactor * pt.s * lambda_q) * (pt.m_q.col(b) * pt.m_q.col(a).transpose());
          }

          if (Rfactor) {
              H += (Rfactor * pt.s) * (pt.B_bar.transpose() * D_bar * pt.B_bar);
          }

          if (Mfactor) {
              double scalar_factor = Mfactor * pt.s * this->material->GetDensity();
              for (int i = 0; i < pt.N.cols(); i++) {
                  for (int j = 0; j < pt.N.cols(); j++) {
                      double scalar_entry = scalar_factor * pt.N(i) * pt.N(j);
                      int row_start = i * 3;
                      int col_start = (lumped_mass ? i : j) * 3;
                      H(row_start, col_start) += scalar_entry;
                      H(row_start + 1, col_start + 1) += scalar_entry;
                      H(row_start + 2, col_start + 2) += scalar_entry;
                  }
              }
          }
      }

      if (Kfactor && std::isfinite(J_bar) && J_bar > 1e-12 && std::isfinite(Lambda)) {
          ChMatrixDynamic<> H_bar(numelcoords, numelcoords);
          H_bar.setZero();
          for (int q = 0; q < numpoints; ++q) {
              const double wJ = pts[q].s * pts[q].J / V0;
              for (int a = 0; a < num_nodes; ++a) {
                  for (int b = 0; b < num_nodes; ++b) {
                      H_bar.block<3, 3>(3 * a, 3 * b) += wJ * (pts[q].m_q.col(a) * pts[q].m_q.col(b).transpose() - pts[q].m_q.col(b) * pts[q].m_q.col(a).transpose());
                  }
              }
          }
          H += (Kfactor * Lambda) * (H_bar / J_bar - (h_bar * h_bar.transpose()) / (J_bar * J_bar));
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
};



/// @} chrono_fea

}  // end namespace fea

}  // end namespace chrono

#endif
