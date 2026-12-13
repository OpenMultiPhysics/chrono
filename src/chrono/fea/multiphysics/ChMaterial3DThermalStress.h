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

#ifndef CHMATERIAL3DTHERMALSTRESS_H
#define CHMATERIAL3DTHERMALSTRESS_H

#include <vector>

#include "chrono/fea/multiphysics/ChMaterial3DStress.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermal.h"


namespace chrono {
namespace fea {

// Forward:
class ChFieldData;


/// @addtogroup chrono_fea
/// @{


/// Material for coupled thermal and stress problems, ex thermoelasticity. This is 
/// implemented here as a composition of two distinct materials, one for the 3D heat 
/// problem, which is independent on stress state and which we recycle from the usual
/// ChMaterial3DThermal, and a one for the 3D stress problem, which could be one of the
/// many ChMaterial3DStress classes, ex. StVenant or Mooney-Rivlin or Ogden etc.

class ChApi ChMaterial3DThermalStress : public ChMaterial3DDensity {
  public:
    /// Interpretation of a temperature-dependent thermal expansion coefficient table.
    enum class AlphaTableMode {
        TANGENT,  ///< Table values represent instantaneous tangent alpha(T) = d(eps_th)/dT
        SECANT    ///< Table values represent secant CTE alpha_bar(T) relative to table_ref_temp
    };

    ChMaterial3DThermalStress() {}

    virtual ~ChMaterial3DThermalStress() {}

    /// Material for stress field computation
    std::shared_ptr<ChMaterial3DStress>  material_stress;

    /// Material for thermal field computation
    std::shared_ptr<ChMaterial3DThermal> material_thermal;

    /// Set constant thermal expansion coefficient [1/K]. Ex. aluminium (23e-6)/K, steel (11e-6)/K.
    /// Clears any active temperature-dependent table.
    void SetThermalExpansionCoefficient(double mte) {
        thermal_expansion_coefficient = mte;
        m_use_alpha_table = false;
    }

    /// Get constant thermal expansion coefficient [1/K] (or tangent CTE at rest temperature if a table is active).
    double GetThermalExpansionCoefficient() const { return m_use_alpha_table ? GetThermalExpansionCoefficient(rest_temperature) : thermal_expansion_coefficient; }

    /// Set a piecewise-linear temperature-dependent tangent thermal expansion table alpha(T) [1/K].
    /// Thermal strain is integrated exactly as eps_th(T) = integral_{T_ref}^{T} alpha(tau) dtau,
    /// with exact derivative d(eps_th)/dT = alpha(T). Outside [T_min, T_max], alpha(T) is clamped
    /// to endpoint values. Input points are sorted by temperature; strictly increasing temperatures
    /// are required after sorting.
    void SetAlphaTable(const std::vector<double>& temps, const std::vector<double>& alphas);

    /// Set a piecewise-linear temperature-dependent secant thermal expansion table alpha_bar(T) [1/K]
    /// defined relative to table_ref_temp [K], so eps_th(T) = alpha_bar(T)*(T - T_tbl) -
    /// alpha_bar(T_ref)*(T_ref - T_tbl), with exact derivative d(eps_th)/dT.
    void SetSecantAlphaTable(const std::vector<double>& temps, const std::vector<double>& alphas, double table_ref_temp);

    /// Disable any temperature-dependent CTE table and revert to the constant thermal expansion coefficient.
    void ClearAlphaTable();

    /// Return true if a temperature-dependent CTE table is active.
    bool HasAlphaTable() const { return m_use_alpha_table; }

    /// Return the active CTE table interpretation mode.
    AlphaTableMode GetAlphaTableMode() const { return m_alpha_mode; }

    /// Return the sorted table temperature knots [K].
    const std::vector<double>& GetAlphaTableTemperatures() const { return m_alpha_temps; }

    /// Return the table CTE values [1/K] matching GetAlphaTableTemperatures().
    const std::vector<double>& GetAlphaTableValues() const { return m_alpha_values; }

    /// Evaluate the instantaneous (tangent) thermal expansion coefficient alpha(T) = d(eps_th)/dT [1/K].
    double GetThermalExpansionCoefficient(double T) const;

    /// Evaluate the integrated thermal strain eps_th(T) = integral_{T_ref}^{T} alpha(tau) dtau relative to
    /// rest_temperature. For constant alpha, this reduces to alpha * (T - rest_temperature).
    double GetThermalStrain(double T) const;

    /// Evaluate the isotropic thermal stretch factor alpha_t(T) = 1 + eps_th(T).
    double GetThermalStretch(double T) const { return 1.0 + GetThermalStrain(T); }

    /// Evaluate the effective secant thermal expansion coefficient eps_th(T) / (T - rest_temperature) [1/K].
    /// Returns GetThermalExpansionCoefficient(rest_temperature) in the limit T -> rest_temperature.
    double GetSecantThermalExpansionCoefficient(double T) const;

    /// Compute both thermal stretch alpha_t(T) = 1 + eps_th(T) and its exact derivative d(alpha_t)/dT = alpha(T).
    void ComputeThermalExpansion(double T, double& alpha_t, double& dalpha_t_dT) const;

    /// Set rest temperature [K]. No thermal expanson at point, if point temperature is this.
    void SetRestTemperature(double mt) { rest_temperature = mt; }

    /// Get rest temperature [K]. No thermal expanson at point, if point temperature is this.
    double GetRestTemperature() const { return rest_temperature; }


    /// Set density of material. Both for stress problem and for thermal problem.
    virtual void SetDensity(double md) override { 
        this->ChMaterial3DDensity::SetDensity(md);
        if (this->material_stress)
            this->material_stress->SetDensity(md);
        if (this->material_thermal)
            this->material_thermal->SetDensity(md);
    }

    /*
    // NOTE: WE COULD PROVIDE A CONSTITUTIVE LAW  ComputeStressAndFlux  FOR THIS COMPOUND MATERIAL,
    // COMPUTING AT ONCE THE EFFECTS OF THERMAL AND DISPLACEMENT FIELD, BUT FOR SIMPLICITY AND 
    // POSSIBLE SPEED OPTIMIZATION WE ASSUME IT IS UP TO THE ChFEModelThermoDeformation THAT USES THIS COMPOUND MATERIAL
    // TO CALL SEPARATELY THE ChMaterial3DStress::ComputeStress() AND ChMaterial3DThermal::ComputeHeatFlux()

    /// Compute {heat flux, stress} from {temperature, deformation}.
    /// Assuming stress is Piola-Kirchhoff tensor S, in Voigt notation. Assuming finite strain passed via 
    /// a deformation gradient tensor F.

    virtual void ComputeStressAndFlux(ChStressTensor<>& S_stress_temp,      ///< output A: the PK stress
        const ChMatrix33d& F_def,           ///< current deformation gradient tensor F
        const ChMatrix33d* l,               ///< current spatial velocity gradient (might be nullptr if IsSpatialVelocityGradientNeeded() is false)
        ChVector3d& q_flux,                 ///< output B: heat flux
        const ChVector3d T_grad             ///< current temperature gradient
        const double T,                     ///< current temperature (some materials might have properties changing with temperature)
        ChFieldData* data_per_point,        ///< pointer to auxiliary data (ex states), if any, per quadrature point
        ChElementData* data_per_element     ///< pointer to auxiliary data (ex states), if any, per element 
    ) = 0;

    /// Computes the tangent modulus for a given deformation F_def and temperature. The lower right 6x6 block is about
    /// the tangent modulus for stress-strain relation (assuming PK2 stress and Green-Lagrange strain), the upper left 3x3
    /// block is about the tangent modulus for heat problem) 

    virtual void ComputeTangentModulus(
        ChMatrixNM<double, 9, 9>& C,    ///< output C tangent modulus, as dS=C*dE
        ChMatrixNM<double, 6, 6>* D,    ///< output D tangent modulus, as dS=C*d(E_dot) (maybe nullptr if IsSpatialVelocityGradientNeeded() is false)
        const ChMatrix33d& F_def,       ///< current deformation gradient tensor F 
        const ChMatrix33d* l,           ///< current spatial velocity gradient (might be nullptr if IsSpatialVelocityGradientNeeded() is false)
        const ChVector3d T_grad         ///< current temperature gradient
        const double T,                 ///< current temperature (some materials might have properties changing with temperature)
        ChFieldData* data_per_point,    ///< pointer to auxiliary data (ex states), if any, per quadrature point
        ChElementData* data_per_element ///< pointer to auxiliary data (ex states), if any, per element 
    ) = 0;
    */
    
    /// Update your own auxiliary data, if any, at the end of time step (ex for plasticity).
    /// This is called at the end of every time step (or nl static step)
    virtual void ComputeUpdateEndStep(ChFieldData* data_per_point,          ///< pointer to auxiliary data (ex states), if any, per quadrature point
        ChElementData* data_per_element,      ///< pointer to auxiliary data (ex states), if any, per element 
        const double time
    ) {
        // default: redirect ComputeUpdateEndStep to the stress material
        material_stress->ComputeUpdateEndStep(data_per_point, data_per_element, time);
        // thermal_stress->ComputeUpdateEndStep(data_per_point, data_per_element, time); // never needed
    }
    

    /// Some material need info on the spatial velocity gradient  l=\nabla_x v ,
    /// where the time derivative of the deformation gradient F is  dF/dt = l*F.
    /// Some others, do not need this info. For optimization reason, then, the ChFEModelXXYY 
    /// queries this, and knows if the "l" parameter could be left to null when calling ComputeStress(...)
    virtual bool IsSpatialVelocityGradientNeeded() const {
        return material_stress->IsSpatialVelocityGradientNeeded(); // no need to do "or" with needs of the material_thermal, that never needs spatial velocity gradient.
    }


    /// Implement this because the material might need custom data per material point. 
    /// Here the user can have plugged a material_stress of variuous type, so fall back to its custom data creation
    virtual std::unique_ptr<ChFieldData> CreateMaterialPointData() const override {
        return material_stress->CreateMaterialPointData();
        
        // Note that if also the material_thermal provides a custom data per material point (which we
        // know it never happens in our implementation anyway) then one could have returned a  
        //   auto mdata = std::make_unique<ChCompoundData>();
        //   mdata->stress_material_per_point_data  = material_stress->CreateMaterialPointData();
        //   mdata->thermal_material_per_point_data = material_thermal->CreateMaterialPointData();
        //   return mdata;
        // where we previously have declared something like:
        //  class ChCompoundData : public ChFieldData {
        //   public:
        //     std::unique_ptr<ChFieldData> stress_material_per_point_data;
        //     std::unique_ptr<ChFieldData> thermal_material_per_point_data;
        //  };
    }

private:
  double EvaluateTableValue(double T, double* dval_dT = nullptr) const;
  double EvaluateTangentIntegralFromT0(double T) const;

  double thermal_expansion_coefficient = 0;
  double rest_temperature = 0;

  bool m_use_alpha_table = false;
  AlphaTableMode m_alpha_mode = AlphaTableMode::TANGENT;
  double m_secant_ref_temp = 0;
  std::vector<double> m_alpha_temps;
  std::vector<double> m_alpha_values;
  std::vector<double> m_alpha_cum_integral;
};

/// @} chrono_fea

}  // end namespace fea

}  // end namespace chrono

#endif
