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

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "chrono/fea/multiphysics/ChMaterial3DThermalStress.h"

namespace chrono {
namespace fea {

namespace {

void BuildSortedAlphaTable(const std::vector<double>& temps,
                           const std::vector<double>& alphas,
                           std::vector<double>& out_temps,
                           std::vector<double>& out_alphas,
                           std::vector<double>& out_cum_integral) {
    if (temps.empty() || temps.size() != alphas.size())
        throw std::invalid_argument("ChMaterial3DThermalStress: alpha table temperatures and values must be non-empty and have equal size");

    std::vector<std::pair<double, double>> pairs;
    pairs.reserve(temps.size());
    for (size_t i = 0; i < temps.size(); ++i) {
        if (!std::isfinite(temps[i]) || !std::isfinite(alphas[i]))
            throw std::invalid_argument("ChMaterial3DThermalStress: alpha table entries must be finite");
        pairs.emplace_back(temps[i], alphas[i]);
    }

    std::stable_sort(pairs.begin(), pairs.end(), [](const std::pair<double, double>& a, const std::pair<double, double>& b) { return a.first < b.first; });

    for (size_t i = 1; i < pairs.size(); ++i) {
        if (!(pairs[i].first > pairs[i - 1].first))
            throw std::invalid_argument("ChMaterial3DThermalStress: alpha table temperatures must be strictly distinct");
    }

    out_temps.resize(pairs.size());
    out_alphas.resize(pairs.size());
    out_cum_integral.resize(pairs.size());
    out_cum_integral[0] = 0.0;

    for (size_t i = 0; i < pairs.size(); ++i) {
        out_temps[i] = pairs[i].first;
        out_alphas[i] = pairs[i].second;
        if (i > 0) {
            double dt = out_temps[i] - out_temps[i - 1];
            out_cum_integral[i] = out_cum_integral[i - 1] + 0.5 * (out_alphas[i - 1] + out_alphas[i]) * dt;
        }
    }
}

}  // namespace

void ChMaterial3DThermalStress::SetAlphaTable(const std::vector<double>& temps, const std::vector<double>& alphas) {
    BuildSortedAlphaTable(temps, alphas, m_alpha_temps, m_alpha_values, m_alpha_cum_integral);
    m_alpha_mode = AlphaTableMode::TANGENT;
    m_use_alpha_table = true;
}

void ChMaterial3DThermalStress::SetSecantAlphaTable(const std::vector<double>& temps, const std::vector<double>& alphas, double table_ref_temp) {
    if (!std::isfinite(table_ref_temp))
        throw std::invalid_argument("ChMaterial3DThermalStress: secant table reference temperature must be finite");
    BuildSortedAlphaTable(temps, alphas, m_alpha_temps, m_alpha_values, m_alpha_cum_integral);
    m_alpha_mode = AlphaTableMode::SECANT;
    m_secant_ref_temp = table_ref_temp;
    m_use_alpha_table = true;
}

void ChMaterial3DThermalStress::ClearAlphaTable() {
    m_use_alpha_table = false;
    m_alpha_temps.clear();
    m_alpha_values.clear();
    m_alpha_cum_integral.clear();
}

double ChMaterial3DThermalStress::EvaluateTableValue(double T, double* dval_dT) const {
    const size_t n = m_alpha_temps.size();
    if (n == 1 || T <= m_alpha_temps.front()) {
        if (dval_dT)
            *dval_dT = 0.0;
        return m_alpha_values.front();
    }
    if (T >= m_alpha_temps.back()) {
        if (dval_dT)
            *dval_dT = 0.0;
        return m_alpha_values.back();
    }

    auto it = std::upper_bound(m_alpha_temps.begin(), m_alpha_temps.end(), T);
    size_t k = static_cast<size_t>(std::distance(m_alpha_temps.begin(), it)) - 1;
    double dt = m_alpha_temps[k + 1] - m_alpha_temps[k];
    double slope = (m_alpha_values[k + 1] - m_alpha_values[k]) / dt;
    if (dval_dT)
        *dval_dT = slope;
    return m_alpha_values[k] + slope * (T - m_alpha_temps[k]);
}

double ChMaterial3DThermalStress::EvaluateTangentIntegralFromT0(double T) const {
    const size_t n = m_alpha_temps.size();
    const double T0 = m_alpha_temps.front();
    if (n == 1 || T <= T0)
        return m_alpha_values.front() * (T - T0);
    if (T >= m_alpha_temps.back())
        return m_alpha_cum_integral.back() + m_alpha_values.back() * (T - m_alpha_temps.back());

    auto it = std::upper_bound(m_alpha_temps.begin(), m_alpha_temps.end(), T);
    size_t k = static_cast<size_t>(std::distance(m_alpha_temps.begin(), it)) - 1;
    double dT = T - m_alpha_temps[k];
    double h = m_alpha_temps[k + 1] - m_alpha_temps[k];
    double alpha_T = m_alpha_values[k] + (m_alpha_values[k + 1] - m_alpha_values[k]) * (dT / h);
    return m_alpha_cum_integral[k] + 0.5 * (m_alpha_values[k] + alpha_T) * dT;
}

double ChMaterial3DThermalStress::GetThermalExpansionCoefficient(double T) const {
    if (!m_use_alpha_table || m_alpha_temps.empty())
        return thermal_expansion_coefficient;

    if (m_alpha_mode == AlphaTableMode::TANGENT)
        return EvaluateTableValue(T);

    double dalpha_bar_dT = 0.0;
    double alpha_bar = EvaluateTableValue(T, &dalpha_bar_dT);
    return alpha_bar + dalpha_bar_dT * (T - m_secant_ref_temp);
}

double ChMaterial3DThermalStress::GetThermalStrain(double T) const {
    if (!m_use_alpha_table || m_alpha_temps.empty())
        return thermal_expansion_coefficient * (T - rest_temperature);

    if (m_alpha_mode == AlphaTableMode::TANGENT)
        return EvaluateTangentIntegralFromT0(T) - EvaluateTangentIntegralFromT0(rest_temperature);

    double strain_T = EvaluateTableValue(T) * (T - m_secant_ref_temp);
    double strain_ref = EvaluateTableValue(rest_temperature) * (rest_temperature - m_secant_ref_temp);
    return strain_T - strain_ref;
}

double ChMaterial3DThermalStress::GetSecantThermalExpansionCoefficient(double T) const {
    double dT = T - rest_temperature;
    double tol = 1e-12 * std::max(1.0, std::abs(rest_temperature));
    if (std::abs(dT) <= tol)
        return GetThermalExpansionCoefficient(rest_temperature);
    return GetThermalStrain(T) / dT;
}

void ChMaterial3DThermalStress::ComputeThermalExpansion(double T, double& alpha_t, double& dalpha_t_dT) const {
    alpha_t = 1.0 + GetThermalStrain(T);
    dalpha_t_dT = GetThermalExpansionCoefficient(T);
}

}  // end namespace fea
}  // end namespace chrono
