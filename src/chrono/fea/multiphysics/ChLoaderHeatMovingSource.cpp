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
#include <cmath>
#include <stdexcept>

#include "chrono/fea/multiphysics/ChFieldElementLoadableVolume.h"
#include "chrono/fea/multiphysics/ChLoaderHeatMovingSource.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/physics/ChSystem.h"
#include "chrono/utils/ChConstants.h"

namespace chrono {
namespace fea {

namespace {

constexpr double kGeomTol2 = 1e-24;
constexpr double kExpCutoff = -50.0;

void BuildOrthonormalFrame(const ChVector3d& tangent, const ChVector3d& up, ChVector3d& e_xi, ChVector3d& e_eta, ChVector3d& e_zeta) {
    if (tangent.Length2() > kGeomTol2) {
        e_xi = tangent.GetNormalized();
    } else {
        e_xi = VECT_X;
    }

    ChVector3d up_proj = up - Vdot(up, e_xi) * e_xi;
    if (up_proj.Length2() > kGeomTol2) {
        e_zeta = up_proj.GetNormalized();
    } else {
        ChVector3d ref = (std::abs(Vdot(e_xi, VECT_Z)) < 0.9) ? VECT_Z : VECT_Y;
        e_zeta = (ref - Vdot(ref, e_xi) * e_xi).GetNormalized();
    }

    e_eta = Vcross(e_zeta, e_xi).GetNormalized();
}

}  // namespace

ChLoaderHeatMovingSource::ChLoaderHeatMovingSource(std::shared_ptr<ChLoadableUVW> mloadable,
                                                   std::shared_ptr<ChFieldElementVolume> element,
                                                   std::shared_ptr<ChFieldTemperature> temp_field,
                                                   std::shared_ptr<ChFieldDisplacement3D> disp_field)
    : ChLoaderUVWdistributed(mloadable), m_element(std::move(element)), m_temp_field(std::move(temp_field)), m_disp_field(std::move(disp_field)) {}

ChLoaderHeatMovingSource::ChLoaderHeatMovingSource(std::shared_ptr<ChFieldElementVolume> element,
                                                   std::shared_ptr<ChFieldTemperature> temp_field,
                                                   std::shared_ptr<ChFieldDisplacement3D> disp_field)
    : ChLoaderUVWdistributed(chrono_types::make_shared<ChFieldElementLoadableVolume>(element, temp_field)),
      m_element(std::move(element)),
      m_temp_field(std::move(temp_field)),
      m_disp_field(std::move(disp_field)) {}

void ChLoaderHeatMovingSource::SetGoldak(double a_f, double a_r, double b, double c, double f_f, double f_r, double efficiency, bool half_space) {
    if (a_f <= 0.0 || a_r <= 0.0 || b <= 0.0 || c <= 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: Goldak semi-axes must be strictly positive");
    if (f_f < 0.0 || f_r < 0.0 || (f_f + f_r) <= 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: Goldak distribution fractions must be non-negative with positive sum");
    if (efficiency < 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: efficiency must be non-negative");

    m_type = SourceType::GOLDAK;
    m_a_f = a_f;
    m_a_r = a_r;
    m_b = b;
    m_c = c;
    m_f_f = f_f;
    m_f_r = f_r;
    m_efficiency = efficiency;
    m_half_space = half_space;
}

void ChLoaderHeatMovingSource::SetGoldakContinuous(double a_f, double a_r, double b, double c, double efficiency, bool half_space) {
    if (a_f <= 0.0 || a_r <= 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: Goldak semi-axes must be strictly positive");
    double denom = a_f + a_r;
    double f_f = 2.0 * a_f / denom;
    double f_r = 2.0 * a_r / denom;
    SetGoldak(a_f, a_r, b, c, f_f, f_r, efficiency, half_space);
}

void ChLoaderHeatMovingSource::SetGaussian(double r0, double d0, double efficiency, bool half_space) {
    if (r0 <= 0.0 || d0 <= 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: Gaussian radius and penetration depth must be strictly positive");
    if (efficiency < 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: efficiency must be non-negative");

    m_type = SourceType::GAUSSIAN;
    m_r0 = r0;
    m_d0 = d0;
    m_efficiency = efficiency;
    m_half_space = half_space;
}

void ChLoaderHeatMovingSource::SetEfficiency(double efficiency) {
    if (efficiency < 0.0)
        throw std::invalid_argument("ChLoaderHeatMovingSource: efficiency must be non-negative");
    m_efficiency = efficiency;
}

void ChLoaderHeatMovingSource::SetPath(const std::vector<Waypoint>& waypoints) {
    m_waypoints = waypoints;
    std::stable_sort(m_waypoints.begin(), m_waypoints.end(), [](const Waypoint& a, const Waypoint& b) { return a.time < b.time; });
    m_use_path = !m_waypoints.empty();
}

void ChLoaderHeatMovingSource::AddWaypoint(double time, const ChVector3d& pos, const ChVector3d& up, double power) {
    m_waypoints.push_back(Waypoint{time, pos, up, power});
    std::stable_sort(m_waypoints.begin(), m_waypoints.end(), [](const Waypoint& a, const Waypoint& b) { return a.time < b.time; });
    m_use_path = true;
}

void ChLoaderHeatMovingSource::ClearPath() {
    m_waypoints.clear();
    m_use_path = false;
}

void ChLoaderHeatMovingSource::SetPose(const ChVector3d& pos, const ChVector3d& tangent, const ChVector3d& up) {
    m_pos = pos;
    m_tangent = tangent;
    m_up = up;
    m_use_path = false;
}

void ChLoaderHeatMovingSource::SetTime(double time) {
    m_time = time;
    m_use_explicit_time = true;
}

double ChLoaderHeatMovingSource::GetTime() const {
    if (m_use_explicit_time)
        return m_time;
    if (m_temp_field)
        return m_temp_field->GetChTime();
    if (m_system)
        return m_system->GetChTime();
    return m_time;
}

void ChLoaderHeatMovingSource::SetIntegrationPoints(int val) {
    int n = std::max(1, val);
    m_int_u = n;
    m_int_v = n;
    m_int_w = n;
}

void ChLoaderHeatMovingSource::SetIntegrationPoints(int nu, int nv, int nw) {
    m_int_u = std::max(1, nu);
    m_int_v = std::max(1, nv);
    m_int_w = std::max(1, nw);
}

void ChLoaderHeatMovingSource::EvaluateSourceState(double time, ChVector3d& pos, ChVector3d& e_xi, ChVector3d& e_eta, ChVector3d& e_zeta, double& power) const {
    if (!m_use_path || m_waypoints.empty()) {
        pos = m_pos;
        power = m_power * m_power_scale;
        BuildOrthonormalFrame(m_tangent, m_up, e_xi, e_eta, e_zeta);
        return;
    }

    const size_t n = m_waypoints.size();
    auto find_tangent = [&](size_t seg_hint) -> ChVector3d {
        if (n < 2)
            return m_tangent;
        size_t max_idx = n - 2;
        size_t idx = std::min(seg_hint, max_idx);
        ChVector3d d = m_waypoints[idx + 1].pos - m_waypoints[idx].pos;
        if (d.Length2() > kGeomTol2)
            return d;
        for (size_t off = 1; off < n; ++off) {
            if (idx + off <= max_idx) {
                ChVector3d df = m_waypoints[idx + off + 1].pos - m_waypoints[idx + off].pos;
                if (df.Length2() > kGeomTol2)
                    return df;
            }
            if (idx >= off) {
                ChVector3d db = m_waypoints[idx - off + 1].pos - m_waypoints[idx - off].pos;
                if (db.Length2() > kGeomTol2)
                    return db;
            }
        }
        return m_tangent;
    };

    ChVector3d raw_tangent = m_tangent;
    ChVector3d raw_up = m_up;

    if (n == 1 || time < m_waypoints.front().time) {
        pos = m_waypoints.front().pos;
        raw_up = m_waypoints.front().up;
        power = m_waypoints.front().power * m_power_scale;
        raw_tangent = find_tangent(0);
    } else if (time >= m_waypoints.back().time) {
        pos = m_waypoints.back().pos;
        raw_up = m_waypoints.back().up;
        power = m_waypoints.back().power * m_power_scale;
        raw_tangent = find_tangent(n - 2);
    } else {
        auto it = std::upper_bound(m_waypoints.begin(), m_waypoints.end(), time, [](double t, const Waypoint& wp) { return t < wp.time; });
        size_t k = static_cast<size_t>(std::distance(m_waypoints.begin(), it)) - 1;
        const Waypoint& w0 = m_waypoints[k];
        const Waypoint& w1 = m_waypoints[k + 1];
        double dt = w1.time - w0.time;
        double s = (dt > 0.0) ? (time - w0.time) / dt : 0.0;
        pos = (1.0 - s) * w0.pos + s * w1.pos;
        raw_up = (1.0 - s) * w0.up + s * w1.up;
        if (raw_up.Length2() <= kGeomTol2)
            raw_up = (w0.up.Length2() > kGeomTol2) ? w0.up : m_up;
        power = ((1.0 - s) * w0.power + s * w1.power) * m_power_scale;
        raw_tangent = find_tangent(k);
    }

    BuildOrthonormalFrame(raw_tangent, raw_up, e_xi, e_eta, e_zeta);
}

double ChLoaderHeatMovingSource::EvaluateHeatFlux(const ChVector3d& world_pos, double time) const {
    ChVector3d src_pos, e_xi, e_eta, e_zeta;
    double power = 0.0;
    EvaluateSourceState(time, src_pos, e_xi, e_eta, e_zeta, power);

    if (power == 0.0 || m_efficiency == 0.0)
        return 0.0;

    ChVector3d rel = world_pos - src_pos;
    double xi = Vdot(rel, e_xi);
    double eta_y = Vdot(rel, e_eta);
    double zeta = Vdot(rel, e_zeta);

    if (m_type == SourceType::GOLDAK) {
        const double a = (xi >= 0.0) ? m_a_f : m_a_r;
        const double f = (xi >= 0.0) ? m_f_f : m_f_r;
        const double exponent = -3.0 * ((xi * xi) / (a * a) + (eta_y * eta_y) / (m_b * m_b) + (zeta * zeta) / (m_c * m_c));
        if (exponent < kExpCutoff)
            return 0.0;

        static const double kPiSqrtPi = CH_PI * std::sqrt(CH_PI);
        static const double kSqrt3 = std::sqrt(3.0);
        const double prefactor = m_half_space ? (6.0 * kSqrt3) : (3.0 * kSqrt3);
        return (prefactor * f * m_efficiency * power) / (kPiSqrtPi * a * m_b * m_c) * std::exp(exponent);
    }

    // SourceType::GAUSSIAN: radial 1/e^2 radius m_r0 + exponential Beer-Lambert attenuation m_d0 along -e_zeta
    const double r2 = xi * xi + eta_y * eta_y;
    if (m_half_space) {
        if (zeta > 0.0)
            return 0.0;
        const double exponent = -2.0 * r2 / (m_r0 * m_r0) + zeta / m_d0;
        if (exponent < kExpCutoff)
            return 0.0;
        return (2.0 * m_efficiency * power) / (CH_PI * m_r0 * m_r0 * m_d0) * std::exp(exponent);
    }

    const double exponent = -2.0 * r2 / (m_r0 * m_r0) - std::abs(zeta) / m_d0;
    if (exponent < kExpCutoff)
        return 0.0;
    return (m_efficiency * power) / (CH_PI * m_r0 * m_r0 * m_d0) * std::exp(exponent);
}

void ChLoaderHeatMovingSource::ComputeF(double U, double V, double W, ChVectorDynamic<>& F, ChVectorDynamic<>* state_x, ChVectorDynamic<>* state_w) {
    F(0) = 0.0;
    if (!m_element)
        return;

    const unsigned int n_nodes = m_element->GetNumNodes();
    if (n_nodes == 0)
        return;

    ChRowVectorDynamic<> N(n_nodes);
    m_element->ComputeN(ChVector3d(U, V, W), N);

    ChVector3d world_pos = VNULL;
    if (m_disp_field) {
        for (unsigned int i = 0; i < n_nodes; ++i) {
            auto node = m_element->GetNode(i);
            world_pos += N(i) * m_disp_field->NodeData(node).GetPos();
        }
    } else {
        for (unsigned int i = 0; i < n_nodes; ++i) {
            auto node = m_element->GetNode(i);
            if (auto* xyz_node = dynamic_cast<const ChNodeFEAfieldXYZ*>(node.get())) {
                world_pos += N(i) * (*xyz_node);
            }
        }
    }

    F(0) = EvaluateHeatFlux(world_pos, GetTime());
}

}  // end namespace fea
}  // end namespace chrono
