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

#include <cmath>

#include "chrono/fea/multiphysics/ChMaterial3DStressSignorini.h"

namespace chrono {
namespace fea {

ChMaterial3DStressSignorini::ChMaterial3DStressSignorini(double C10, double C01, double C20, double kappa) : m_C10(C10), m_C01(C01), m_C20(C20), m_kappa(kappa) {}

ChMaterial3DStressSignorini::~ChMaterial3DStressSignorini() = default;

void ChMaterial3DStressSignorini::SetCoefficients(double C10, double C01, double C20, double kappa) {
    m_C10 = C10;
    m_C01 = C01;
    m_C20 = C20;
    m_kappa = kappa;
}

double ChMaterial3DStressSignorini::ComputeStrainEnergy(const ChMatrix33d& C_def) const {
    const ChMatrix33d C_sym = 0.5 * (C_def + C_def.transpose());
    if (!C_sym.allFinite())
        return 0.0;

    const double I3 = C_sym.determinant();
    if (!(I3 > 0.0) || !std::isfinite(I3))
        return 0.0;

    const double J = std::sqrt(I3);
    const double Jm23 = std::pow(I3, -1.0 / 3.0);
    const double Jm43 = Jm23 * Jm23;
    const double I1 = C_sym.trace();
    const double trC2 = C_sym.cwiseProduct(C_sym).sum();
    const double I2 = 0.5 * (I1 * I1 - trC2);

    const double dI1 = Jm23 * I1 - 3.0;
    const double dI2 = Jm43 * I2 - 3.0;
    const double dJ = J - 1.0;

    return m_C10 * dI1 + m_C01 * dI2 + m_C20 * dI1 * dI1 + 0.5 * m_kappa * dJ * dJ;
}

void ChMaterial3DStressSignorini::ComputeElasticStress(ChStressTensor<>& S_stress, const ChMatrix33d& C_def) {
    const ChMatrix33d C_sym = 0.5 * (C_def + C_def.transpose());
    if (!C_sym.allFinite()) {
        S_stress.setZero();
        return;
    }

    const double I3 = C_sym.determinant();
    if (!(I3 > 0.0) || !std::isfinite(I3)) {
        S_stress.setZero();
        return;
    }

    const double J = std::sqrt(I3);
    const double Jm23 = std::pow(I3, -1.0 / 3.0);
    const double Jm43 = Jm23 * Jm23;
    const ChMatrix33d Cinv = C_sym.inverse();
    if (!Cinv.allFinite()) {
        S_stress.setZero();
        return;
    }

    const double I1 = C_sym.trace();
    const double trC2 = C_sym.cwiseProduct(C_sym).sum();
    const double I2 = 0.5 * (I1 * I1 - trC2);
    const double I1_bar = Jm23 * I1;
    const double I2_bar = Jm43 * I2;

    const double w1 = m_C10 + 2.0 * m_C20 * (I1_bar - 3.0);
    const double w2 = m_C01;

    const ChMatrix33d I = ChMatrix33d::Identity();
    const ChMatrix33d S_iso = 2.0 * ((w1 + I1_bar * w2) * Jm23 * I - (w2 * Jm43) * C_sym - ((w1 * I1_bar + 2.0 * w2 * I2_bar) / 3.0) * Cinv);
    const ChMatrix33d S_vol = (m_kappa * (J - 1.0) * J) * Cinv;

    const ChMatrix33d S = S_iso + S_vol;
    S_stress.ConvertFromMatrix(S);
}

void ChMaterial3DStressSignorini::ComputeElasticTangentModulus(ChMatrixNM<double, 6, 6>& C_tangent, const ChMatrix33d& C_def) {
    const ChMatrix33d C_sym = 0.5 * (C_def + C_def.transpose());
    if (!C_sym.allFinite()) {
        C_tangent.setZero();
        return;
    }

    const double I3 = C_sym.determinant();
    if (!(I3 > 0.0) || !std::isfinite(I3)) {
        C_tangent.setZero();
        return;
    }

    const double J = std::sqrt(I3);
    const double Jm23 = std::pow(I3, -1.0 / 3.0);
    const double Jm43 = Jm23 * Jm23;
    const ChMatrix33d Cinv = C_sym.inverse();
    if (!Cinv.allFinite()) {
        C_tangent.setZero();
        return;
    }

    const ChMatrix33d I = ChMatrix33d::Identity();
    const double I1 = C_sym.trace();
    const double trC2 = C_sym.cwiseProduct(C_sym).sum();
    const double I2 = 0.5 * (I1 * I1 - trC2);
    const double I1_bar = Jm23 * I1;
    const double I2_bar = Jm43 * I2;

    const double w1 = m_C10 + 2.0 * m_C20 * (I1_bar - 3.0);
    const double w11 = 2.0 * m_C20;
    const double w2 = m_C01;

    // First derivatives g1 = d(I1_bar)/dC and g2 = d(I2_bar)/dC (symmetric 2nd-order tensors)
    const ChMatrix33d B2 = I1 * I - C_sym;
    const ChMatrix33d g1 = Jm23 * I - (I1_bar / 3.0) * Cinv;

    // Voigt ordering {11, 22, 33, 23, 13, 12} for symmetric 2nd-order tensors
    static constexpr int vi[6] = {0, 1, 2, 1, 0, 0};
    static constexpr int vj[6] = {0, 1, 2, 2, 2, 1};

    double id_v[6];
    double ci_v[6];
    double b2_v[6];
    double g1_v[6];
    for (int a = 0; a < 6; ++a) {
        const int r = vi[a];
        const int c = vj[a];
        id_v[a] = I(r, c);
        ci_v[a] = Cinv(r, c);
        b2_v[a] = B2(r, c);
        g1_v[a] = g1(r, c);
    }

    // Exact material tangent C = 4 * d^2W/dC^2 = C_iso + C_vol in engineering-strain Voigt notation.
    const double c_g1g1 = 4.0 * w11;
    const double c_id_id = 4.0 * w2 * Jm43;
    const double c_isym = -4.0 * w2 * Jm43;
    const double c_id_ci = -(4.0 / 3.0) * w1 * Jm23;
    const double c_b2_ci = -(8.0 / 3.0) * w2 * Jm43;
    const double c_ci_ci = (4.0 / 9.0) * w1 * I1_bar + (16.0 / 9.0) * w2 * I2_bar + m_kappa * J * (2.0 * J - 1.0);
    const double c_ici = (4.0 / 3.0) * w1 * I1_bar + (8.0 / 3.0) * w2 * I2_bar - 2.0 * m_kappa * J * (J - 1.0);

    C_tangent.setZero();
    for (int a = 0; a < 6; ++a) {
        const int ia = vi[a];
        const int ja = vj[a];
        for (int b = 0; b < 6; ++b) {
            const int ib = vi[b];
            const int jb = vj[b];
            const double Isym = 0.5 * (I(ia, ib) * I(ja, jb) + I(ia, jb) * I(ja, ib));
            const double ICinv = 0.5 * (Cinv(ia, ib) * Cinv(ja, jb) + Cinv(ia, jb) * Cinv(ja, ib));

            C_tangent(a, b) = c_g1g1 * g1_v[a] * g1_v[b] + c_id_id * id_v[a] * id_v[b] + c_isym * Isym + c_id_ci * (id_v[a] * ci_v[b] + ci_v[a] * id_v[b]) +
                              c_b2_ci * (b2_v[a] * ci_v[b] + ci_v[a] * b2_v[b]) + c_ci_ci * ci_v[a] * ci_v[b] + c_ici * ICinv;
        }
    }
}

}  // end namespace fea
}  // end namespace chrono
