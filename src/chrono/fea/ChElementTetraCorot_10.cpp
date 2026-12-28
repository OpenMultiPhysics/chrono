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
// Authors: Alessandro Tasora, Radu Serban
// =============================================================================

#include <array>
#include <cmath>

#include "chrono/fea/ChElementTetraCorot_10.h"

namespace chrono {
namespace fea {

namespace {

// HRZ (Hinton-Rock-Zienkiewicz) positive-diagonal nodal mass lumping for a 10-node quadratic tetrahedron.
// Integrates d_i = int N_i^2 |det(J)| dV using a 3x3x3 conical Gauss-Jacobi rule on the reference tetrahedron
// (all strictly positive weights, exact through polynomial degree 5) and rescales so sum(m_i) == total_mass.
// For a straight-edged tetrahedron this yields corner:mid-edge weights 6:32 (1/36 and 4/27).
void ComputeHRZNodalMasses(const std::vector<std::shared_ptr<ChNodeFEAxyz>>& nodes, double total_mass, std::array<double, 10>& nodal_masses) {
    // 1D Gauss-Jacobi rules on [0, 1] for weights (1-r)^2, (1-s), and 1.
    static constexpr double xr[3] = {0.072994024073149755, 0.34700376603835187, 0.70500220988849838};
    static constexpr double wr[3] = {0.15713636106488663, 0.14624626925986597, 0.029950703008580711};
    static constexpr double xs[3] = {0.088587959512703984, 0.40946686444073471, 0.787659461760847};
    static constexpr double ws[3] = {0.20093191373895974, 0.22924110635958611, 0.069826979901454159};
    static constexpr double xt[3] = {0.1127016653792583, 0.5, 0.8872983346207417};
    static constexpr double wt[3] = {0.27777777777777768, 0.44444444444444464, 0.27777777777777768};

    ChVector3d x0[10];
    for (int i = 0; i < 10; ++i)
        x0[i] = nodes[i]->GetX0();

    std::array<double, 10> diag{};
    ChMatrixNM<double, 4, 4> J;
    J.row(0).setConstant(1.0);

    for (int ir = 0; ir < 3; ++ir) {
        const double r = xr[ir];
        const double omr = 1.0 - r;
        for (int is = 0; is < 3; ++is) {
            const double s = xs[is];
            const double oms = 1.0 - s;
            for (int it = 0; it < 3; ++it) {
                const double t = xt[it];
                const double z2 = r;
                const double z3 = omr * s;
                const double z4 = omr * oms * t;
                const double z1 = 1.0 - z2 - z3 - z4;
                const double w = wr[ir] * ws[is] * wt[it];

                // Jacobian matrix matching ChElementTetraCorot_10::ComputeJacobian.
                const ChVector3d dx0 = 4.0 * (x0[0] * (z1 - 0.25) + x0[4] * z2 + x0[6] * z3 + x0[7] * z4);
                const ChVector3d dx1 = 4.0 * (x0[4] * z1 + x0[1] * (z2 - 0.25) + x0[5] * z3 + x0[8] * z4);
                const ChVector3d dx2 = 4.0 * (x0[6] * z1 + x0[5] * z2 + x0[2] * (z3 - 0.25) + x0[9] * z4);
                const ChVector3d dx3 = 4.0 * (x0[7] * z1 + x0[8] * z2 + x0[9] * z3 + x0[3] * (z4 - 0.25));
                J.block<3, 1>(1, 0) = dx0.eigen();
                J.block<3, 1>(1, 1) = dx1.eigen();
                J.block<3, 1>(1, 2) = dx2.eigen();
                J.block<3, 1>(1, 3) = dx3.eigen();
                const double wJ = w * std::abs(J.determinant());

                const double N[10] = {
                    z1 * (2.0 * z1 - 1.0), z2 * (2.0 * z2 - 1.0), z3 * (2.0 * z3 - 1.0), z4 * (2.0 * z4 - 1.0), 4.0 * z1 * z2,
                    4.0 * z2 * z3,         4.0 * z3 * z1,         4.0 * z1 * z4,         4.0 * z2 * z4,         4.0 * z3 * z4,
                };
                for (int i = 0; i < 10; ++i)
                    diag[i] += wJ * N[i] * N[i];
            }
        }
    }

    double sum_diag = 0.0;
    for (int i = 0; i < 10; ++i)
        sum_diag += diag[i];

    if (sum_diag > 0.0) {
        const double scale = total_mass / sum_diag;
        for (int i = 0; i < 10; ++i)
            nodal_masses[i] = scale * diag[i];
    } else {
        nodal_masses.fill(total_mass / 10.0);
    }
}

}  // namespace

ChElementTetraCorot_10::ChElementTetraCorot_10() : Volume(0) {
    nodes.resize(10);
    MatrB.resize(4);  // standard: 4 integration points
    MatrB[0].setZero(6, 30);
    MatrB[1].setZero(6, 30);
    MatrB[2].setZero(6, 30);
    MatrB[3].setZero(6, 30);
    this->StiffnessMatrix.setZero(30, 30);
}

ChElementTetraCorot_10::~ChElementTetraCorot_10() {}

void ChElementTetraCorot_10::SetNodes(std::shared_ptr<ChNodeFEAxyz> nodeA,
                                      std::shared_ptr<ChNodeFEAxyz> nodeB,
                                      std::shared_ptr<ChNodeFEAxyz> nodeC,
                                      std::shared_ptr<ChNodeFEAxyz> nodeD,
                                      std::shared_ptr<ChNodeFEAxyz> nodeE,
                                      std::shared_ptr<ChNodeFEAxyz> nodeF,
                                      std::shared_ptr<ChNodeFEAxyz> nodeG,
                                      std::shared_ptr<ChNodeFEAxyz> nodeH,
                                      std::shared_ptr<ChNodeFEAxyz> nodeI,
                                      std::shared_ptr<ChNodeFEAxyz> nodeJ) {
    nodes[0] = nodeA;
    nodes[1] = nodeB;
    nodes[2] = nodeC;
    nodes[3] = nodeD;
    nodes[4] = nodeE;
    nodes[5] = nodeF;
    nodes[6] = nodeG;
    nodes[7] = nodeH;
    nodes[8] = nodeI;
    nodes[9] = nodeJ;
    std::vector<ChVariables*> mvars;
    mvars.push_back(&nodes[0]->Variables());
    mvars.push_back(&nodes[1]->Variables());
    mvars.push_back(&nodes[2]->Variables());
    mvars.push_back(&nodes[3]->Variables());
    mvars.push_back(&nodes[4]->Variables());
    mvars.push_back(&nodes[5]->Variables());
    mvars.push_back(&nodes[6]->Variables());
    mvars.push_back(&nodes[7]->Variables());
    mvars.push_back(&nodes[8]->Variables());
    mvars.push_back(&nodes[9]->Variables());
    Kmatr.SetVariables(mvars);
}

void ChElementTetraCorot_10::Update() {
    // parent class update:
    ChElementGeneric::Update();
    // always keep updated the rotation matrix A:
    this->UpdateRotation();
}

void ChElementTetraCorot_10::ShapeFunctions(ShapeVector& N, double r, double s, double t) {
    double u = 1.0 - r - s - t;

    // at corners
    N(0) = u * (2.0 * u - 1.0);
    N(1) = r * (2.0 * r - 1.0);
    N(2) = s * (2.0 * s - 1.0);
    N(3) = t * (2.0 * t - 1.0);
    // at mid edge
    N(4) = 4.0 * u * r;
    N(5) = 4.0 * r * s;
    N(6) = 4.0 * s * u;
    N(7) = 4.0 * u * t;
    N(8) = 4.0 * r * t;
    N(9) = 4.0 * s * t;
}

void ChElementTetraCorot_10::GetStateBlock(ChVectorDynamic<>& mD) {
    mD.setZero(this->GetNumCoordsPosLevel());

    for (unsigned int i = 0; i < GetNumNodes(); i++)
        mD.segment(i * 3, 3) = (A.transpose() * this->nodes[i]->GetPos() - nodes[i]->GetX0()).eigen();
}

double ChElementTetraCorot_10::ComputeVolume() {
    ChVector3d B1, C1, D1;
    B1.Sub(nodes[1]->pos, nodes[0]->pos);
    C1.Sub(nodes[2]->pos, nodes[0]->pos);
    D1.Sub(nodes[3]->pos, nodes[0]->pos);
    ChMatrixDynamic<> M(3, 3);
    M.col(0) = B1.eigen();
    M.col(1) = C1.eigen();
    M.col(2) = D1.eigen();
    M.transposeInPlace();
    Volume = std::abs(M.determinant() / 6);
    return Volume;
}

void ChElementTetraCorot_10::ComputeJacobian(ChMatrixDynamic<>& Jacobian,
                                             double zeta1,
                                             double zeta2,
                                             double zeta3,
                                             double zeta4) {
    Jacobian.setConstant(1);

    Jacobian(1, 0) = 4 * (nodes[0]->GetX0().x() * (zeta1 - 0.25) + nodes[4]->GetX0().x() * zeta2 + nodes[6]->GetX0().x() * zeta3 + nodes[7]->GetX0().x() * zeta4);
    Jacobian(2, 0) = 4 * (nodes[0]->GetX0().y() * (zeta1 - 0.25) + nodes[4]->GetX0().y() * zeta2 + nodes[6]->GetX0().y() * zeta3 + nodes[7]->GetX0().y() * zeta4);
    Jacobian(3, 0) = 4 * (nodes[0]->GetX0().z() * (zeta1 - 0.25) + nodes[4]->GetX0().z() * zeta2 + nodes[6]->GetX0().z() * zeta3 + nodes[7]->GetX0().z() * zeta4);
    Jacobian(1, 1) = 4 * (nodes[4]->GetX0().x() * zeta1 + nodes[1]->GetX0().x() * (zeta2 - 0.25) + nodes[5]->GetX0().x() * zeta3 + nodes[8]->GetX0().x() * zeta4);
    Jacobian(2, 1) = 4 * (nodes[4]->GetX0().y() * zeta1 + nodes[1]->GetX0().y() * (zeta2 - 0.25) + nodes[5]->GetX0().y() * zeta3 + nodes[8]->GetX0().y() * zeta4);
    Jacobian(3, 1) = 4 * (nodes[4]->GetX0().z() * zeta1 + nodes[1]->GetX0().z() * (zeta2 - 0.25) + nodes[5]->GetX0().z() * zeta3 + nodes[8]->GetX0().z() * zeta4);
    Jacobian(1, 2) = 4 * (nodes[6]->GetX0().x() * zeta1 + nodes[5]->GetX0().x() * zeta2 + nodes[2]->GetX0().x() * (zeta3 - 0.25) + nodes[9]->GetX0().x() * zeta4);
    Jacobian(2, 2) = 4 * (nodes[6]->GetX0().y() * zeta1 + nodes[5]->GetX0().y() * zeta2 + nodes[2]->GetX0().y() * (zeta3 - 0.25) + nodes[9]->GetX0().y() * zeta4);
    Jacobian(3, 2) = 4 * (nodes[6]->GetX0().z() * zeta1 + nodes[5]->GetX0().z() * zeta2 + nodes[2]->GetX0().z() * (zeta3 - 0.25) + nodes[9]->GetX0().z() * zeta4);
    Jacobian(1, 3) = 4 * (nodes[7]->GetX0().x() * zeta1 + nodes[8]->GetX0().x() * zeta2 + nodes[9]->GetX0().x() * zeta3 + nodes[3]->GetX0().x() * (zeta4 - 0.25));
    Jacobian(2, 3) = 4 * (nodes[7]->GetX0().y() * zeta1 + nodes[8]->GetX0().y() * zeta2 + nodes[9]->GetX0().y() * zeta3 + nodes[3]->GetX0().y() * (zeta4 - 0.25));
    Jacobian(3, 3) = 4 * (nodes[7]->GetX0().z() * zeta1 + nodes[8]->GetX0().z() * zeta2 + nodes[9]->GetX0().z() * zeta3 + nodes[3]->GetX0().z() * (zeta4 - 0.25));
}

void ChElementTetraCorot_10::ComputeMatrB(ChMatrixDynamic<>& mmatrB,
                                          double zeta1,
                                          double zeta2,
                                          double zeta3,
                                          double zeta4,
                                          double& JacobianDet) {
    ChMatrixDynamic<> Jacobian(4, 4);
    ComputeJacobian(Jacobian, zeta1, zeta2, zeta3, zeta4);

    double Jdet = Jacobian.determinant();
    JacobianDet = Jdet;  // !!! store the Jacobian Determinant: needed for the integration

    mmatrB(0, 0) = (4 * zeta1 - 1) *
                   ((Jacobian(2, 3) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)) -
                    (Jacobian(2, 2) - Jacobian(2, 1)) * (Jacobian(3, 3) - Jacobian(3, 1))) /
                   Jdet;
    mmatrB(0, 3) = (4 * zeta2 - 1) *
                   ((Jacobian(2, 2) - Jacobian(2, 0)) * (Jacobian(3, 3) - Jacobian(3, 2)) -
                    (Jacobian(2, 2) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 2))) /
                   Jdet;
    mmatrB(0, 6) = (4 * zeta3 - 1) *
                   ((Jacobian(2, 1) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)) -
                    (Jacobian(2, 0) - Jacobian(2, 3)) * (Jacobian(3, 1) - Jacobian(3, 3))) /
                   Jdet;
    mmatrB(0, 9) = (4 * zeta4 - 1) *
                   ((Jacobian(2, 0) - Jacobian(2, 2)) * (Jacobian(3, 1) - Jacobian(3, 0)) -
                    (Jacobian(2, 0) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 0))) /
                   Jdet;
    mmatrB(0, 12) = 4 *
                    (zeta1 * ((Jacobian(2, 2) - Jacobian(2, 0)) * (Jacobian(3, 3) - Jacobian(3, 2)) -
                              (Jacobian(2, 2) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 2))) +
                     zeta2 * ((Jacobian(2, 3) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)) -
                              (Jacobian(2, 2) - Jacobian(2, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)))) /
                    Jdet;
    mmatrB(0, 15) = 4 *
                    (zeta2 * ((Jacobian(2, 1) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)) -
                              (Jacobian(2, 0) - Jacobian(2, 3)) * (Jacobian(3, 1) - Jacobian(3, 3))) +
                     zeta3 * ((Jacobian(2, 2) - Jacobian(2, 0)) * (Jacobian(3, 3) - Jacobian(3, 2)) -
                              (Jacobian(2, 2) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 2)))) /
                    Jdet;
    mmatrB(0, 18) = 4 *
                    (zeta3 * ((Jacobian(2, 3) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)) -
                              (Jacobian(2, 2) - Jacobian(2, 1)) * (Jacobian(3, 3) - Jacobian(3, 1))) +
                     zeta1 * ((Jacobian(2, 1) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)) -
                              (Jacobian(2, 0) - Jacobian(2, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)))) /
                    Jdet;
    mmatrB(0, 21) = 4 *
                    (zeta1 * ((Jacobian(2, 0) - Jacobian(2, 2)) * (Jacobian(3, 1) - Jacobian(3, 0)) -
                              (Jacobian(2, 0) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 0))) +
                     zeta4 * ((Jacobian(2, 3) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)) -
                              (Jacobian(2, 2) - Jacobian(2, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)))) /
                    Jdet;
    mmatrB(0, 24) = 4 *
                    (zeta2 * ((Jacobian(2, 0) - Jacobian(2, 2)) * (Jacobian(3, 1) - Jacobian(3, 0)) -
                              (Jacobian(2, 0) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 0))) +
                     zeta4 * ((Jacobian(2, 2) - Jacobian(2, 0)) * (Jacobian(3, 3) - Jacobian(3, 2)) -
                              (Jacobian(2, 2) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 2)))) /
                    Jdet;
    mmatrB(0, 27) = 4 *
                    (zeta3 * ((Jacobian(2, 0) - Jacobian(2, 2)) * (Jacobian(3, 1) - Jacobian(3, 0)) -
                              (Jacobian(2, 0) - Jacobian(2, 1)) * (Jacobian(3, 2) - Jacobian(3, 0))) +
                     zeta4 * ((Jacobian(2, 1) - Jacobian(2, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)) -
                              (Jacobian(2, 0) - Jacobian(2, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)))) /
                    Jdet;

    mmatrB(1, 1) = (4 * zeta1 - 1) *
                   ((Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)) -
                    (Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(3, 2) - Jacobian(3, 1))) /
                   Jdet;
    mmatrB(1, 4) = (4 * zeta2 - 1) *
                   ((Jacobian(1, 3) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 0)) -
                    (Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 3))) /
                   Jdet;
    mmatrB(1, 7) = (4 * zeta3 - 1) *
                   ((Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)) -
                    (Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(3, 0) - Jacobian(3, 3))) /
                   Jdet;
    mmatrB(1, 10) = (4 * zeta4 - 1) *
                    ((Jacobian(1, 1) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 2)) -
                     (Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 1))) /
                    Jdet;
    mmatrB(1, 13) = 4 *
                    (zeta1 * ((Jacobian(1, 3) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 3))) +
                     zeta2 * ((Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)) -
                              (Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)))) /
                    Jdet;
    mmatrB(1, 16) = 4 *
                    (zeta2 * ((Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)) -
                              (Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(3, 0) - Jacobian(3, 3))) +
                     zeta3 * ((Jacobian(1, 3) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 3)))) /
                    Jdet;
    mmatrB(1, 19) = 4 *
                    (zeta3 * ((Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)) -
                              (Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(3, 2) - Jacobian(3, 1))) +
                     zeta1 * ((Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)) -
                              (Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)))) /
                    Jdet;
    mmatrB(1, 22) = 4 *
                    (zeta1 * ((Jacobian(1, 1) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 1))) +
                     zeta4 * ((Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(3, 3) - Jacobian(3, 1)) -
                              (Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(3, 2) - Jacobian(3, 1)))) /
                    Jdet;
    mmatrB(1, 25) = 4 *
                    (zeta2 * ((Jacobian(1, 1) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 1))) +
                     zeta4 * ((Jacobian(1, 3) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(3, 2) - Jacobian(3, 3)))) /
                    Jdet;
    mmatrB(1, 28) = 4 *
                    (zeta3 * ((Jacobian(1, 1) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(3, 0) - Jacobian(3, 1))) +
                     zeta4 * ((Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(3, 1) - Jacobian(3, 3)) -
                              (Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(3, 0) - Jacobian(3, 3)))) /
                    Jdet;

    mmatrB(2, 2) = (4 * zeta1 - 1) *
                   ((Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 1)) -
                    (Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(2, 3) - Jacobian(2, 1))) /
                   Jdet;
    mmatrB(2, 5) = (4 * zeta2 - 1) *
                   ((Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(2, 3) - Jacobian(2, 2)) -
                    (Jacobian(1, 2) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 2))) /
                   Jdet;
    mmatrB(2, 8) = (4 * zeta3 - 1) *
                   ((Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 3)) -
                    (Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(2, 1) - Jacobian(2, 3))) /
                   Jdet;
    mmatrB(2, 11) = (4 * zeta4 - 1) *
                    ((Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(2, 1) - Jacobian(2, 0)) -
                     (Jacobian(1, 0) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 0))) /
                    Jdet;
    mmatrB(2, 14) = 4 *
                    (zeta1 * ((Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(2, 3) - Jacobian(2, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 2))) +
                     zeta2 * ((Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 1)) -
                              (Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(2, 3) - Jacobian(2, 1)))) /
                    Jdet;
    mmatrB(2, 17) = 4 *
                    (zeta2 * ((Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 3)) -
                              (Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(2, 1) - Jacobian(2, 3))) +
                     zeta3 * ((Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(2, 3) - Jacobian(2, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 2)))) /
                    Jdet;
    mmatrB(2, 20) = 4 *
                    (zeta3 * ((Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 1)) -
                              (Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(2, 3) - Jacobian(2, 1))) +
                     zeta1 * ((Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 3)) -
                              (Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(2, 1) - Jacobian(2, 3)))) /
                    Jdet;
    mmatrB(2, 23) = 4 *
                    (zeta1 * ((Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(2, 1) - Jacobian(2, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 0))) +
                     zeta4 * ((Jacobian(1, 3) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 1)) -
                              (Jacobian(1, 2) - Jacobian(1, 1)) * (Jacobian(2, 3) - Jacobian(2, 1)))) /
                    Jdet;
    mmatrB(2, 26) = 4 *
                    (zeta2 * ((Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(2, 1) - Jacobian(2, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 0))) +
                     zeta4 * ((Jacobian(1, 2) - Jacobian(1, 0)) * (Jacobian(2, 3) - Jacobian(2, 2)) -
                              (Jacobian(1, 2) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 2)))) /
                    Jdet;
    mmatrB(2, 29) = 4 *
                    (zeta3 * ((Jacobian(1, 0) - Jacobian(1, 2)) * (Jacobian(2, 1) - Jacobian(2, 0)) -
                              (Jacobian(1, 0) - Jacobian(1, 1)) * (Jacobian(2, 2) - Jacobian(2, 0))) +
                     zeta4 * ((Jacobian(1, 1) - Jacobian(1, 3)) * (Jacobian(2, 0) - Jacobian(2, 3)) -
                              (Jacobian(1, 0) - Jacobian(1, 3)) * (Jacobian(2, 1) - Jacobian(2, 3)))) /
                    Jdet;

    // Voigt shear rows follow ChVoigtTensor ordering [XX, YY, ZZ, YZ, XZ, XY]
    mmatrB(3, 1) = mmatrB(2, 2);
    mmatrB(3, 2) = mmatrB(1, 1);
    mmatrB(3, 4) = mmatrB(2, 5);
    mmatrB(3, 5) = mmatrB(1, 4);
    mmatrB(3, 7) = mmatrB(2, 8);
    mmatrB(3, 8) = mmatrB(1, 7);
    mmatrB(3, 10) = mmatrB(2, 11);
    mmatrB(3, 11) = mmatrB(1, 10);
    mmatrB(3, 13) = mmatrB(2, 14);
    mmatrB(3, 14) = mmatrB(1, 13);
    mmatrB(3, 16) = mmatrB(2, 17);
    mmatrB(3, 17) = mmatrB(1, 16);
    mmatrB(3, 19) = mmatrB(2, 20);
    mmatrB(3, 20) = mmatrB(1, 19);
    mmatrB(3, 22) = mmatrB(2, 23);
    mmatrB(3, 23) = mmatrB(1, 22);
    mmatrB(3, 25) = mmatrB(2, 26);
    mmatrB(3, 26) = mmatrB(1, 25);
    mmatrB(3, 28) = mmatrB(2, 29);
    mmatrB(3, 29) = mmatrB(1, 28);

    mmatrB(4, 0) = mmatrB(2, 2);
    mmatrB(4, 2) = mmatrB(0, 0);
    mmatrB(4, 3) = mmatrB(2, 5);
    mmatrB(4, 5) = mmatrB(0, 3);
    mmatrB(4, 6) = mmatrB(2, 8);
    mmatrB(4, 8) = mmatrB(0, 6);
    mmatrB(4, 9) = mmatrB(2, 11);
    mmatrB(4, 11) = mmatrB(0, 9);
    mmatrB(4, 12) = mmatrB(2, 14);
    mmatrB(4, 14) = mmatrB(0, 12);
    mmatrB(4, 15) = mmatrB(2, 17);
    mmatrB(4, 17) = mmatrB(0, 15);
    mmatrB(4, 18) = mmatrB(2, 20);
    mmatrB(4, 20) = mmatrB(0, 18);
    mmatrB(4, 21) = mmatrB(2, 23);
    mmatrB(4, 23) = mmatrB(0, 21);
    mmatrB(4, 24) = mmatrB(2, 26);
    mmatrB(4, 26) = mmatrB(0, 24);
    mmatrB(4, 27) = mmatrB(2, 29);
    mmatrB(4, 29) = mmatrB(0, 27);

    mmatrB(5, 0) = mmatrB(1, 1);
    mmatrB(5, 1) = mmatrB(0, 0);
    mmatrB(5, 3) = mmatrB(1, 4);
    mmatrB(5, 4) = mmatrB(0, 3);
    mmatrB(5, 6) = mmatrB(1, 7);
    mmatrB(5, 7) = mmatrB(0, 6);
    mmatrB(5, 9) = mmatrB(1, 10);
    mmatrB(5, 10) = mmatrB(0, 9);
    mmatrB(5, 12) = mmatrB(1, 13);
    mmatrB(5, 13) = mmatrB(0, 12);
    mmatrB(5, 15) = mmatrB(1, 16);
    mmatrB(5, 16) = mmatrB(0, 15);
    mmatrB(5, 18) = mmatrB(1, 19);
    mmatrB(5, 19) = mmatrB(0, 18);
    mmatrB(5, 21) = mmatrB(1, 22);
    mmatrB(5, 22) = mmatrB(0, 21);
    mmatrB(5, 24) = mmatrB(1, 25);
    mmatrB(5, 25) = mmatrB(0, 24);
    mmatrB(5, 27) = mmatrB(1, 28);
    mmatrB(5, 28) = mmatrB(0, 27);
}

void ChElementTetraCorot_10::ComputeStiffnessMatrix() {
    // for speeding up corotational, used later:
    // M = [ X0_0 X0_1 X0_2 X0_3 ] ^-1
    //     [ 1    1    1    1    ]
    ChMatrixNM<double, 4, 4> tmp;
    tmp.block(0, 0, 3, 1) = nodes[0]->GetX0().eigen();
    tmp.block(0, 1, 3, 1) = nodes[1]->GetX0().eigen();
    tmp.block(0, 2, 3, 1) = nodes[2]->GetX0().eigen();
    tmp.block(0, 3, 3, 1) = nodes[3]->GetX0().eigen();
    tmp.row(3).setConstant(1.0);
    mM = tmp.inverse();

    //========================
    // Exact Integration (4 Gp)
    //========================
    ChMatrixDynamic<> temp;

    // Gauss integration over reference tetrahedron (volume 1/6, 4 points with equal weight w_k = 1/4 => Jdet/24)
    double zeta1 = 0.58541020;
    double zeta2 = 0.1381966;
    double zeta3 = 0.1381966;
    double zeta4 = 0.1381966;
    double JacobianDet;
    ComputeMatrB(this->MatrB[0], zeta1, zeta2, zeta3, zeta4, JacobianDet);
    temp = (JacobianDet / 24.0) * (MatrB[0].transpose() * Material->GetStressStrainMatrix() * MatrB[0]);
    StiffnessMatrix = temp;

    zeta1 = 0.1381966;
    zeta2 = 0.58541020;
    zeta3 = 0.1381966;
    zeta4 = 0.1381966;
    ComputeMatrB(this->MatrB[1], zeta1, zeta2, zeta3, zeta4, JacobianDet);
    temp = (JacobianDet / 24.0) * (MatrB[1].transpose() * Material->GetStressStrainMatrix() * MatrB[1]);
    StiffnessMatrix += temp;

    zeta1 = 0.1381966;
    zeta2 = 0.1381966;
    zeta3 = 0.58541020;
    zeta4 = 0.1381966;
    ComputeMatrB(this->MatrB[2], zeta1, zeta2, zeta3, zeta4, JacobianDet);
    temp = (JacobianDet / 24.0) * (MatrB[2].transpose() * Material->GetStressStrainMatrix() * MatrB[2]);
    StiffnessMatrix += temp;

    zeta1 = 0.1381966;
    zeta2 = 0.1381966;
    zeta3 = 0.1381966;
    zeta4 = 0.58541020;
    ComputeMatrB(this->MatrB[3], zeta1, zeta2, zeta3, zeta4, JacobianDet);
    temp = (JacobianDet / 24.0) * (MatrB[3].transpose() * Material->GetStressStrainMatrix() * MatrB[3]);
    StiffnessMatrix += temp;
}

void ChElementTetraCorot_10::GetParameterForNodeID(const int nodeID, double& z1, double& z2, double& z3, double& z4) {
    switch (nodeID) {
        case 0:
            z1 = 1;
            z2 = 0;
            z3 = 0;
            z4 = 0;
            break;
        case 1:
            z1 = 0;
            z2 = 1;
            z3 = 0;
            z4 = 0;
            break;
        case 2:
            z1 = 0;
            z2 = 0;
            z3 = 1;
            z4 = 0;
            break;
        case 3:
            z1 = 0;
            z2 = 0;
            z3 = 0;
            z4 = 1;
            break;
        case 4:
            z1 = 0.5;
            z2 = 0.5;
            z3 = 0;
            z4 = 0;
            break;
        case 5:
            z1 = 0;
            z2 = 0.5;
            z3 = 0.5;
            z4 = 0;
            break;
        case 6:
            z1 = 0.5;
            z2 = 0;
            z3 = 0.5;
            z4 = 0;
            break;
        case 7:
            z1 = 0.5;
            z2 = 0;
            z3 = 0;
            z4 = 0.5;
            break;
        case 8:
            z1 = 0;
            z2 = 0.5;
            z3 = 0;
            z4 = 0.5;
            break;
        case 9:
            z1 = 0;
            z2 = 0;
            z3 = 0.5;
            z4 = 0.5;
            break;
        default:
            break;
    }
}

ChStrainTensor<> ChElementTetraCorot_10::GetStrain(double z1, double z2, double z3, double z4) {
    // set up vector of nodal displacements (in local element system) u_l = R*p - p0
    ChVectorDynamic<> displ(GetNumCoordsPosLevel());
    this->GetStateBlock(displ);

    double JacobianDet;
    ChMatrixDynamic<> amatrB(6, GetNumCoordsPosLevel());
    amatrB.setZero();
    ComputeMatrB(amatrB, z1, z2, z3, z4, JacobianDet);

    ChStrainTensor<> mstrain = amatrB * displ;
    return mstrain;
}

ChStressTensor<> ChElementTetraCorot_10::GetStress(double z1, double z2, double z3, double z4) {
    ChStressTensor<> mstress = this->Material->GetStressStrainMatrix() * this->GetStrain(z1, z2, z3, z4);
    return mstress;
}

void ChElementTetraCorot_10::SetupInitial(ChSystem* system) {
    ComputeVolume();
    ComputeStiffnessMatrix();
}

void ChElementTetraCorot_10::UpdateRotation() {
    // P = [ p_0  p_1  p_2  p_3 ]
    //     [ 1    1    1    1   ]
    ChMatrixNM<double, 4, 4> P;
    P.block(0, 0, 3, 1) = nodes[0]->pos.eigen();
    P.block(0, 1, 3, 1) = nodes[1]->pos.eigen();
    P.block(0, 2, 3, 1) = nodes[2]->pos.eigen();
    P.block(0, 3, 3, 1) = nodes[3]->pos.eigen();
    P(3, 0) = 1.0;
    P(3, 1) = 1.0;
    P(3, 2) = 1.0;
    P(3, 3) = 1.0;

    ChMatrix33<double> F;
    // F=P*mM (only upper-left 3x3 block!)
    double sum;
    for (int colres = 0; colres < 3; ++colres)
        for (int row = 0; row < 3; ++row) {
            sum = 0;
            for (int col = 0; col < 4; ++col)
                sum += (P(row, col)) * (mM(col, colres));
            F(row, colres) = sum;
        }
    ChMatrix33<> S;
    double det = ChPolarDecomposition<>::Compute(F, this->A, S, 1E-6);
    if (det < 0)
        this->A *= -1.0;

    // std::cout << "FEM rotation:\n"<< A << std::endl
}

void ChElementTetraCorot_10::ComputeKRMmatricesGlobal(ChMatrixRef H, double Kfactor, double Rfactor, double Mfactor) {
    assert((H.rows() == GetNumCoordsPosLevel()) && (H.cols() == GetNumCoordsPosLevel()));

    // For K stiffness matrix and R damping matrix:
    double mkfactor = Kfactor + Rfactor * this->GetMaterial()->GetRayleighDampingBeta();
    if (mkfactor != 0.0) {
        // warp the local stiffness matrix K in order to obtain global tangent stiffness CKCt:
        ChMatrixNM<double, 30, 30> CK;
        ChMatrixNM<double, 30, 30> CKCt;  // the global, corotated, K matrix
        ChMatrixCorotation::ComputeCK(StiffnessMatrix, this->A, 10, CK);
        ChMatrixCorotation::ComputeKCt(CK, this->A, 10, CKCt);

        H.block(0, 0, GetNumCoordsPosLevel(), GetNumCoordsPosLevel()) = mkfactor * CKCt;
    } else {
        H.setZero();
    }

    // For M mass matrix (HRZ positive-diagonal lumping):
    double amfactor = Mfactor + Rfactor * this->GetMaterial()->GetRayleighDampingAlpha();
    if (amfactor != 0.0) {
        const double total_mass = this->GetVolume() * this->Material->GetDensity();
        std::array<double, 10> nodal_masses;
        ComputeHRZNodalMasses(nodes, total_mass, nodal_masses);
        for (unsigned int in = 0; in < 10; ++in) {
            const double diag_mass = amfactor * nodal_masses[in];
            H(3 * in + 0, 3 * in + 0) += diag_mass;
            H(3 * in + 1, 3 * in + 1) += diag_mass;
            H(3 * in + 2, 3 * in + 2) += diag_mass;
        }
    }
}

void ChElementTetraCorot_10::ComputeInternalForces(ChVectorDynamic<>& Fi) {
    assert(Fi.size() == GetNumCoordsPosLevel());

    // set up vector of nodal displacements (in local element system) u_l = R*p - p0
    ChVectorDynamic<> displ(GetNumCoordsPosLevel());
    this->GetStateBlock(displ);

    // [local Internal Forces] = [Klocal] * displ + [Rlocal] * displ_dt
    ChVectorDynamic<> FiK_local = StiffnessMatrix * displ;

    // nodal speeds, local
    displ.segment(0, 3) = A.transpose() * nodes[0]->pos_dt.eigen();
    displ.segment(3, 3) = A.transpose() * nodes[1]->pos_dt.eigen();
    displ.segment(6, 3) = A.transpose() * nodes[2]->pos_dt.eigen();
    displ.segment(9, 3) = A.transpose() * nodes[3]->pos_dt.eigen();
    displ.segment(12, 3) = A.transpose() * nodes[4]->pos_dt.eigen();
    displ.segment(15, 3) = A.transpose() * nodes[5]->pos_dt.eigen();
    displ.segment(18, 3) = A.transpose() * nodes[6]->pos_dt.eigen();
    displ.segment(21, 3) = A.transpose() * nodes[7]->pos_dt.eigen();
    displ.segment(24, 3) = A.transpose() * nodes[8]->pos_dt.eigen();
    displ.segment(27, 3) = A.transpose() * nodes[9]->pos_dt.eigen();

    ChVectorDynamic<> FiR_local = Material->GetRayleighDampingBeta() * StiffnessMatrix * displ;
    const double rayleigh_alpha = Material->GetRayleighDampingAlpha();
    if (rayleigh_alpha != 0.0) {
        const double total_mass = GetVolume() * Material->GetDensity();
        std::array<double, 10> nodal_masses;
        ComputeHRZNodalMasses(nodes, total_mass, nodal_masses);
        for (unsigned int in = 0; in < 10; ++in) {
            FiR_local.segment(3 * in, 3) += (rayleigh_alpha * nodal_masses[in]) * displ.segment(3 * in, 3);
        }
    }

    FiK_local += FiR_local;
    FiK_local *= -1.0;

    // Fi = C * Fi_local  with C block-diagonal rotations A
    ChMatrixCorotation::ComputeCK(FiK_local, this->A, 10, Fi);
}

void ChElementTetraCorot_10::LoadableGetStateBlockPosLevel(int block_offset, ChState& mD) {
    mD.segment(block_offset + 0, 3) = this->nodes[0]->GetPos().eigen();
    mD.segment(block_offset + 3, 3) = this->nodes[1]->GetPos().eigen();
    mD.segment(block_offset + 6, 3) = this->nodes[2]->GetPos().eigen();
    mD.segment(block_offset + 9, 3) = this->nodes[3]->GetPos().eigen();
    mD.segment(block_offset + 12, 3) = this->nodes[4]->GetPos().eigen();
    mD.segment(block_offset + 15, 3) = this->nodes[5]->GetPos().eigen();
    mD.segment(block_offset + 18, 3) = this->nodes[6]->GetPos().eigen();
    mD.segment(block_offset + 21, 3) = this->nodes[7]->GetPos().eigen();
    mD.segment(block_offset + 24, 3) = this->nodes[8]->GetPos().eigen();
    mD.segment(block_offset + 27, 3) = this->nodes[9]->GetPos().eigen();
}

void ChElementTetraCorot_10::LoadableGetStateBlockVelLevel(int block_offset, ChStateDelta& mD) {
    mD.segment(block_offset + 0, 3) = this->nodes[0]->GetPosDt().eigen();
    mD.segment(block_offset + 3, 3) = this->nodes[1]->GetPosDt().eigen();
    mD.segment(block_offset + 6, 3) = this->nodes[2]->GetPosDt().eigen();
    mD.segment(block_offset + 9, 3) = this->nodes[3]->GetPosDt().eigen();
    mD.segment(block_offset + 12, 3) = this->nodes[4]->GetPosDt().eigen();
    mD.segment(block_offset + 15, 3) = this->nodes[5]->GetPosDt().eigen();
    mD.segment(block_offset + 18, 3) = this->nodes[6]->GetPosDt().eigen();
    mD.segment(block_offset + 21, 3) = this->nodes[7]->GetPosDt().eigen();
    mD.segment(block_offset + 24, 3) = this->nodes[8]->GetPosDt().eigen();
    mD.segment(block_offset + 27, 3) = this->nodes[9]->GetPosDt().eigen();
}

void ChElementTetraCorot_10::LoadableStateIncrement(const unsigned int off_x,
                                                    ChState& x_new,
                                                    const ChState& x,
                                                    const unsigned int off_v,
                                                    const ChStateDelta& Dv) {
    for (int i = 0; i < 10; ++i) {
        nodes[i]->NodeIntStateIncrement(off_x + i * 3, x_new, x, off_v + i * 3, Dv);
    }
}

void ChElementTetraCorot_10::LoadableGetVariables(std::vector<ChVariables*>& mvars) {
    for (int i = 0; i < nodes.size(); ++i)
        mvars.push_back(&this->nodes[i]->Variables());
}

void ChElementTetraCorot_10::ComputeNF(const double U,
                                       const double V,
                                       const double W,
                                       ChVectorDynamic<>& Qi,
                                       double& detJ,
                                       const ChVectorDynamic<>& F,
                                       ChVectorDynamic<>* state_x,
                                       ChVectorDynamic<>* state_w) {
    // evaluate shape functions (in compressed vector), btw. not dependent on state
    // note: U,V,W in 0..1 range, thanks to IsTetrahedronIntegrationNeeded() {return true;}
    ShapeVector N;
    ShapeFunctions(N, U, V, W);

    detJ = 6 * this->GetVolume();

    Qi(0) = N(0) * F(0);
    Qi(1) = N(0) * F(1);
    Qi(2) = N(0) * F(2);
    Qi(3) = N(1) * F(0);
    Qi(4) = N(1) * F(1);
    Qi(5) = N(1) * F(2);
    Qi(6) = N(2) * F(0);
    Qi(7) = N(2) * F(1);
    Qi(8) = N(2) * F(2);
    Qi(9) = N(3) * F(0);
    Qi(10) = N(3) * F(1);
    Qi(11) = N(3) * F(2);
    Qi(12) = N(4) * F(0);
    Qi(13) = N(4) * F(1);
    Qi(14) = N(4) * F(2);
    Qi(15) = N(5) * F(0);
    Qi(16) = N(5) * F(1);
    Qi(17) = N(5) * F(2);
    Qi(18) = N(6) * F(0);
    Qi(19) = N(6) * F(1);
    Qi(20) = N(6) * F(2);
    Qi(21) = N(7) * F(0);
    Qi(22) = N(7) * F(1);
    Qi(23) = N(7) * F(2);
    Qi(24) = N(8) * F(0);
    Qi(25) = N(8) * F(1);
    Qi(26) = N(8) * F(2);
    Qi(27) = N(9) * F(0);
    Qi(28) = N(9) * F(1);
    Qi(29) = N(9) * F(2);
}

}  // end namespace fea
}  // end namespace chrono
