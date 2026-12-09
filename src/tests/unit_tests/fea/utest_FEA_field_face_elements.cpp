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
//
// Unit tests for the faces of the multiphysics solid elements, ChFieldHexahedron8Face
// and ChFieldTetrahedron4Face: Jacobian, shape function derivatives and quadrature.
//
// Elements: a box hexahedron a x b x c, and a tetrahedron with nodes (L,0,0), (0,L,0),
// (0,0,L), (0,0,0). For every face:
// - the quadrature of ComputeJ (the area scale |dX/du x dX/dv|) gives the face area:
//   b*c, a*c, a*b for the hexahedron faces, L^2/2 for the three tetrahedron faces on
//   the coordinate planes and sqrt(3)/2*L^2 for the inclined one;
// - the third column of the Jacobian is the unit normal of the face;
// - ComputedNde() agrees with central differences of ComputeN();
// - the surface gradient ComputedNdX() of the nodal values of a linear field g.X is the
//   tangential part (I - n n^T) g of its gradient (linear fields are interpolated
//   exactly on flat faces);
// - a uniform heat flux q on the face (ChLoaderHeatFlux) gives nodal loads summing to
//   q times the face area.
// Hand values: on the hexahedron face eta2 = +1 (nodes 4, 5, 6, 7) the shape functions
// are (1 -+ u)(1 -+ v)/4, with dX/du = (a/2, 0, 0) and dX/dv = (0, b/2, 0); on the
// tetrahedron face opposite node 3 (nodes 0, 1, 2) they are u, v, 1 - u - v.
//
// =============================================================================

#include <cmath>
#include <memory>
#include <vector>

#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8Face.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4Face.h"
#include "chrono/fea/multiphysics/ChFieldElementLoadableSurface.h"
#include "chrono/fea/multiphysics/ChLoaderHeatFlux.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

const double a = 0.3;
const double b = 0.2;
const double c = 0.1;
const double L = 0.4;

static std::shared_ptr<ChNodeFEAfieldXYZ> MakeNode(const ChVector3d& X) {
    auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
    node->Set(X);
    return node;
}

static std::shared_ptr<ChFieldElementHexahedron8> CreateBox(std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes) {
    ChVector3d X0(0.5, -0.2, 1.0);
    ChVector3d X[8] = {ChVector3d(0, 0, 0), ChVector3d(a, 0, 0), ChVector3d(a, b, 0), ChVector3d(0, b, 0),
                       ChVector3d(0, 0, c), ChVector3d(a, 0, c), ChVector3d(a, b, c), ChVector3d(0, b, c)};
    nodes.clear();
    for (int i = 0; i < 8; i++)
        nodes.push_back(MakeNode(X0 + X[i]));
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    return element;
}

static std::shared_ptr<ChFieldElementTetrahedron4> CreateTetrahedron(std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes) {
    nodes = {MakeNode(ChVector3d(L, 0, 0)), MakeNode(ChVector3d(0, L, 0)), MakeNode(ChVector3d(0, 0, L)), MakeNode(ChVector3d(0, 0, 0))};
    auto element = chrono_types::make_shared<ChFieldElementTetrahedron4>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
    return element;
}

// Checks of a face with the given exact area, at the interior face point (u, v)
static void CheckFace(std::shared_ptr<ChFieldElementSurface> face, double area_exact, double u, double v, int id) {
    const int n = (int)face->GetNumNodes();
    ChVector3d eta(u, v, 0);

    // Area by quadrature of the area scale
    double area = 0;
    for (int i = 0; i < face->GetNumQuadraturePointsForOrder(2); i++) {
        double w;
        ChVector3d coords;
        ChMatrix33d J;
        face->GetMaterialPointWeight(2, i, w, coords);
        area += w * face->ComputeJ(coords, J);
    }
    EXPECT_NEAR(area, area_exact, 1e-12 * area_exact) << "face " << id;

    // Jacobian: tangents, unit normal in the third column, area scale
    ChMatrix33d J;
    double detJ = face->ComputeJ(eta, J);
    ChVector3d tu(J.col(0)), tv(J.col(1)), nJ(J.col(2));
    EXPECT_NEAR(detJ, Vcross(tu, tv).Length(), 1e-12 * detJ) << "face " << id;
    EXPECT_NEAR(nJ.Length(), 1.0, 1e-12) << "face " << id;
    EXPECT_NEAR(Vdot(nJ, tu), 0.0, 1e-12) << "face " << id;
    EXPECT_NEAR(Vdot(nJ, tv), 0.0, 1e-12) << "face " << id;
    ChVector3d normal = face->ComputeNormal(u, v);
    EXPECT_NEAR(std::abs(Vdot(nJ, normal)), 1.0, 1e-12) << "face " << id;

    // dN/de against central differences of N
    ChMatrixDynamic<> dNde;
    face->ComputedNde(eta, dNde);
    ASSERT_EQ(dNde.rows(), 2);
    ASSERT_EQ(dNde.cols(), n);
    const double h = 1e-6;
    for (int k = 0; k < 2; k++) {
        ChVector3d d = VNULL;
        d[k] = h;
        ChRowVectorDynamic<> Np(n), Nm(n);
        face->ComputeN(eta + d, Np);
        face->ComputeN(eta - d, Nm);
        for (int i = 0; i < n; i++)
            EXPECT_NEAR(dNde(k, i), (Np(i) - Nm(i)) / (2 * h), 1e-8) << "face " << id << ", dN" << i << "/de" << k;
    }

    // Surface gradient of a linear field f = g.X
    ChVector3d g(1.5, -2.0, 0.7);
    ChMatrixDynamic<> dNdX;
    face->ComputedNdX(eta, dNdX);
    ChVector3d grad = VNULL;
    for (int i = 0; i < n; i++) {
        ChVector3d Xi = *std::static_pointer_cast<ChNodeFEAfieldXYZ>(face->GetNode(i));
        grad += ChVector3d(dNdX(0, i), dNdX(1, i), dNdX(2, i)) * Vdot(g, Xi);
    }
    ChVector3d grad_exact = g - Vdot(g, nJ) * nJ;
    EXPECT_NEAR((grad - grad_exact).Length(), 0.0, 1e-10 * g.Length()) << "face " << id;

    // Uniform heat flux: nodal loads sum to flux * area
    auto field = chrono_types::make_shared<ChFieldTemperature>();
    for (int i = 0; i < n; i++)
        field->AddNode(std::static_pointer_cast<ChNodeFEAfieldXYZ>(face->GetNode(i)));
    auto loadable = chrono_types::make_shared<ChFieldElementLoadableSurface>(face, field);
    ChLoaderHeatFlux flux(loadable);
    flux.SetSurfaceHeatFlux(250.0);
    flux.SetIntegrationPoints(2);
    flux.ComputeQ(nullptr, nullptr);
    EXPECT_NEAR(flux.Q.sum(), 250.0 * area_exact, 1e-12 * 250.0 * area_exact) << "face " << id;
}

TEST(FEA_field_face_elements, hexahedron8_faces) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateBox(nodes);
    const double areas[6] = {b * c, b * c, a * c, a * c, a * b, a * b};
    for (int id = 0; id < 6; id++)
        CheckFace(chrono_types::make_shared<ChFieldHexahedron8Face>(element, id), areas[id], 0.2, -0.4, id);
}

TEST(FEA_field_face_elements, tetrahedron4_faces) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(nodes);
    const double areas[4] = {L * L / 2, L * L / 2, L * L / 2, std::sqrt(3.0) / 2 * L * L};
    for (int id = 0; id < 4; id++)
        CheckFace(chrono_types::make_shared<ChFieldTetrahedron4Face>(element, id), areas[id], 0.2, 0.3, id);
}

TEST(FEA_field_face_elements, hexahedron8_face_hand_values) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateBox(nodes);
    ChFieldHexahedron8Face face(element, 5);  // eta2 = +1, nodes 4, 5, 6, 7
    for (int i = 0; i < 4; i++)
        ASSERT_EQ(face.GetNode(i), nodes[4 + i]);

    const double u = 0.2, v = -0.4;
    ChMatrixDynamic<> dNde;
    face.ComputedNde(ChVector3d(u, v, 0), dNde);
    const double dNdu[4] = {-(1 - v) / 4, (1 - v) / 4, (1 + v) / 4, -(1 + v) / 4};
    const double dNdv[4] = {-(1 - u) / 4, -(1 + u) / 4, (1 + u) / 4, (1 - u) / 4};
    for (int i = 0; i < 4; i++) {
        EXPECT_NEAR(dNde(0, i), dNdu[i], 1e-15) << "node " << i;
        EXPECT_NEAR(dNde(1, i), dNdv[i], 1e-15) << "node " << i;
    }

    ChMatrix33d J;
    double detJ = face.ComputeJ(ChVector3d(u, v, 0), J);
    EXPECT_NEAR(detJ, a * b / 4, 1e-15);
    EXPECT_NEAR((ChVector3d(J.col(0)) - ChVector3d(a / 2, 0, 0)).Length(), 0.0, 1e-15);
    EXPECT_NEAR((ChVector3d(J.col(1)) - ChVector3d(0, b / 2, 0)).Length(), 0.0, 1e-15);
    EXPECT_NEAR((ChVector3d(J.col(2)) - ChVector3d(0, 0, 1)).Length(), 0.0, 1e-15);

    // Surface gradient: dN/dX = dN/du * 2/a, dN/dY = dN/dv * 2/b, no normal component
    ChMatrixDynamic<> dNdX;
    face.ComputedNdX(ChVector3d(u, v, 0), dNdX);
    for (int i = 0; i < 4; i++) {
        EXPECT_NEAR(dNdX(0, i), dNdu[i] * 2 / a, 1e-12) << "node " << i;
        EXPECT_NEAR(dNdX(1, i), dNdv[i] * 2 / b, 1e-12) << "node " << i;
        EXPECT_NEAR(dNdX(2, i), 0.0, 1e-12) << "node " << i;
    }
}

TEST(FEA_field_face_elements, tetrahedron4_face_hand_values) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(nodes);
    ChFieldTetrahedron4Face face(element, 3);  // opposite node 3: nodes 0, 1, 2
    for (int i = 0; i < 3; i++)
        ASSERT_EQ(face.GetNode(i), nodes[i]);

    ChMatrixDynamic<> dNde;
    face.ComputedNde(ChVector3d(0.2, 0.3, 0), dNde);
    const double dNdu[3] = {1, 0, -1};
    const double dNdv[3] = {0, 1, -1};
    for (int i = 0; i < 3; i++) {
        EXPECT_NEAR(dNde(0, i), dNdu[i], 1e-15) << "node " << i;
        EXPECT_NEAR(dNde(1, i), dNdv[i], 1e-15) << "node " << i;
    }

    // dX/du = X0 - X2, dX/dv = X1 - X2, area scale |(L,0,-L) x (0,L,-L)| = sqrt(3)*L^2, normal (1,1,1)/sqrt(3)
    ChMatrix33d J;
    double detJ = face.ComputeJ(ChVector3d(0.2, 0.3, 0), J);
    EXPECT_NEAR(detJ, std::sqrt(3.0) * L * L, 1e-14);
    EXPECT_NEAR((ChVector3d(J.col(0)) - ChVector3d(L, 0, -L)).Length(), 0.0, 1e-14);
    EXPECT_NEAR((ChVector3d(J.col(1)) - ChVector3d(0, L, -L)).Length(), 0.0, 1e-14);
    EXPECT_NEAR((ChVector3d(J.col(2)) - ChVector3d(1, 1, 1) / std::sqrt(3.0)).Length(), 0.0, 1e-14);
}
