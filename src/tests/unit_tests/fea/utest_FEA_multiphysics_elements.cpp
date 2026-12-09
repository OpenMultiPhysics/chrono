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
// Unit tests for the default integration and the faces of the multiphysics
// solid elements.
//
// - Mass and capacity matrices of ChFieldElementTetrahedron4: with linear shape
//   functions the consistent matrices are, per field component,
//      M_ij = rho * V / 20 * (1 + delta_ij)
//   which needs a quadrature rule of degree 2. A single point gives a rank-one
//   matrix (rho * V / 16 in every entry), in which only the mean of the nodal
//   values has inertia.
// - Faces of ChFieldElementHexahedron8 and ChFieldElementTetrahedron4: the face
//   nodes are counterclockwise seen from outside the element, i.e. the normal
//   (x1 - x0) x (x2 - x0) of the face points outward and agrees with
//   ComputeNormal(). Contact surfaces built from the element faces rely on this.
// - Lumped mass of ChFEModelDeformation and ChFEModelThermoDeformation: diagonal
//   and positive, with the row sums of the consistent matrix (same total mass,
//   center of mass and gravity loads); the heat capacity stays consistent.
//   A single element falls with acceleration g with both mass matrices. The
//   lowest axial frequency of a bar of 10 hexahedra matches the discrete
//   solution, 0.103 % below (lumped) and above (consistent) the exact value.
//
// =============================================================================

#include <cmath>

#include "chrono/physics/ChSystemNSC.h"
#include "chrono/solver/ChDirectSolverLS.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"
#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermoDeformation.h"
#include "chrono/fea/multiphysics/ChFEModelThermal.h"
#include "chrono/fea/multiphysics/ChMaterial3DThermalLinear.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4.h"
#include "chrono/fea/multiphysics/ChFieldElementTetrahedron4Face.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8Face.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

// Tetrahedron with node 3 at the origin and nodes 0, 1, 2 on the axes (positive orientation), edge length L
static std::shared_ptr<ChFieldElementTetrahedron4> CreateTetrahedron(double L, std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes) {
    ChVector3d X[4] = {ChVector3d(L, 0, 0), ChVector3d(0, L, 0), ChVector3d(0, 0, L), ChVector3d(0, 0, 0)};
    nodes.clear();
    for (int i = 0; i < 4; i++) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(X[i]);
        nodes.push_back(node);
    }
    auto element = chrono_types::make_shared<ChFieldElementTetrahedron4>();
    element->SetNodes(nodes[0], nodes[1], nodes[2], nodes[3]);
    return element;
}

TEST(FEA_multiphysics_elements, tetrahedron4_mass_matrix) {
    const double L = 0.1;
    const double rho = 1200;
    const double V = L * L * L / 6;

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(L, nodes);

    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
    material->SetDensity(rho);
    model->material = material;
    model->AddElement(element);
    for (auto& node : nodes)
        field->AddNode(node);
    model->InitialDataSetup();

    ChMatrixDynamic<> M(12, 12);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), M, 0, 0, 1);

    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            for (int k = 0; k < 3; k++)
                for (int l = 0; l < 3; l++) {
                    double expected = (k == l) ? rho * V / 20 * (i == j ? 2 : 1) : 0;
                    EXPECT_NEAR(M(3 * i + k, 3 * j + l), expected, 1e-12 * rho * V) << "i=" << i << " j=" << j << " k=" << k << " l=" << l;
                }

    // The mass matrix is positive definite: smallest eigenvalue rho*V/20
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(M);
    EXPECT_NEAR(eig.eigenvalues().minCoeff(), rho * V / 20, 1e-9 * rho * V);
}

TEST(FEA_multiphysics_elements, tetrahedron4_capacity_matrix) {
    const double L = 0.1;
    const double rho = 2700;
    const double c = 900;
    const double V = L * L * L / 6;

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(L, nodes);

    auto field = chrono_types::make_shared<ChFieldTemperature>();
    auto model = chrono_types::make_shared<ChFEModelThermal>(field);
    auto material = chrono_types::make_shared<ChMaterial3DThermalLinear>();
    material->SetDensity(rho);
    material->SetSpecificHeatCapacity(c);
    model->material = material;
    model->AddElement(element);
    for (auto& node : nodes)
        field->AddNode(node);
    model->InitialDataSetup();

    ChMatrixDynamic<> C(4, 4);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), C, 0, 0, 1);

    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            EXPECT_NEAR(C(i, j), rho * c * V / 20 * (i == j ? 2 : 1), 1e-12 * rho * c * V) << "i=" << i << " j=" << j;
}

// Checks that the faces of a volume element are counterclockwise seen from outside
static void CheckFaceOrientation(std::shared_ptr<ChFieldElementSurface> face, const ChVector3d& element_center, int id) {
    ChVector3d x[4];
    ChVector3d face_center = VNULL;
    unsigned int n = face->GetNumNodes();
    for (unsigned int i = 0; i < n; i++) {
        x[i] = *std::static_pointer_cast<ChNodeFEAfieldXYZ>(face->GetNode(i));
        face_center += x[i] / n;
    }
    ChVector3d outward = (face_center - element_center).GetNormalized();
    // normals of the triangles (0,1,2) and, for quadrilaterals, (0,2,3)
    ChVector3d n1 = Vcross(x[1] - x[0], x[2] - x[0]).GetNormalized();
    EXPECT_GT(Vdot(n1, outward), 0.5) << "face " << id;
    if (n == 4) {
        ChVector3d n2 = Vcross(x[2] - x[0], x[3] - x[0]).GetNormalized();
        EXPECT_GT(Vdot(n2, outward), 0.5) << "face " << id;
    }
    ChVector3d normal = face->ComputeNormal(0.25, 0.25);
    EXPECT_NEAR(Vdot(normal, n1), 1.0, 1e-12) << "face " << id;
}

TEST(FEA_multiphysics_elements, hexahedron8_face_orientation) {
    // Box 0.3 x 0.2 x 0.1, nodes 0-3 at z = 0 and 4-7 at z = 0.1, counterclockwise seen from +z
    ChVector3d X[8] = {ChVector3d(0, 0, 0),   ChVector3d(0.3, 0, 0),   ChVector3d(0.3, 0.2, 0),   ChVector3d(0, 0.2, 0),
                       ChVector3d(0, 0, 0.1), ChVector3d(0.3, 0, 0.1), ChVector3d(0.3, 0.2, 0.1), ChVector3d(0, 0.2, 0.1)};
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    ChVector3d center = VNULL;
    for (int i = 0; i < 8; i++) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(X[i]);
        nodes.push_back(node);
        center += X[i] / 8;
    }
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});

    for (int id = 0; id < 6; id++)
        CheckFaceOrientation(chrono_types::make_shared<ChFieldHexahedron8Face>(element, id), center, id);
}

TEST(FEA_multiphysics_elements, tetrahedron4_face_orientation) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(0.1, nodes);
    ChVector3d center = VNULL;
    for (auto& node : nodes)
        center += *node / 4;

    for (int id = 0; id < 4; id++)
        CheckFaceOrientation(chrono_types::make_shared<ChFieldTetrahedron4Face>(element, id), center, id);
}

// -----------------------------------------------------------------------------
// Lumped mass (ChFEModelDeformation::SetLumpedMass, ChFEModelThermoDeformation::SetLumpedMass)

// Hexahedron on the corners of a box 0.3 x 0.2 x 0.1, optionally distorted (not a parallelepiped)
static std::shared_ptr<ChFieldElementHexahedron8> CreateHexahedron(bool distorted, std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes) {
    ChVector3d X[8] = {ChVector3d(0, 0, 0),   ChVector3d(0.3, 0, 0),   ChVector3d(0.3, 0.2, 0),   ChVector3d(0, 0.2, 0),
                       ChVector3d(0, 0, 0.1), ChVector3d(0.3, 0, 0.1), ChVector3d(0.3, 0.2, 0.1), ChVector3d(0, 0.2, 0.1)};
    if (distorted) {
        X[2] += ChVector3d(0.05, 0.03, 0.01);
        X[5] += ChVector3d(-0.02, 0.01, 0.04);
        X[7] += ChVector3d(0.01, -0.03, 0.02);
    }
    nodes.clear();
    for (int i = 0; i < 8; i++) {
        auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
        node->Set(X[i]);
        nodes.push_back(node);
    }
    auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
    element->SetNodes({nodes[0], nodes[1], nodes[2], nodes[3], nodes[4], nodes[5], nodes[6], nodes[7]});
    return element;
}

// Volume of an element, by its own quadrature
static double ElementVolume(std::shared_ptr<ChFieldElement> element) {
    double V = 0;
    for (int i = 0; i < element->GetNumMaterialPoints(); i++) {
        double w;
        ChVector3d eta;
        ChMatrix33d J;
        element->GetMaterialPointWeight(element->GetQuadratureOrder(), i, w, eta);
        V += w * element->ComputeJ(eta, J);
    }
    return V;
}

// Mass matrix of one element in a ChFEModelDeformation, consistent or lumped
static ChMatrixDynamic<> DeformationMass(std::shared_ptr<ChFieldElement> element, const std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes, double rho, bool lumped) {
    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
    material->SetDensity(rho);
    model->material = material;
    model->SetLumpedMass(lumped);
    model->AddElement(element);
    for (auto& node : nodes)
        field->AddNode(node);
    model->InitialDataSetup();
    int n = 3 * (int)nodes.size();
    ChMatrixDynamic<> M(n, n);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), M, 0, 0, 1);
    return M;
}

// The lumped mass matrix is diagonal and positive, with the row sums of the consistent matrix on the diagonal:
// same total mass rho*V per direction, same first moment (center of mass) and same nodal loads of a uniform field.
static void CheckLumpedMass(std::shared_ptr<ChFieldElement> element, const std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes) {
    const double rho = 1500;
    double V = ElementVolume(element);
    ChMatrixDynamic<> Mc = DeformationMass(element, nodes, rho, false);
    ChMatrixDynamic<> Ml = DeformationMass(element, nodes, rho, true);
    int n = (int)Mc.rows();
    double tol = 1e-12 * rho * V;

    EXPECT_NEAR((Ml - ChMatrixDynamic<>(Ml.diagonal().asDiagonal())).cwiseAbs().maxCoeff(), 0, tol);
    for (int r = 0; r < n; r++) {
        EXPECT_GT(Ml(r, r), 0);
        EXPECT_NEAR(Ml(r, r), Mc.row(r).sum(), tol);
    }
    for (int k = 0; k < 3; k++) {
        double mass = 0;
        ChVector3d moment_l = VNULL, moment_c = VNULL;
        for (size_t i = 0; i < nodes.size(); i++) {
            mass += Ml(3 * i + k, 3 * i + k);
            moment_l += Ml(3 * i + k, 3 * i + k) * (*nodes[i]);
            for (size_t j = 0; j < nodes.size(); j++)
                moment_c += Mc(3 * i + k, 3 * j + k) * (*nodes[j]);
        }
        EXPECT_NEAR(mass, rho * V, tol);
        EXPECT_NEAR((moment_l - moment_c).Length(), 0, tol);
    }
}

TEST(FEA_multiphysics_elements, tetrahedron4_lumped_mass) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(0.1, nodes);
    CheckLumpedMass(element, nodes);

    // linear tetrahedron: rho*V/4 at each node
    const double rho = 1500;
    const double V = 0.1 * 0.1 * 0.1 / 6;
    ChMatrixDynamic<> Ml = DeformationMass(element, nodes, rho, true);
    for (int r = 0; r < 12; r++)
        EXPECT_NEAR(Ml(r, r), rho * V / 4, 1e-12 * rho * V);
}

TEST(FEA_multiphysics_elements, hexahedron8_lumped_mass) {
    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto box = CreateHexahedron(false, nodes);
    CheckLumpedMass(box, nodes);

    // box: rho*V/8 at each node
    const double rho = 1500;
    const double V = 0.3 * 0.2 * 0.1;
    ChMatrixDynamic<> Ml = DeformationMass(box, nodes, rho, true);
    for (int r = 0; r < 24; r++)
        EXPECT_NEAR(Ml(r, r), rho * V / 8, 1e-12 * rho * V);

    auto distorted = CreateHexahedron(true, nodes);
    CheckLumpedMass(distorted, nodes);
}

TEST(FEA_multiphysics_elements, thermodeformation_lumped_mass) {
    // Lumped mass of the displacement field; the heat capacity matrix stays consistent
    const double L = 0.1;
    const double rho = 2700;
    const double c = 900;
    const double V = L * L * L / 6;

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    auto element = CreateTetrahedron(L, nodes);

    auto temperature = chrono_types::make_shared<ChFieldTemperature>();
    auto displacement = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelThermoDeformation>(temperature, displacement);
    auto thermal = chrono_types::make_shared<ChMaterial3DThermalLinear>();
    thermal->SetSpecificHeatCapacity(c);
    model->material_thermalstress->material_thermal = thermal;
    model->material_thermalstress->SetDensity(rho);
    model->SetLumpedMass(true);
    model->AddElement(element);
    for (auto& node : nodes) {
        temperature->AddNode(node);
        displacement->AddNode(node);
    }
    model->InitialDataSetup();

    // element coordinates: 4 temperatures, then 4 x 3 positions
    ChMatrixDynamic<> H(16, 16);
    model->ElementComputeKRMmatrices(element, model->ElementData(element), H, 0, 0, 1);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            EXPECT_NEAR(H(i, j), rho * c * V / 20 * (i == j ? 2 : 1), 1e-12 * rho * c * V);
    for (int r = 4; r < 16; r++)
        for (int s = 0; s < 16; s++)
            EXPECT_NEAR(H(r, s), r == s ? rho * V / 4 : 0, 1e-12 * rho * V);
}

// A single element falling under the automatic gravity load of its model moves rigidly with acceleration g,
// with the consistent and with the lumped mass: the nodal gravity loads equal M*g in both cases.
static void CheckFreeFall(std::shared_ptr<ChFieldElement> element, const std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>>& nodes, bool lumped) {
    const ChVector3d g(0, 0, -9.81);
    const double h = 1e-3;
    const int num_steps = 20;

    ChSystemNSC sys;
    sys.SetSolver(chrono_types::make_shared<ChSolverSparseLU>());
    sys.SetTimestepperType(ChTimestepper::Type::EULER_IMPLICIT_LINEARIZED);

    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    sys.Add(field);
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
    auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
    material->SetDensity(1000);
    material->SetYoungModulus(1e6);
    material->SetPoissonRatio(0.3);
    model->material = material;
    model->SetLumpedMass(lumped);
    model->SetAutomaticGravity(true, g);
    sys.Add(model);
    model->AddElement(element);
    for (auto& node : nodes)
        field->AddNode(node);

    for (int i = 0; i < num_steps; i++)
        sys.DoStepDynamics(h);

    // linearized implicit Euler: v_n = g*n*h, x_n = x_0 + g*h^2*n*(n+1)/2
    ChVector3d v_expected = g * (num_steps * h);
    ChVector3d dx_expected = g * (h * h * num_steps * (num_steps + 1) / 2);
    for (auto& node : nodes) {
        const auto& data = field->NodeData(node);
        EXPECT_NEAR((data.GetPosDt() - v_expected).Length(), 0, 1e-9) << (lumped ? "lumped" : "consistent");
        EXPECT_NEAR((data.GetPos() - *node - dx_expected).Length(), 0, 1e-9) << (lumped ? "lumped" : "consistent");
    }
}

TEST(FEA_multiphysics_elements, free_fall) {
    for (bool lumped : {false, true}) {
        std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
        auto tetra = CreateTetrahedron(0.1, nodes);
        CheckFreeFall(tetra, nodes, lumped);
        auto hexa = CreateHexahedron(false, nodes);
        CheckFreeFall(hexa, nodes, lumped);
    }
}

// Lowest axial frequency of a bar of n hexahedra (length L, fixed at x = 0, free at x = L, Poisson ratio 0, only
// the axial displacements free). The discrete mode is sin(k*x) with k = pi/(2*L) for both mass matrices, and with
// s = sin(k*h/2) the frequencies are
//    lumped:     omega = (2*c/h) * s                          (below the exact c*k)
//    consistent: omega = (2*c/h) * s / sqrt(1 - 2/3 * s^2)    (above the exact c*k)
// For n = 10: 0.99897 and 1.00103 times the exact value c*k.
TEST(FEA_multiphysics_elements, bar_axial_frequency) {
    const int n = 10;
    const double L = 1, b = 0.1, h = L / n;
    const double E = 2e7, rho = 1000;
    const double c = std::sqrt(E / rho);
    const double k = CH_PI / (2 * L);
    const double s = std::sin(k * h / 2);
    const double omega_lumped = 2 * c / h * s;
    const double omega_consistent = omega_lumped / std::sqrt(1 - 2.0 / 3 * s * s);

    for (bool lumped : {false, true}) {
        auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
        auto model = chrono_types::make_shared<ChFEModelDeformation>(field);
        auto material = chrono_types::make_shared<ChMaterial3DStressStVenant>();
        material->SetDensity(rho);
        material->SetYoungModulus(E);
        material->SetPoissonRatio(0);
        model->material = material;
        model->SetLumpedMass(lumped);

        // nodes: 4 per section, index 4*i + corner
        std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
        for (int i = 0; i <= n; i++)
            for (int q = 0; q < 4; q++) {
                auto node = chrono_types::make_shared<ChNodeFEAfieldXYZ>();
                node->Set(ChVector3d(i * h, (q == 1 || q == 2) ? b : 0, (q >= 2) ? b : 0));
                nodes.push_back(node);
                field->AddNode(node);
            }
        // corners of section i: (y,z) = (0,0), (b,0), (b,b), (0,b); hexahedron nodes counterclockwise about +z
        std::vector<std::shared_ptr<ChFieldElementHexahedron8>> elements;
        std::vector<std::array<int, 8>> connectivity;
        for (int i = 0; i < n; i++) {
            int a = 4 * i, f = 4 * (i + 1);
            std::array<int, 8> e = {a, f, f + 1, a + 1, a + 3, f + 3, f + 2, a + 2};
            auto element = chrono_types::make_shared<ChFieldElementHexahedron8>();
            element->SetNodes({nodes[e[0]], nodes[e[1]], nodes[e[2]], nodes[e[3]], nodes[e[4]], nodes[e[5]], nodes[e[6]], nodes[e[7]]});
            ASSERT_GT(ElementVolume(element), 0);
            model->AddElement(element);
            elements.push_back(element);
            connectivity.push_back(e);
        }
        model->InitialDataSetup();

        // global K and M of the axial (x) displacements of the free nodes (sections 1..n)
        int m = 4 * n;
        ChMatrixDynamic<> K(m, m), M(m, m);
        K.setZero();
        M.setZero();
        for (int ie = 0; ie < n; ie++) {
            ChMatrixDynamic<> Ke(24, 24), Me(24, 24);
            model->ElementComputeKRMmatrices(elements[ie], model->ElementData(elements[ie]), Ke, 1, 0, 0);
            model->ElementComputeKRMmatrices(elements[ie], model->ElementData(elements[ie]), Me, 0, 0, 1);
            for (int a = 0; a < 8; a++)
                for (int d = 0; d < 8; d++) {
                    int ga = connectivity[ie][a] - 4, gd = connectivity[ie][d] - 4;
                    if (ga < 0 || gd < 0)
                        continue;  // fixed section at x = 0
                    K(ga, gd) += Ke(3 * a, 3 * d);
                    M(ga, gd) += Me(3 * a, 3 * d);
                }
        }
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eig(K, M);
        double omega = std::sqrt(eig.eigenvalues().minCoeff());
        double expected = lumped ? omega_lumped : omega_consistent;
        std::cout << (lumped ? "lumped" : "consistent") << " mass: lowest axial frequency " << omega / (2 * CH_PI) << " Hz, expected " << expected / (2 * CH_PI)
                  << " Hz, exact continuum " << c * k / (2 * CH_PI) << " Hz" << std::endl;
        EXPECT_NEAR(omega, expected, 1e-8 * expected);
    }
}
