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
// Test that ChField and ChFEModel iterate nodes and elements in deterministic
// insertion order (independent of heap pointer addresses) and preserve order
// after element removal.
//
// =============================================================================

#include <memory>
#include <vector>

#include "chrono/fea/multiphysics/ChFEModelDeformation.h"
#include "chrono/fea/multiphysics/ChField.h"
#include "chrono/fea/multiphysics/ChFieldElementHexahedron8.h"
#include "chrono/fea/multiphysics/ChNodeFEAfieldXYZ.h"

#include "gtest/gtest.h"

using namespace chrono;
using namespace chrono::fea;

TEST(FEADeterministicIteration, NodeAndElementInsertionOrder) {
    auto field = chrono_types::make_shared<ChFieldDisplacement3D>();
    auto model = chrono_types::make_shared<ChFEModelDeformation>(field);

    std::vector<std::shared_ptr<ChNodeFEAfieldXYZ>> nodes;
    for (int i = 0; i < 32; ++i) {
        auto n = chrono_types::make_shared<ChNodeFEAfieldXYZ>(ChVector3d(i * 0.1, (i % 4) * 0.2, (i / 4) * 0.3));
        nodes.push_back(n);
        field->AddNode(n);
    }

    // Verify field iterator matches exact insertion order
    std::vector<ChNodeFEAbase*> visited_nodes;
    for (auto it = field->CreateIteratorOnNodes(); !it->is_end(); it->next())
        visited_nodes.push_back(it->get().first.get());

    ASSERT_EQ(visited_nodes.size(), nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i)
        EXPECT_EQ(visited_nodes[i], nodes[i].get()) << "node index " << i;

    // Add 4 Hex8 elements and verify exact insertion order
    std::vector<std::shared_ptr<ChFieldElementHexahedron8>> elems;
    for (int e = 0; e < 4; ++e) {
        auto el = chrono_types::make_shared<ChFieldElementHexahedron8>();
        el->SetNodes({nodes[8 * e + 0], nodes[8 * e + 1], nodes[8 * e + 2], nodes[8 * e + 3], nodes[8 * e + 4], nodes[8 * e + 5], nodes[8 * e + 6], nodes[8 * e + 7]});
        elems.push_back(el);
        model->AddElement(el);
    }

    std::vector<ChFieldElement*> visited_elems;
    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next())
        visited_elems.push_back(it->get_element().get());

    ASSERT_EQ(visited_elems.size(), elems.size());
    for (size_t i = 0; i < elems.size(); ++i)
        EXPECT_EQ(visited_elems[i], elems[i].get()) << "element index " << i;

    // Remove middle element and verify remaining order is preserved
    model->RemoveElement(elems[1]);
    visited_elems.clear();
    for (auto it = model->CreateIteratorOnElements(); !it->is_end(); it->next())
        visited_elems.push_back(it->get_element().get());

    ASSERT_EQ(visited_elems.size(), 3u);
    EXPECT_EQ(visited_elems[0], elems[0].get());
    EXPECT_EQ(visited_elems[1], elems[2].get());
    EXPECT_EQ(visited_elems[2], elems[3].get());
}
