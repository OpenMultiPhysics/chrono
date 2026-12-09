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
// Test of the default handling of dynamic added mass data in ChPreciceAdapter (no preCICE participant is created):
// - OnWriteDataAM leaves the zero-initialized blocks unchanged (no added mass increment from this participant)
// - OnReadDataAM stores the received blocks, available through GetReceivedAddedMass; a new call supersedes the
//   previous one (increments are not cumulative over time)
//
// =============================================================================

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "chrono_precice/ChPreciceAdapter.h"

using namespace chrono;
using namespace chrono::ch_precice;

// Minimal preCICE configuration (parsed by the adapter constructor; no coupling is set up)
static std::string WriteConfig() {
    auto filename = (std::filesystem::temp_directory_path() / "chrono_utest_precice_config.xml").string();
    std::ofstream xml(filename);
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n<precice-configuration>\n</precice-configuration>\n";
    return filename;
}

// Adapter that relies on the default added mass handling of the base class
class TestAdapter : public ChPreciceAdapter {
  public:
    TestAdapter(const std::string& config) : ChPreciceAdapter(config, "test") {}

    using ChPreciceAdapter::OnReadDataAM;
    using ChPreciceAdapter::OnWriteDataAM;

  private:
    virtual void InitializeParticipant() override {}
    virtual void OnReadData() override {}
    virtual void OnWriteData() override {}
    virtual void OnReadCheckpoint(double time) override {}
    virtual void OnWriteCheckpoint(double time) override {}
    virtual void AdvanceParticipant(double time, double time_step) override {}
    virtual void OnWriteOutput(int frame, double time) override {}
};

// Added mass block of a body: diagonal mass and inertia terms with a symmetric surge-pitch coupling
static ChMatrix66d AddedMassBlock(double m) {
    ChMatrix66d A;
    A.setZero();
    for (int i = 0; i < 3; i++) {
        A(i, i) = m;
        A(i + 3, i + 3) = 0.1 * m;
    }
    A(0, 4) = A(4, 0) = 0.01 * m;
    return A;
}

TEST(ChPreciceAdapter, added_mass_defaults) {
    auto config = WriteConfig();
    TestAdapter adapter(config);
    std::filesystem::remove(config);

    EXPECT_TRUE(adapter.GetReceivedAddedMass().empty());

    // Sending participant: no increment, the zero-initialized blocks are sent unchanged
    std::vector<ChMatrix66d> out(2, ChMatrix66d::Zero());
    EXPECT_NO_THROW(adapter.OnWriteDataAM(out));
    ASSERT_EQ(out.size(), 2u);
    for (const auto& block : out)
        EXPECT_EQ(block.norm(), 0.0);

    // Receiving participant: the blocks are kept
    std::vector<ChMatrix66d> in1 = {AddedMassBlock(1000), AddedMassBlock(250)};
    EXPECT_NO_THROW(adapter.OnReadDataAM(in1));
    ASSERT_EQ(adapter.GetReceivedAddedMass().size(), 2u);
    for (size_t i = 0; i < in1.size(); i++)
        EXPECT_EQ((adapter.GetReceivedAddedMass()[i] - in1[i]).norm(), 0.0);

    // A new set of increments replaces the previous one
    std::vector<ChMatrix66d> in2 = {AddedMassBlock(-50), AddedMassBlock(10)};
    adapter.OnReadDataAM(in2);
    ASSERT_EQ(adapter.GetReceivedAddedMass().size(), 2u);
    for (size_t i = 0; i < in2.size(); i++)
        EXPECT_EQ((adapter.GetReceivedAddedMass()[i] - in2[i]).norm(), 0.0);
}
