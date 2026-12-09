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
// Test of the solver gravity access of ChPreciceAdapterTdpf (no preCICE participant is created). The adapter uses it
// to apply a prescribed frame acceleration a(t) along a direction d as the effective gravity g - a(t) d of the TDPF
// fluid solver (see ChPreciceAdapter::SetFrameAcceleration).
//
// =============================================================================

#include <filesystem>
#include <fstream>
#include <string>

#include "gtest/gtest.h"

#include "chrono_precice/ChPreciceAdapterTdpf.h"

using namespace chrono;
using namespace chrono::ch_precice;

TEST(ChPreciceAdapterTdpf, solver_gravity) {
    // Minimal preCICE configuration (parsed by the adapter constructor; no coupling is set up)
    auto config = (std::filesystem::temp_directory_path() / "chrono_utest_precice_tdpf_config.xml").string();
    {
        std::ofstream xml(config);
        xml << "<?xml version=\"1.0\" encoding=\"UTF-8\" ?>\n<precice-configuration>\n</precice-configuration>\n";
    }

    auto sysTDPF = chrono_types::make_shared<fsi::tdpf::ChFsiFluidSystemTDPF>();
    const ChVector3d g(0, 0, -9.81);
    sysTDPF->SetGravitationalAcceleration(g);

    ChPreciceAdapterTdpf adapter(config, sysTDPF, 0.01);
    std::filesystem::remove(config);

    // The solver gravity is that of the TDPF system
    ChVector3d g0;
    ASSERT_NO_THROW(g0 = adapter.GetSolverGravity());
    EXPECT_EQ(g0, g);

    // Effective gravity with a frame acceleration of 2 m/s^2 along X: g - a d
    const ChVector3d g_eff = g - 2.0 * ChVector3d(1, 0, 0);
    ASSERT_NO_THROW(adapter.SetSolverGravity(g_eff));
    EXPECT_EQ(sysTDPF->GetGravitationalAcceleration(), g_eff);
    EXPECT_EQ(adapter.GetSolverGravity(), g_eff);
}
