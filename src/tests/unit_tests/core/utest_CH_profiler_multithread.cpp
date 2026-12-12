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
// Test thread safety and unbalanced-pop guard of ChProfileManager.
//
// =============================================================================

#include <atomic>
#include <thread>
#include <vector>

#include "chrono/utils/ChProfiler.h"

#include "gtest/gtest.h"

using namespace chrono::utils;

#ifndef CH_NO_PROFILE

TEST(ChProfiler, concurrent_worker_threads_and_unbalanced_stop) {
    // Anchor primary thread and verify reset + primary tree recording
    ChProfileManager::Reset();
    {
        CH_PROFILE("primary_scope");
        {
            CH_PROFILE("primary_child");
        }
    }

    // Extra Stop_Profile calls at the root must not null out CurrentNode
    ChProfileManager::Stop_Profile();
    ChProfileManager::Stop_Profile();
    {
        CH_PROFILE("after_extra_stop");
    }

    // Spawn worker threads hammering nested scopes and ticks concurrently
    constexpr int num_threads = 8;
    constexpr int num_iters = 500;
    std::atomic<int> completed{0};
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < num_iters; ++i) {
                CH_PROFILE("worker_outer");
                {
                    CH_PROFILE("worker_inner_a");
                }
                {
                    CH_PROFILE("worker_inner_b");
                }
            }
            // Also verify unbalanced Stop_Profile on a worker thread is safe
            ChProfileManager::Stop_Profile();
            completed.fetch_add(1, std::memory_order_relaxed);
        });
    }

    // Concurrent reads on the primary thread while workers run
    for (int i = 0; i < num_iters; ++i) {
        CH_PROFILE("primary_concurrent");
        EXPECT_GE(ChProfileManager::Get_Time_Since_Reset(), 0.0f);
    }

    for (auto& th : threads)
        th.join();

    EXPECT_EQ(completed.load(), num_threads);

    // Primary thread's profile tree must remain intact with primary_concurrent recorded
    ChProfileIterator* it = ChProfileManager::Get_Iterator();
    ASSERT_NE(it, nullptr);
    int primary_calls = 0;
    for (it->First(); !it->Is_Done(); it->Next()) {
        if (std::string(it->Get_Current_Name()) == "primary_concurrent") {
            primary_calls = it->Get_Current_Total_Calls();
        }
    }
    ChProfileManager::Release_Iterator(it);
    EXPECT_EQ(primary_calls, num_iters);
}

#else

TEST(ChProfiler, disabled_noop) {
    CH_PROFILE("noop");
    SUCCEED();
}

#endif
