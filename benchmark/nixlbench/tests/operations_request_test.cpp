/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "worker/nixl/operations_request.h"

#include <gtest/gtest.h>

#include <atomic>
#include <cstdlib>

namespace {

struct testAgent {
    bool complete = false;
    int releases = 0;

    nixl_status_t
    getXferStatus(int *) const {
        return complete ? NIXL_SUCCESS : NIXL_IN_PROG;
    }

    nixl_status_t
    releaseXferReq(int *) {
        EXPECT_TRUE(complete);
        return ++releases == 1 ? NIXL_ERR_REPOST_ACTIVE : NIXL_SUCCESS;
    }
};

TEST(OperationsRequestCleanup, HoldsRequestThroughRefusedRelease) {
    testAgent agent;
    int handle = 0;
    int *request = &handle;
    std::atomic<bool> stop_issuing{false};
    int progress_calls = 0;
    nixlbench::finishOperationsRequest(agent, request, nullptr, stop_issuing, [&] {
        EXPECT_EQ(request, &handle);
        EXPECT_EQ(agent.releases, progress_calls);
        EXPECT_EQ(stop_issuing.load(), progress_calls != 0);
        ++progress_calls;
        agent.complete = true;
        return NIXL_SUCCESS;
    });
    EXPECT_EQ(progress_calls, 2);
    EXPECT_EQ(agent.releases, 2);
    EXPECT_EQ(request, nullptr);
    EXPECT_TRUE(stop_issuing.load());
}

TEST(OperationsRequestCleanup, ExitsWithoutUnwindingWithAnInterruptedRequest) {
    testAgent agent;
    int handle = 0;
    int *request = &handle;
    const std::atomic<int> interrupted{1};
    std::atomic<bool> stop_issuing{true};
    EXPECT_EXIT(nixlbench::finishOperationsRequest(
                    agent, request, &interrupted, stop_issuing, [] { return NIXL_SUCCESS; }),
                testing::ExitedWithCode(EXIT_FAILURE),
                "interrupted with an outstanding request");
}

} // namespace
