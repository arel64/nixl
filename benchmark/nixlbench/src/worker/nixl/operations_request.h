/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef NIXLBENCH_OPERATIONS_REQUEST_H
#define NIXLBENCH_OPERATIONS_REQUEST_H

#include "nixl_types.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <thread>

namespace nixlbench {

[[noreturn]] inline void
abortOperationsCleanup(const char *reason) {
    std::cerr << "Cannot safely release operations request: " << reason << std::endl;
    std::_Exit(EXIT_FAILURE);
}

// The caller can recycle prepared lists and buffers only after the request is released.
template<typename Agent, typename Request, typename Progress>
void
finishOperationsRequest(Agent &agent,
                        Request *&request,
                        const std::atomic<int> *interrupted,
                        std::atomic<bool> &stop_issuing,
                        Progress progress) {
    while (request) {
        if (agent.getXferStatus(request) != NIXL_IN_PROG) {
            const auto status = agent.releaseXferReq(request);
            if (status == NIXL_SUCCESS) {
                request = nullptr;
                return;
            }
            stop_issuing.store(true);
            if (status != NIXL_ERR_REPOST_ACTIVE) {
                abortOperationsCleanup("request release failed");
            }
        }
        if (interrupted && interrupted->load()) {
            abortOperationsCleanup("interrupted with an outstanding request");
        }
        if (progress() != NIXL_SUCCESS) {
            abortOperationsCleanup("notification progress failed with an outstanding request");
        }
        std::this_thread::yield();
    }
}

} // namespace nixlbench

#endif
