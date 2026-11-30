/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "common.h"
#include "mocks/gmock_engine.h"
#include "mocks/mock_codec.h"
#include "nixl_operations_agent.h"

#include <cuda_runtime_api.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using testing::_;
using testing::HasSubstr;
using testing::NiceMock;
using testing::Return;
using testing::ThrowsMessage;

constexpr char initiator_name[] = "operations-initiator";
constexpr char target_name[] = "operations-target";

template<size_t Size>
nixlBlobDesc
describe(const std::array<uint8_t, Size> &buffer) {
    return {reinterpret_cast<uintptr_t>(buffer.data()), buffer.size(), 0};
}

nixlAgentConfig
agentConfig() {
    nixlAgentConfig cfg;
    cfg.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
    cfg.captureTelemetry = true;
    return cfg;
}

class operationsAgentTest : public testing::Test {
protected:
    void
    SetUp() override {
        int count = 0;
        const auto status = cudaGetDeviceCount(&count);
        if (status == cudaErrorInsufficientDriver || status == cudaErrorNoDevice ||
            (status == cudaSuccess && count == 0)) {
            GTEST_SKIP() << "Operations pools require a CUDA device";
        }
        ASSERT_EQ(status, cudaSuccess);
        env_.addVar("UCX_TLS", "tcp,cuda_copy");
        // These fixtures use contiguous transfers over TCP and CUDA copy.
        env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
    }

    void
    createUcx(nixlAgent &agent, nixlBackendH *&backend) {
        ASSERT_EQ(agent.createBackend("UCX", {}, backend), NIXL_SUCCESS);
    }

    void
    createMockCodec(nixlAgent &agent,
                    mocks::codecControl &control,
                    nixlBackendH *&backend,
                    nixl_b_params_t params = {{"alignment_bytes", "64"},
                                              {"granularity_bytes", "16"}}) {
        params.emplace("control", std::to_string(reinterpret_cast<uintptr_t>(&control)));
        ASSERT_EQ(agent.createBackend("MOCK_CODEC", params, backend), NIXL_SUCCESS);
    }

    void
    registerBuffer(nixlAgent &agent,
                   const nixlBlobDesc &buffer,
                   nixl_mem_t mem = DRAM_SEG,
                   const nixl_opt_args_t *opts = nullptr) {
        nixl_reg_dlist_t descs(mem);
        descs.addDesc(buffer);
        ASSERT_EQ(agent.registerMem(descs, opts), NIXL_SUCCESS);
    }

    void
    loadTarget(bool connection_only = false) {
        nixl_blob_t metadata;
        const auto status = connection_only ?
            target_->getLocalPartialMD(nixl_reg_dlist_t(DRAM_SEG), metadata) :
            target_->getLocalMD(metadata);
        ASSERT_EQ(status, NIXL_SUCCESS);
        std::string loaded_name;
        ASSERT_EQ(initiator_->loadRemoteMD(metadata, loaded_name), NIXL_SUCCESS);
        ASSERT_EQ(loaded_name, target_name);
    }

    void
    createPeers() {
        initiator_ = std::make_unique<nixlAgent>(initiator_name, agentConfig());
        target_ = std::make_unique<nixlAgent>(target_name, agentConfig());
        ASSERT_NO_FATAL_FAILURE(createUcx(*initiator_, initiatorUcx_));
        ASSERT_NO_FATAL_FAILURE(createUcx(*target_, targetUcx_));
    }

    void
    prepareBuffers() {
        ASSERT_NO_FATAL_FAILURE(registerBuffer(*initiator_, describe(local_)));
        ASSERT_NO_FATAL_FAILURE(registerBuffer(*target_, describe(remote_)));
        ASSERT_NO_FATAL_FAILURE(loadTarget());
    }

    nixl_status_t
    await(nixlOperationsAgent &operations,
          nixlOperationsXferReqH *request,
          nixl_status_t status,
          nixl_notifs_t &received) {
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
            if (target_) {
                EXPECT_EQ(target_->getNotifs(received), NIXL_SUCCESS);
            }
            status = operations.getXferStatus(request);
            if (status == NIXL_IN_PROG) {
                std::this_thread::sleep_for(1ms);
            }
        }
        return status;
    }

    gtest::ScopedEnv env_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    const gtest::LogIgnoreGuard mockPluginProbe_{
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so"};
    std::array<uint8_t, 64> local_{};
    std::array<uint8_t, 64> remote_{};
    std::unique_ptr<nixlAgent> initiator_;
    std::unique_ptr<nixlAgent> target_;
    nixlBackendH *initiatorUcx_ = nullptr;
    nixlBackendH *targetUcx_ = nullptr;
};

TEST(OperationsAgent, RequiresCoreAgent) {
    EXPECT_THROW(nixlOperationsAgent{nixlOperationsAgentConfig{}}, std::runtime_error);
}

TEST_F(operationsAgentTest, DirectReadWriteWithCorePeer) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());

    nixl_xfer_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    local_descs.addDesc(describe(local_));
    remote_descs.addDesc(describe(remote_));
    std::iota(local_.begin(), local_.end(), uint8_t{1});

    for (const auto operation : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(nixlEnumStrings::xferOpStr(operation));
        const std::string expected_notif = operation == NIXL_WRITE ? "write" : "";
        if (operation == NIXL_READ) {
            local_.fill(0);
        }
        nixl_operations_opt_args_t args;
        args.notif = operation == NIXL_WRITE ? "write" : "replaced on post";
        const auto post_notif =
            operation == NIXL_READ ? std::optional<nixl_blob_t>{""} : std::nullopt;
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(operations.createXferReq(
                      operation, local_descs, remote_descs, target_name, request, &args),
                  NIXL_SUCCESS);
        EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_NOT_POSTED);
        nixl_notifs_t received;
        ASSERT_EQ(await(operations, request, operations.postXferReq(request, post_notif), received),
                  NIXL_SUCCESS);
        EXPECT_EQ(local_, remote_);
        EXPECT_EQ(local_.front(), 1);
        nixl_xfer_telem_t telemetry;
        ASSERT_EQ(operations.getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.totalBytes, local_.size());
        EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
        ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (received.empty() && std::chrono::steady_clock::now() < deadline) {
            nixl_notifs_t unused;
            ASSERT_EQ(operations.getNotifs(unused), NIXL_SUCCESS);
            ASSERT_EQ(target_->getNotifs(received), NIXL_SUCCESS);
            if (received.empty()) {
                std::this_thread::sleep_for(1ms);
            }
        }
        EXPECT_EQ(received[initiator_name], (std::vector<nixl_blob_t>{expected_notif}));
    }
}

TEST_F(operationsAgentTest, PreparedSelectionsSurviveListReleaseAndRejectStaleMetadata) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());
    std::iota(local_.begin(), local_.end(), uint8_t{1});

    constexpr size_t block_bytes = 4;
    constexpr size_t stride = 8;
    nixl_stride_dlist_t local_descs(DRAM_SEG), remote_descs(DRAM_SEG);
    local_descs.addDesc({describe(local_).addr, block_bytes, 0, stride, 4});
    remote_descs.addDesc({describe(remote_).addr, block_bytes, 0, stride, 4});
    const std::array local_indices{3, 0};
    const std::array remote_indices{1, 2};
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local_descs, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote_descs, remote_list), NIXL_SUCCESS);

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    ASSERT_EQ(initiator_->invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(loadTarget());

    const gtest::LogIgnoreGuard stale_request("not posting stale handle");
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(operations.getXferStatus(request), NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

    const gtest::LogIgnoreGuard stale_list("prepped descriptor lists must be re-created");
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(request, nullptr);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote_descs, remote_list), NIXL_SUCCESS);

    std::array<uint8_t, 64> expected_remote{};
    for (size_t i = 0; i < local_indices.size(); ++i) {
        std::copy_n(local_.begin() + local_indices[i] * stride,
                    block_bytes,
                    expected_remote.begin() + remote_indices[i] * stride);
    }
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_WRITE, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    nixl_notifs_t received;
    ASSERT_EQ(await(operations, request, operations.postXferReq(request), received), NIXL_SUCCESS);
    EXPECT_EQ(remote_, expected_remote);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);

    local_.fill(0);
    ASSERT_EQ(operations.makeXferReq(
                  NIXL_READ, local_list, local_indices, remote_list, remote_indices, request),
              NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(await(operations, request, operations.postXferReq(request), received), NIXL_SUCCESS);
    ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
    std::array<uint8_t, 64> expected_local{};
    for (size_t i = 0; i < local_indices.size(); ++i) {
        std::copy_n(expected_remote.begin() + remote_indices[i] * stride,
                    block_bytes,
                    expected_local.begin() + local_indices[i] * stride);
    }
    EXPECT_EQ(local_, expected_local);
}

TEST_F(operationsAgentTest, DuplicateAttachmentKeepsOriginalCallbackAndRollsBackPools) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixl_blob_t baseline;
    ASSERT_EQ(target_->getLocalMD(baseline), NIXL_SUCCESS);
    const nixlOperationsAgentConfig cfg{.agent = target_.get(), .backends = {}};
    {
        nixlOperationsAgent operations(cfg);
        nixl_blob_t attached, after_duplicate;
        ASSERT_EQ(target_->getLocalMD(attached), NIXL_SUCCESS);
        EXPECT_NE(attached, baseline);
        EXPECT_THROW(nixlOperationsAgent{cfg}, std::runtime_error);
        ASSERT_EQ(target_->getLocalMD(after_duplicate), NIXL_SUCCESS);
        EXPECT_EQ(after_duplicate, attached);

        ASSERT_NO_FATAL_FAILURE(loadTarget(true));
        ASSERT_EQ(initiator_->genNotif(target_name, "_NIXLS_unknown"), NIXL_SUCCESS);
        ASSERT_EQ(initiator_->genNotif(target_name, "application"), NIXL_SUCCESS);
        nixl_notifs_t received;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (received.empty() && std::chrono::steady_clock::now() < deadline) {
            ASSERT_EQ(operations.getNotifs(received), NIXL_SUCCESS);
            nixl_notifs_t unused;
            ASSERT_EQ(initiator_->getNotifs(unused), NIXL_SUCCESS);
            if (received.empty()) {
                std::this_thread::sleep_for(1ms);
            }
        }
        EXPECT_EQ(received[initiator_name], (std::vector<nixl_blob_t>{"application"}));
    }
    nixl_blob_t detached;
    ASSERT_EQ(target_->getLocalMD(detached), NIXL_SUCCESS);
    EXPECT_EQ(detached, baseline);
    nixlNotifRegistration token;
    ASSERT_EQ(target_->registerNotifCallback(
                  "_NIXLS_", [](std::string_view, std::string_view) { return false; }, token),
              NIXL_SUCCESS);
    token.reset();
    EXPECT_NO_THROW(nixlOperationsAgent{cfg});
}

TEST_F(operationsAgentTest, PlainPreparedTransferHonorsStepMergeOption) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlOperationsAgent operations({.agent = initiator_.get(), .backends = {}});
    ASSERT_NO_FATAL_FAILURE(prepareBuffers());

    const auto src = describe(local_);
    const auto dst = describe(remote_);
    const auto block_bytes = local_.size() / 2;
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({src.addr + offset, block_bytes, src.devId});
        remote.addDesc({dst.addr + offset, block_bytes, dst.devId});
    }
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);

    std::iota(local_.begin(), local_.end(), uint8_t{1});
    constexpr std::array indices{0, 1};
    for (const bool skip_merge : {false, true}) {
        SCOPED_TRACE(skip_merge);
        remote_.fill(0);
        nixl_operations_opt_args_t opts;
        if (skip_merge) {
            opts.ops = {op_xfer_t{.skipDescMerge = true}};
        }
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(operations.makeXferReq(
                      NIXL_WRITE, local_list, indices, remote_list, indices, request, &opts),
                  NIXL_SUCCESS);
        nixl_notifs_t received;
        ASSERT_EQ(await(operations, request, operations.postXferReq(request), received),
                  NIXL_SUCCESS);
        EXPECT_EQ(remote_, local_);
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(operations.getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.descCount, skip_merge ? 2u : 1u);
        EXPECT_EQ(telemetry.totalBytes, local_.size());
        ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
    }
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, ActiveReleasePreservesSinglePostRequest) {
    NiceMock<mocks::GMockBackendEngine> mock;
    nixlBackendMD registration_md(true);
    nixlBackendReqH request_md;
    std::atomic<bool> complete{false};
    ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
    ON_CALL(mock, registerMem(_, _, _)).WillByDefault([&](const auto &, auto, auto *&out) {
        out = &registration_md;
        return NIXL_SUCCESS;
    });
    ON_CALL(mock, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
        out = in;
        return NIXL_SUCCESS;
    });
    ON_CALL(mock, prepXfer(_, _, _, _, _, _))
        .WillByDefault(
            [&](const auto &, const auto &, const auto &, const auto &, auto *&out, auto *opts) {
                EXPECT_EQ(opts->customParam, "local transport parameters");
                out = &request_md;
                return NIXL_SUCCESS;
            });
    EXPECT_CALL(mock, postXfer(_, _, _, _, _, _)).WillOnce(Return(NIXL_IN_PROG));
    EXPECT_CALL(mock, checkXfer(&request_md)).WillRepeatedly([&](auto *) {
        return complete.load() ? NIXL_SUCCESS : NIXL_IN_PROG;
    });
    EXPECT_CALL(mock, releaseReqH(&request_md)).Times(1);

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *backend = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    nixl_b_params_t params;
    mock.SetToParams(params);
    ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
    nixlOperationsAgent operations({.agent = &agent, .useProgThread = true, .backends = {}});
    nixl_opt_args_t mock_only;
    mock_only.backends = {backend};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_), DRAM_SEG, &mock_only));
    nixl_operations_opt_args_t opts;
    opts.customParam = "local transport parameters";
    nixl_xfer_dlist_t descs(DRAM_SEG);
    descs.addDesc(describe(local_));

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(operations.createXferReq(NIXL_READ, descs, descs, initiator_name, request, &opts),
              NIXL_SUCCESS);
    ASSERT_EQ(operations.postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(operations.releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(operations.getXferStatus(request), NIXL_IN_PROG);
    complete.store(true);
    nixl_notifs_t unused;
    ASSERT_EQ(await(operations, request, NIXL_IN_PROG, unused), NIXL_SUCCESS);
    EXPECT_EQ(operations.postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, RollsBackEarlierRegionsOnRegistrationFailure) {
    const gtest::LogIgnoreGuard failed_registration("registration failed for the specified");
    const std::array memory_types{DRAM_SEG, VRAM_SEG, DRAM_SEG};
    const std::array<size_t, 3> region_bytes{256 * 1024 * 1024, 256 * 1024 * 1024, 4 * 1024 * 1024};
    for (size_t failed = 0; failed < memory_types.size(); ++failed) {
        SCOPED_TRACE(failed);
        NiceMock<mocks::GMockBackendEngine> mock;
        ON_CALL(mock, supportsRemote()).WillByDefault(Return(false));
        ON_CALL(mock, supportsLocal()).WillByDefault(Return(false));
        ON_CALL(mock, capabilities()).WillByDefault(Return(nixl_backend_capability_t::NONE));
        ON_CALL(mock, getSupportedMems())
            .WillByDefault(Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG}));

        std::array metadata{nixlBackendMD(true), nixlBackendMD(true), nixlBackendMD(true)};
        {
            const testing::InSequence register_in_order;
            for (size_t i = 0; i <= failed; ++i) {
                EXPECT_CALL(mock, registerMem(_, memory_types[i], _))
                    .WillOnce([&, i](const nixlBlobDesc &desc, auto, auto *&out) {
                        EXPECT_EQ(desc.len, region_bytes[i]);
                        if (i == failed) {
                            return NIXL_ERR_NOT_ALLOWED;
                        }
                        out = &metadata[i];
                        return NIXL_SUCCESS;
                    });
            }
        }
        for (size_t i = 0; i < failed; ++i) {
            EXPECT_CALL(mock, deregisterMem(&metadata[i])).Times(1);
        }
        nixlAgent agent(initiator_name, agentConfig());
        nixlBackendH *backend = nullptr;
        nixl_b_params_t params;
        mock.SetToParams(params);
        ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, backend), NIXL_SUCCESS);
        const nixlOperationsAgentConfig cfg{.agent = &agent, .backends = {}};
        EXPECT_THROW(nixlOperationsAgent{cfg}, std::runtime_error);
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&mock));

        nixlNotifRegistration token;
        EXPECT_EQ(agent.registerNotifCallback(
                      "_NIXLS_", [](std::string_view, std::string_view) { return false; }, token),
                  NIXL_SUCCESS);
    }
}

TEST_F(operationsAgentTest, RequiresBothScalarCodecRequirementsAtAttachment) {
    for (const auto *missing : {"alignment_bytes", "granularity_bytes"}) {
        SCOPED_TRACE(missing);
        mocks::codecControl control;
        nixlAgent agent(initiator_name, agentConfig());
        nixlBackendH *ucx = nullptr, *codec = nullptr;
        ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
        nixl_b_params_t params{{"alignment_bytes", "64"},
                               {"granularity_bytes", "16"},
                               {"alignment_bytes.UCHAR", "8"},
                               {"granularity_bytes.UCHAR", "4"}};
        params.erase(missing);
        ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec, std::move(params)));
        nixl_blob_t before, after;
        ASSERT_EQ(agent.getLocalMD(before), NIXL_SUCCESS);
        EXPECT_THAT(
            [&] {
                nixlOperationsAgent operations(
                    {.agent = &agent, .backends = {{"MOCK_CODEC", codec}}});
            },
            ThrowsMessage<std::runtime_error>(HasSubstr("Invalid operations codec requirements")));
        EXPECT_EQ(control.registrationCalls, 0u);
        ASSERT_EQ(agent.getLocalMD(after), NIXL_SUCCESS);
        EXPECT_EQ(after, before);
        nixlNotifRegistration token;
        EXPECT_EQ(agent.registerNotifCallback(
                      "_NIXLS_", [](std::string_view, std::string_view) { return false; }, token),
                  NIXL_SUCCESS);
    }
}

TEST_F(operationsAgentTest, CodecPoolRejectionRollsBackSuccessfulUcxRegistrations) {
    mocks::codecControl control;
    control.registerVramOnly = true;
    control.rejectRegistration = true;
    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *codec = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    ASSERT_NO_FATAL_FAILURE(createMockCodec(agent, control, codec));
    nixl_blob_t before, after;
    ASSERT_EQ(agent.getLocalMD(before), NIXL_SUCCESS);

    const nixlOperationsAgentConfig cfg{.agent = &agent, .backends = {{"MOCK_CODEC", codec}}};
    const gtest::LogIgnoreGuard no_codec_registration("failed to prepare the descriptors for any");
    EXPECT_THAT([&] { nixlOperationsAgent operations(cfg); },
                ThrowsMessage<std::runtime_error>(
                    HasSubstr("Prepare operations payload pool for codec MOCK_CODEC")));
    EXPECT_EQ(control.registrationCalls, 1u);
    ASSERT_EQ(agent.getLocalMD(after), NIXL_SUCCESS);
    EXPECT_EQ(after, before);

    control.rejectRegistration = false;
    EXPECT_NO_THROW(nixlOperationsAgent{cfg});
    EXPECT_EQ(control.registrationCalls, 2u);
    ASSERT_EQ(agent.getLocalMD(after), NIXL_SUCCESS);
    EXPECT_EQ(after, before);
}

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsAgentTest, DirectAndPreparedLoopbackSkipTransformingCodec) {
    // Exercise contiguous GPU copies on UCX's self route.
    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    constexpr size_t bytes = 1024 * 1024;
    using device_buffer_t = std::unique_ptr<void, decltype(&cudaFree)>;
    device_buffer_t source(nullptr, cudaFree), destination(nullptr, cudaFree);
    void *ptr = nullptr;
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    source.reset(ptr);
    ASSERT_EQ(cudaMalloc(&ptr, bytes), cudaSuccess);
    destination.reset(ptr);
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto dev_id = static_cast<uint64_t>(device);
    const nixlBlobDesc src{reinterpret_cast<uintptr_t>(source.get()), bytes, dev_id};
    const nixlBlobDesc dst{reinterpret_cast<uintptr_t>(destination.get()), bytes, dev_id};

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *nvcomp = nullptr;
    ASSERT_NO_FATAL_FAILURE(createUcx(agent, ucx));
    nixl_mem_list_t mems;
    nixl_b_params_t params;
    ASSERT_EQ(agent.getPluginParams("NVCOMP", mems, params), NIXL_SUCCESS);
    ASSERT_EQ(agent.createBackend("NVCOMP", params, nvcomp), NIXL_SUCCESS);
    ASSERT_EQ(agent.getBackendParams(nvcomp, mems, params), NIXL_SUCCESS);

    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, src, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, dst, VRAM_SEG));
    ASSERT_EQ(cudaMemset(source.get(), 0x31, bytes), cudaSuccess);
    // Prove the ambiguity exists: both descriptors can prepare directly on NVCOMP.
    nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
    local.addDesc(src);
    remote.addDesc(dst);
    nixl_opt_args_t codec_only;
    codec_only.backends = {nvcomp};
    nixlDlistH *native = nullptr;
    ASSERT_EQ(agent.prepXferDlist(local, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);
    ASSERT_EQ(agent.prepXferDlist(initiator_name, remote, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);

    const std::array indices{0};
    for (const bool configure_codec : {false, true}) {
        SCOPED_TRACE(configure_codec);
        nixlOperationsAgentConfig cfg{.agent = &agent, .backends = {}};
        if (configure_codec) {
            cfg.backends.emplace("NVCOMP", nvcomp);
        }
        nixlOperationsAgent operations(cfg);
        for (const bool prepared : {false, true}) {
            SCOPED_TRACE(prepared);
            ASSERT_EQ(cudaMemset(destination.get(), 0x6a, bytes), cudaSuccess);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            nixlOperationsXferReqH *request = nullptr;
            if (prepared) {
                nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
                ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
                ASSERT_EQ(operations.prepXferDlist(initiator_name, remote, remote_list),
                          NIXL_SUCCESS);
                ASSERT_EQ(operations.makeXferReq(
                              NIXL_WRITE, local_list, indices, remote_list, indices, request),
                          NIXL_SUCCESS);
                ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
                ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
            } else {
                ASSERT_EQ(
                    operations.createXferReq(NIXL_WRITE, local, remote, initiator_name, request),
                    NIXL_SUCCESS);
            }
            nixl_notifs_t unused;
            ASSERT_EQ(await(operations, request, operations.postXferReq(request), unused),
                      NIXL_SUCCESS);
            ASSERT_EQ(operations.releaseXferReq(request), NIXL_SUCCESS);
            std::vector<uint8_t> received(bytes);
            ASSERT_EQ(cudaMemcpy(received.data(), destination.get(), bytes, cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_TRUE(std::ranges::all_of(received, [](uint8_t byte) { return byte == 0x31; }));
        }
    }

    // Leave this destination registered only on the codec. Neither entry point can copy it.
    nixl_reg_dlist_t registration(VRAM_SEG);
    registration.addDesc(dst);
    nixl_opt_args_t ucx_only;
    ucx_only.backends = {ucx};
    ASSERT_EQ(agent.deregisterMem(registration, &ucx_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.prepXferDlist(initiator_name, remote, native, &codec_only), NIXL_SUCCESS);
    ASSERT_EQ(agent.releasedDlistH(native), NIXL_SUCCESS);

    nixlOperationsAgent operations({.agent = &agent, .backends = {{"NVCOMP", nvcomp}}});
    const gtest::LogIgnoreGuard no_coverage("no specified or potential backend had the required");
    const gtest::LogIgnoreGuard no_transport("could not find a common backend");
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(operations.createXferReq(NIXL_WRITE, local, remote, initiator_name, request),
              NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(request, nullptr);
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(operations.prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.prepXferDlist(initiator_name, remote, remote_list), NIXL_SUCCESS);
    EXPECT_EQ(
        operations.makeXferReq(NIXL_WRITE, local_list, indices, remote_list, indices, request),
        NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(request, nullptr);
    ASSERT_EQ(operations.releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(operations.releasedDlistH(remote_list), NIXL_SUCCESS);
}

TEST_F(operationsAgentTest, TransportPoolRejectionIsReportedByTransferPreparation) {
    // Restrict this UCX context to host memory using its per-engine configuration.
    env_.unsetVar("UCX_TLS");
    const gtest::LogIgnoreGuard no_cuda_support(
        "NVIDIA GPU\\(s\\) were detected, but UCX CUDA support was not found");
    const gtest::LogIgnoreGuard failed_mem_map(
        "VRAM memory is detected as host by UCX|failed to ucp_mem_map");
    const gtest::LogIgnoreGuard failed_registration("registration failed for the specified");
    const gtest::LogIgnoreGuard missing_coverage(
        "no potential backend found to be able to do the transfer");

    NiceMock<mocks::GMockBackendEngine> observer;
    ON_CALL(observer, supportsRemote()).WillByDefault(Return(false));
    ON_CALL(observer, supportsLocal()).WillByDefault(Return(false));
    ON_CALL(observer, capabilities()).WillByDefault(Return(nixl_backend_capability_t::NONE));
    ON_CALL(observer, getSupportedMems()).WillByDefault(Return(nixl_mem_list_t{VRAM_SEG}));
    std::optional<nixlBlobDesc> pool_desc;
    EXPECT_CALL(observer, registerMem(_, VRAM_SEG, _))
        .WillOnce([&](const nixlBlobDesc &desc, auto, auto *&) {
            pool_desc = desc;
            return NIXL_ERR_NOT_ALLOWED;
        });

    nixlAgent agent(initiator_name, agentConfig());
    nixlBackendH *ucx = nullptr, *nvcomp = nullptr, *observer_handle = nullptr;
    ASSERT_EQ(agent.createBackend(
                  "UCX", {{"engine_config", "TLS=tcp"}, {"ucx_vram_memtype_hint", "none"}}, ucx),
              NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(agent, describe(local_)));
    nixl_blob_t baseline, after_failed_attach;
    ASSERT_EQ(agent.getLocalMD(baseline), NIXL_SUCCESS);
    const nixlOperationsAgentConfig without_codec{.agent = &agent, .backends = {}};
    EXPECT_THROW(nixlOperationsAgent{without_codec}, std::runtime_error);
    ASSERT_EQ(agent.getLocalMD(after_failed_attach), NIXL_SUCCESS);
    EXPECT_EQ(after_failed_attach, baseline);
    EXPECT_GT(failed_mem_map.getIgnoredCount(), 0u);

    ASSERT_EQ(agent.createBackend("NVCOMP", {}, nvcomp), NIXL_SUCCESS);
    nixl_b_params_t params;
    observer.SetToParams(params);
    ASSERT_EQ(agent.createBackend(gtest::GetMockBackendName(), params, observer_handle),
              NIXL_SUCCESS);
    nixlOperationsAgent operations({.agent = &agent, .backends = {{"NVCOMP", nvcomp}}});
    ASSERT_TRUE(pool_desc);

    nixl_xfer_dlist_t pool(VRAM_SEG), destination(DRAM_SEG);
    pool.addDesc({pool_desc->addr, local_.size(), pool_desc->devId});
    destination.addDesc(describe(local_));
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(operations.createXferReq(NIXL_WRITE, pool, destination, initiator_name, request),
              NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(request, nullptr);
}
#endif

} // namespace
