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
#include "codec_options.h"
#include "common.h"
#include "mocks/gmock_engine.h"
#include "mocks/mock_codec.h"
#include "nixl_operations_agent.h"
#include "storage_header.h"
#include "symmetric_wire.h"

#include <cuda_runtime_api.h>
#include <endian.h>
#include <unistd.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <memory>
#include <thread>

namespace {

using namespace std::chrono_literals;
using namespace nixlOperations;

constexpr size_t block_bytes = 64;
constexpr char sender_name[] = "write-sender";
constexpr char target_name[] = "write-target";

struct recordedStorageTransfer {
    nixl_xfer_op_t op;
    uintptr_t localAddress;
    uintptr_t remoteAddress;
    size_t bytes;
    std::optional<nixl_blob_t> notif;
    bool released = false;
};

struct mockStorageRequest : nixlBackendReqH {
    std::optional<size_t> transfer;
};

struct mockStorageTransport {
    mockStorageTransport() {
        using testing::_;
        ON_CALL(engine, getSupportedMems())
            .WillByDefault(testing::Return(nixl_mem_list_t{DRAM_SEG, VRAM_SEG}));
        ON_CALL(engine, registerMem(_, _, _)).WillByDefault([this](const auto &, auto, auto *&out) {
            out = &registration;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, getPublicData(_, _)).WillByDefault([](const auto *, auto &description) {
            description = "mock storage";
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadLocalMD(_, _)).WillByDefault([](auto *in, auto *&out) {
            out = in;
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, loadRemoteMD(_, _, _, _))
            .WillByDefault([this](const auto &, auto, const auto &, auto *&out) {
                out = &registration;
                return NIXL_SUCCESS;
            });
        ON_CALL(engine, prepXfer(_, _, _, _, _, _))
            .WillByDefault([](auto, const auto &, const auto &, const auto &, auto *&handle, auto) {
                handle = new mockStorageRequest;
                return NIXL_SUCCESS;
            });
        ON_CALL(engine, postXfer(_, _, _, _, _, _))
            .WillByDefault([this](auto op,
                                  const auto &local,
                                  const auto &remote,
                                  const auto &,
                                  auto *&handle,
                                  const auto *opts) {
                if (local.descCount() != 1 || remote.descCount() != 1 ||
                    local[0].len != remote[0].len) {
                    return NIXL_ERR_MISMATCH;
                }
                auto &request = *static_cast<mockStorageRequest *>(handle);
                request.transfer = transfers.size();
                const std::optional<nixl_blob_t> notif =
                    opts && opts->hasNotif ? std::optional{opts->notifMsg} : std::nullopt;
                transfers.push_back({op, local[0].addr, remote[0].addr, remote[0].len, notif});
                return complete(transfers.back());
            });
        ON_CALL(engine, checkXfer(_)).WillByDefault([this](auto *handle) {
            const auto &request = *static_cast<mockStorageRequest *>(handle);
            return complete(transfers[*request.transfer]);
        });
        ON_CALL(engine, releaseReqH(_)).WillByDefault([this](auto *handle) {
            const std::unique_ptr<mockStorageRequest> request(
                static_cast<mockStorageRequest *>(handle));
            if (request->transfer) {
                transfers[*request->transfer].released = true;
            }
            return NIXL_SUCCESS;
        });
        ON_CALL(engine, genNotif(_, _)).WillByDefault([this](const auto &, const auto &message) {
            notifications.push_back(message);
            return NIXL_SUCCESS;
        });
    }

    nixl_status_t
    complete(const recordedStorageTransfer &transfer) {
        const auto status = blocked.find(transfer.remoteAddress);
        if (status != blocked.end() && status->second != NIXL_SUCCESS) {
            return status->second;
        }
        const bool write = transfer.op == NIXL_WRITE;
        const auto from = write ? transfer.localAddress : transfer.remoteAddress;
        const auto to = write ? transfer.remoteAddress : transfer.localAddress;
        std::memcpy(
            reinterpret_cast<void *>(to), reinterpret_cast<const void *>(from), transfer.bytes);
        if (transfer.notif) {
            notifications.push_back(*transfer.notif);
        }
        return NIXL_SUCCESS;
    }

    testing::NiceMock<mocks::GMockBackendEngine> engine;
    nixlBackendMD registration{true};
    std::vector<recordedStorageTransfer> transfers;
    std::map<uintptr_t, nixl_status_t> blocked;
    std::vector<nixl_blob_t> notifications;
};

struct writePeer {
    std::unique_ptr<testing::NiceMock<mocks::GMockBackendEngine>> transportObserver;
    mocks::codecControl control;
    std::unique_ptr<mockStorageTransport> storageTransport;
    std::unique_ptr<nixlAgent> agent;
    std::unique_ptr<nixlOperationsAgent> operations;
    nixlBackendH *ucx = nullptr;
    nixlBackendH *codec = nullptr;
    nixlBackendH *alternate = nullptr;
    bool useUcx = true;
    bool capture = true;
    bool transportProgress = true;
    bool operationsProgress = false;
    std::string supportedOps = "compress_lossless,decompress_lossless";
};

class operationsWriteTest : public testing::Test {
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
    }

    void
    createPeer(writePeer &peer,
               const std::string &name,
               bool real_codec = false,
               bool attach = true,
               size_t granularity = 16) {
        nixlAgentConfig core;
        core.syncMode = nixl_thread_sync_t::NIXL_THREAD_SYNC_RW;
        core.useProgThread = peer.transportProgress;
        core.captureTelemetry = peer.capture;
        peer.agent = std::make_unique<nixlAgent>(name, core);
        if (peer.useUcx) {
            ASSERT_EQ(peer.agent->createBackend("UCX", {}, peer.ucx), NIXL_SUCCESS);
        }
        if (real_codec) {
            ASSERT_EQ(peer.agent->createBackend("NVCOMP", {}, peer.codec), NIXL_SUCCESS);
        } else {
            ASSERT_EQ(peer.agent->createBackend(
                          "MOCK_CODEC",
                          {{"control", std::to_string(reinterpret_cast<uintptr_t>(&peer.control))},
                           {"alignment_bytes", "64"},
                           {"granularity_bytes", std::to_string(granularity)},
                           {"alignment_bytes.UCHAR", "8"},
                           {"granularity_bytes.UCHAR", "4"},
                           {"supported_ops", peer.supportedOps},
                           {"telemetry_capture_enabled", peer.capture ? "false" : "true"}},
                          peer.codec),
                      NIXL_SUCCESS);
        }
        if (attach) {
            attachPeer(peer, real_codec);
        }
    }

    static void
    attachPeer(writePeer &peer, bool real_codec = false) {
        peer.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
            .agent = peer.agent.get(),
            .useProgThread = peer.operationsProgress,
            .backends = {{real_codec ? "NVCOMP" : "MOCK_CODEC", peer.codec}}});
    }

    static void
    createTransportObserver(writePeer &peer, nixlBackendH *&handle) {
        peer.transportObserver = std::make_unique<testing::NiceMock<mocks::GMockBackendEngine>>();
        nixl_b_params_t params;
        peer.transportObserver->SetToParams(params);
        ASSERT_EQ(peer.agent->createBackend(gtest::GetMockBackendName(), params, handle),
                  NIXL_SUCCESS);
    }

    void
    createPeers(bool attach_sender = true, bool real_codec = false) {
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec, attach_sender));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, real_codec));
    }

    static void
    registerBuffer(writePeer &peer,
                   const nixlBasicDesc &desc,
                   nixl_mem_t type,
                   const nixl_opt_args_t *args = nullptr) {
        nixl_reg_dlist_t regs(type);
        regs.addDesc(nixlBlobDesc(desc, {}));
        ASSERT_EQ(peer.agent->registerMem(regs, args), NIXL_SUCCESS);
    }

    static void
    loadPeer(writePeer &local, writePeer &remote, const std::string &name) {
        nixl_blob_t metadata;
        ASSERT_EQ(remote.agent->getLocalMD(metadata), NIXL_SUCCESS);
        std::string loaded;
        ASSERT_EQ(local.agent->loadRemoteMD(metadata, loaded), NIXL_SUCCESS);
        ASSERT_EQ(loaded, name);
    }

    void
    exchange() {
        ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));
        ASSERT_NO_FATAL_FAILURE(loadPeer(target_, sender_, sender_name));
    }

    nixl_operations_opt_args_t
    options(bool override_dtype = false) const {
        nixl_operations_opt_args_t args;
        backendSpecificCfg codec{sender_.codec, {}};
        if (override_dtype) {
            codec.params = {{"data_type", "UCHAR"}, {"compression_algorithm", "ANS"}};
        }
        args.ops = {opElement(compression::op_compress_lossless_t{}, codec),
                    op_xfer_t{},
                    opElement(compression::op_decompress_lossless_t{}, codec)};
        return args;
    }

    template<typename Condition>
    bool
    progressUntil(Condition condition) {
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        do {
            if (sender_.operations) {
                nixl_notifs_t incoming;
                EXPECT_EQ(sender_.operations->getNotifs(incoming), NIXL_SUCCESS);
            }
            EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
            if (condition()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    nixl_status_t
    await(nixlOperationsXferReqH *request) {
        nixl_status_t status = NIXL_IN_PROG;
        EXPECT_TRUE(progressUntil([&] {
            status = sender_.operations->getXferStatus(request);
            return status != NIXL_IN_PROG;
        }));
        return status;
    }

    void
    makeWrite(size_t first,
              size_t count,
              nixlOperationsXferReqH *&request,
              const nixl_operations_opt_args_t &args) {
        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        for (size_t i = first; i < first + count; ++i) {
            local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
            remote.addDesc({address(destination_) + i * block_bytes, block_bytes, 0});
        }
        ASSERT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, local, remote, target_name, request, &args),
                  NIXL_SUCCESS);
    }

    void
    makeRead(size_t first,
             size_t count,
             nixlOperationsXferReqH *&request,
             const nixl_operations_opt_args_t &args) {
        nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
        for (size_t i = first; i < first + count; ++i) {
            local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
            remote.addDesc({address(destination_) + i * block_bytes, block_bytes, 0});
        }
        ASSERT_EQ(sender_.operations->createXferReq(
                      NIXL_READ, local, remote, target_name, request, &args),
                  NIXL_SUCCESS);
    }

    template<size_t N>
    static uintptr_t
    address(const std::array<uint8_t, N> &buffer) {
        return reinterpret_cast<uintptr_t>(buffer.data());
    }

    void
    registerHostBuffers(const nixl_opt_args_t *sender_hints = nullptr) {
        ASSERT_NO_FATAL_FAILURE(
            registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG, sender_hints));
        ASSERT_NO_FATAL_FAILURE(
            registerBuffer(target_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
        ASSERT_NO_FATAL_FAILURE(exchange());
    }

    gtest::ScopedEnv env_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    alignas(64) std::array<uint8_t, block_bytes * 4> source_{};
    alignas(64) std::array<uint8_t, block_bytes * 4> destination_{};
    // Keep registered device allocations alive until both agents are destroyed.
    using device_buffer_t = std::unique_ptr<void, decltype(&cudaFree)>;
    device_buffer_t gpuSource_{nullptr, cudaFree};
    device_buffer_t gpuDestination_{nullptr, cudaFree};
    writePeer sender_, target_;
    nixl_notifs_t received_;
};

TEST_F(operationsWriteTest, WaitsForDecodeAndRetriesDecodeAfterMixedChunks) {
    sender_.control.failEncodePrepare = 1;
    sender_.control.failEncodePoll = 1;
    target_.control.holdDecode = true;
    target_.control.decodeLimit = 1;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    for (size_t i = 0; i < 4; ++i) {
        std::fill_n(source_.begin() + i * block_bytes, block_bytes, i == 2 ? 0x31 : 0x21 + i);
    }
    destination_.fill(0xa5);
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard decode_retry(
        "MOCK_CODEC.*failed to post the transfer request with status NIXL_ERR_NOT_ALLOWED");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    auto args = options(true);
    args.notif = "at creation";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeWrite(0, 4, request, args));
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"decoded"}), NIXL_IN_PROG);
    const bool held = progressUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        return target_.control.decodeRefusals > 0;
    });
    EXPECT_TRUE(held);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    EXPECT_TRUE(received_.empty());
    target_.control.holdDecode = false;

    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePrepares, 4u);
    EXPECT_EQ(sender_.control.encodePosts, 3u);
    EXPECT_EQ(target_.control.decodePrepares, 2u);
    EXPECT_EQ(target_.control.decodePosts, 2u);
    EXPECT_EQ(destination_, source_);
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 3 * block_bytes + 2);
    EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));

    // The poll failure left partial output in its slot. Reuse the slot pairs and
    // check that the second request writes only its own destination range.
    destination_.fill(0x6a);
    args.notif.reset();
    ASSERT_NO_FATAL_FAILURE(makeWrite(3, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + 3 * block_bytes,
                            [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));
}

TEST_F(operationsWriteTest, DecodeFailureWaitsForAdmittedWorkAndIsolatesConcurrentWrite) {
    target_.control.failDecode = 1;
    target_.control.holdDecode = true;
    target_.control.holdDecodeAttempt = 2;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    destination_.fill(0x6a);
    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");

    const auto args = options();
    nixlOperationsXferReqH *bad = nullptr, *good = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeWrite(0, 2, bad, args));
    ASSERT_EQ(sender_.operations->postXferReq(bad), NIXL_IN_PROG);
    const bool admitted = progressUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return target_.control.decodePosts == 2;
    });
    if (!admitted) {
        target_.control.holdDecode = false;
        target_.control.holdDecodeAttempt = 0;
    }
    ASSERT_TRUE(admitted);
    ASSERT_NO_FATAL_FAILURE(makeWrite(2, 1, good, args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    target_.control.holdDecode = false;
    const bool saw_failure = progressUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return target_.control.decodeFailures == 1;
    });
    EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
    target_.control.holdDecodeAttempt = 0;
    ASSERT_TRUE(saw_failure);
    ASSERT_EQ(await(bad), NIXL_ERR_BACKEND);
    ASSERT_EQ(sender_.operations->releaseXferReq(bad), NIXL_SUCCESS);
    std::fill_n(destination_.begin(), block_bytes * 2, 0x6a);
    ASSERT_EQ(await(good), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + 2 * block_bytes,
                            [](uint8_t value) { return value == 0x6a; }));
    EXPECT_TRUE(std::equal(source_.begin() + 2 * block_bytes,
                           source_.begin() + 3 * block_bytes,
                           destination_.begin() + 2 * block_bytes));
}

TEST_F(operationsWriteTest, RawSendFailureReturnsTransportErrorWithoutTargetProgress) {
    sender_.control.failEncodePost = 1;
    sender_.control.holdEncode = 2;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixl_opt_args_t codec_only;
    codec_only.backends = {sender_.codec};
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers(&codec_only));
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    const gtest::LogIgnoreGuard transport_submit(
        "no specified or potential backend had the required");
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeWrite(0, 3, request, options()));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    sender_.control.holdEncode = 0;
    auto status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline) {
        status = sender_.operations->getXferStatus(request);
    }
    ASSERT_EQ(status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, 0u);
}

TEST_F(operationsWriteTest, DiscardsPreparedFinalPayloadWhenPriorPutFails) {
    using testing::_;

    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *backend = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, backend));
    attachPeer(sender_);
    auto &transport = *sender_.transportObserver;

    // Only the mock transport can reach the destination. The codecs still run normally.
    nixl_opt_args_t mock_only;
    mock_only.backends = {backend};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        sender_, {address(destination_), destination_.size(), 0}, DRAM_SEG, &mock_only));

    size_t prepared = 0;
    size_t posted = 0;
    size_t released = 0;
    nixlBackendReqH *pending = nullptr;
    auto pending_status = NIXL_IN_PROG;
    ON_CALL(transport, prepXfer(_, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&child, auto *) {
            ++prepared;
            child = new nixlBackendReqH();
            return NIXL_SUCCESS;
        });
    ON_CALL(transport, postXfer(_, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&child, auto *) {
            if (++posted == 2) {
                pending = child;
            }
            return NIXL_IN_PROG;
        });
    ON_CALL(transport, checkXfer(_)).WillByDefault([&](nixlBackendReqH *child) {
        return child == pending ? pending_status : NIXL_SUCCESS;
    });
    ON_CALL(transport, releaseReqH(_)).WillByDefault([&](nixlBackendReqH *child) {
        ++released;
        delete child;
        return NIXL_SUCCESS;
    });

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (size_t i = 0; i < 3; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        remote.addDesc({address(destination_) + i * block_bytes, block_bytes, 0});
    }
    auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(prepared, 3u);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(released, 1u);

    const gtest::LogIgnoreGuard transport_poll("MOCK_BACKEND.*returned error status");
    pending_status = NIXL_ERR_BACKEND;
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(posted, 2u);
    EXPECT_EQ(released, 3u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, ValidatesSelectedGeometryAndUsesDtypeOverrides) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    const auto args = options(true);
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_) + 8, 12, 0});
    remote.addDesc({address(destination_) + 8, 12, 0});
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    local[0].addr += 1;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_ERR_INVALID_PARAM);
    local[0].addr -= 1;
    local[0].len = remote[0].len = 10;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_ERR_INVALID_PARAM);

    nixl_stride_dlist_t strided(DRAM_SEG);
    strided.addDesc({address(source_) + 8, 12, 0, 20, 2});
    remote[0].len = 12;
    nixlOperationsDlistH *source_list = nullptr, *target_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(strided, source_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, target_list), NIXL_SUCCESS);
    const std::array valid{0}, invalid{1};
    EXPECT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, source_list, invalid, target_list, valid, request, &args),
              NIXL_ERR_INVALID_PARAM);
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, source_list, valid, target_list, valid, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(source_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(target_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(destination_[8], 0x31);
    EXPECT_EQ(destination_[7], 0);
}

TEST_F(operationsWriteTest, KeepsSuccessiveChunkStartsAlignedWithShortTail) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, true, 12));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, true, 12));

    constexpr size_t slot = 32 * 1024 * 1024;
    constexpr size_t bytes = (slot / 12 + 1) * 12;
    constexpr size_t allocation_bytes = (bytes + 63) / 64 * 64;
    const std::unique_ptr<void, decltype(&std::free)> source(
        std::aligned_alloc(64, allocation_bytes), std::free);
    const std::unique_ptr<void, decltype(&std::free)> destination(
        std::aligned_alloc(64, allocation_bytes), std::free);
    ASSERT_NE(source, nullptr);
    ASSERT_NE(destination, nullptr);
    std::fill_n(static_cast<uint8_t *>(source.get()), bytes, 0x31);
    std::fill_n(static_cast<uint8_t *>(destination.get()), bytes, 0xa5);
    const nixlBasicDesc src_desc(reinterpret_cast<uintptr_t>(source.get()), bytes, 0);
    const nixlBasicDesc dst_desc(reinterpret_cast<uintptr_t>(destination.get()), bytes, 0);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, src_desc, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, dst_desc, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc(src_desc);
    remote.addDesc(dst_desc);
    const auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_EQ(target_.control.decodePosts, 2u);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    const auto *output = static_cast<const uint8_t *>(destination.get());
    EXPECT_TRUE(std::all_of(output, output + bytes, [](uint8_t value) { return value == 0x31; }));
    target_.operations.reset();
    sender_.operations.reset();
    target_.agent.reset();
    sender_.agent.reset();
}

TEST_F(operationsWriteTest, RejectsOversizedGranularityAndAcceptsSlotSizedGranularity) {
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false, 32 * 1024 * 1024 + 1));
    const nixlOperationsAgentConfig invalid{.agent = sender_.agent.get(),
                                            .backends = {{"MOCK_CODEC", sender_.codec}}};
    EXPECT_THROW(nixlOperationsAgent{invalid}, std::runtime_error);
    EXPECT_EQ(sender_.control.payload, 0u);
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, true, 32 * 1024 * 1024));
    EXPECT_NE(target_.control.payload, 0u);
}

TEST_F(operationsWriteTest, ReplaysEarlyPostedAfterStart) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x6a);
    source_[0] = 0xff;
    source_[1] = 0x31;
    constexpr uint64_t id = 1;
    const nixlBasicDesc decoded{address(destination_), block_bytes, 0};
    const postedChunk posted{id, 0, decoded, 2, false};
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_), 2, 0});
    remote.addDesc({decoded.addr, 2, 0});
    nixl_opt_args_t ucx, payload;
    ucx.backends = {sender_.ucx};
    payload = ucx;
    payload.notif = serialize(posted);
    nixlXferReqH *raw = nullptr;
    ASSERT_EQ(sender_.agent->createXferReq(NIXL_WRITE, local, remote, target_name, raw, &payload),
              NIXL_SUCCESS);
    auto status = sender_.agent->postXferReq(raw);
    ASSERT_TRUE(progressUntil([&] {
        if (status == NIXL_IN_PROG) {
            status = sender_.agent->getXferStatus(raw);
        }
        return status != NIXL_IN_PROG;
    }));
    ASSERT_EQ(status, NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->releaseXferReq(raw), NIXL_SUCCESS);

    // The small messages use the same UCX TCP endpoint. Wait for the marker
    // with a wrapper progress pass before the sender issues the RTS.
    ASSERT_EQ(sender_.agent->genNotif(target_name, "payload barrier", &ucx), NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"payload barrier"}));
    received_.clear();
    EXPECT_EQ(target_.control.decodePrepares, 0u);
    EXPECT_EQ(destination_[0], 0xff);
    EXPECT_EQ(destination_[1], 0x31);

    nixl_notifs_t replies;
    ASSERT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
    EXPECT_TRUE(replies.empty());
    ASSERT_EQ(sender_.agent->genNotif(
                  target_name,
                  serialize(writeStart{id, 1, payload_slot_bytes, DRAM_SEG, "MOCK_CODEC", {}}),
                  &ucx),
              NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] {
        EXPECT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
        return !replies.empty();
    }));
    ASSERT_EQ(replies[target_name].size(), 1u);
    const auto reply = parseSymmetricMessage(replies[target_name].front());
    ASSERT_TRUE(reply);
    const auto *done = std::get_if<writeDone>(&*reply);
    ASSERT_NE(done, nullptr);
    EXPECT_EQ(done->id, id);
    EXPECT_EQ(done->status, NIXL_SUCCESS);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(destination_.begin(),
                            destination_.begin() + block_bytes,
                            [](uint8_t byte) { return byte == 0x31; }));

    // A duplicate POSTED cannot produce a second decode or WDONE. Complete
    // the simulated sender lifecycle with the ordinary application message.
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(posted), &ucx), NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(writeDelete{id}), &ucx), NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, "decoded", &ucx), NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"decoded"}));
    ASSERT_EQ(sender_.agent->getNotifs(replies), NIXL_SUCCESS);
    EXPECT_EQ(replies[target_name].size(), 1u);
    EXPECT_EQ(target_.control.decodePosts, 1u);
}

TEST_F(operationsWriteTest, PreparedSelfWritePreservesAdjacentPairs) {
    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(destination_), destination_.size(), 0}, DRAM_SEG));
    std::fill_n(source_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x42);

    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    for (const size_t offset : {size_t{0}, block_bytes}) {
        local.addDesc({address(source_) + offset, block_bytes, 0});
        remote.addDesc({address(destination_) + offset, block_bytes, 0});
    }
    nixlOperationsDlistH *source = nullptr, *destination = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(sender_name, remote, destination), NIXL_SUCCESS);
    const std::array indices{0, 1};

    size_t expected_chunks = 0;
    for (const bool preserve : {false, true}) {
        SCOPED_TRACE(preserve);
        auto args = options();
        args.notif = "self decoded";
        if (preserve) {
            args.ops[1] = op_xfer_t{.skipDescMerge = true};
        }
        destination_.fill(0x6a);
        received_.clear();
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_EQ(sender_.operations->makeXferReq(
                      NIXL_WRITE, source, indices, destination, indices, request, &args),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);

        auto status = NIXL_IN_PROG;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        do {
            ASSERT_EQ(sender_.operations->getNotifs(received_), NIXL_SUCCESS);
            status = sender_.operations->getXferStatus(request);
            if (status == NIXL_SUCCESS && !received_.empty()) {
                break;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        ASSERT_EQ(status, NIXL_SUCCESS);
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.descCount, indices.size());
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

        expected_chunks += indices.size();
        EXPECT_EQ(sender_.control.encodePrepares, expected_chunks);
        EXPECT_EQ(sender_.control.decodePosts, expected_chunks);
        EXPECT_TRUE(
            std::equal(source_.begin(), source_.begin() + 2 * block_bytes, destination_.begin()));
        EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"self decoded"}));
    }
    ASSERT_EQ(sender_.operations->releasedDlistH(source), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(destination), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, PassesAlternativeCodecParametersToBothPeers) {
    sender_.control.expectedCustomParam = "mock_dictionary=encoder=v2\n";
    target_.control.expectedCustomParam = "mock_dictionary=decoder=v3\n";
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    std::fill_n(source_.begin(), block_bytes, 0x31);

    auto args = options();
    args.ops.front().backendCfg->params = {{"mock_dictionary", "encoder=v2"}};
    args.ops.back().backendCfg->params = {{"mock_dictionary", "decoder=v3"}};
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeWrite(0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    EXPECT_EQ(sender_.control.encodePosts, 1u);
    EXPECT_EQ(target_.control.decodePosts, 1u);
    EXPECT_EQ(destination_, source_);
}

TEST_F(operationsWriteTest, RejectsUnsupportedCodecStepAtCreation) {
    sender_.supportedOps = "compress_lossless,decompress_lossy,decompress_lossless_extra";
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    remote.addDesc({address(destination_), block_bytes, 0});

    const auto args = options();
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.encodePrepares, 0u);
    EXPECT_EQ(target_.control.decodePrepares, 0u);
}

TEST_F(operationsWriteTest, CodecTelemetryParameterDescribesEffectiveCapture) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    sender_.capture = false;
    sender_.control.failEncodePost = 1;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    const auto *key = "telemetry_capture_enabled";
    nixl_b_params_t params;
    nixl_mem_list_t mems;
    ASSERT_EQ(sender_.agent->getPluginParams("MOCK_CODEC", mems, params), NIXL_SUCCESS);
    EXPECT_FALSE(params.contains(key));
    ASSERT_EQ(sender_.agent->getBackendParams(sender_.codec, mems, params), NIXL_SUCCESS);
    EXPECT_EQ(params.at(key), "false");
    ASSERT_EQ(target_.agent->getBackendParams(target_.codec, mems, params), NIXL_SUCCESS);
    EXPECT_EQ(params.at(key), "true");

    // Keep the transfer all raw so this case needs no encoded-size measurement.
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    source_.fill(0x31);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeWrite(0, 1, request, options()));
    nixl_xfer_telem_t telemetry{};
    telemetry.totalBytes = 17;
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
    EXPECT_EQ(telemetry.totalBytes, 17u);
    EXPECT_EQ(target_.control.decodePosts, 0u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsWriteTest, ChecksEncodedDestinationBeforeCopyInAndRejectsSlotMismatch) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    // The sender has no operations wrapper so this test can inject one protocol message
    // at a time and observe WDONE using ordinary core notification delivery.
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {address(destination_), block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(
        target_, {address(destination_) + 2 * block_bytes, block_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    const gtest::LogIgnoreGuard absent_registration(
        "no specified or potential backend had the required");
    const auto send_case = [&](uint64_t id,
                               size_t slot_size,
                               uintptr_t destination,
                               nixl_status_t expected,
                               size_t plain_bytes = block_bytes,
                               bool raw = false) {
        ASSERT_EQ(
            sender_.agent->genNotif(
                target_name, serialize(writeStart{id, 1, slot_size, DRAM_SEG, "MOCK_CODEC", {}})),
            NIXL_SUCCESS);
        if (slot_size == 32 * 1024 * 1024) {
            ASSERT_EQ(sender_.agent->genNotif(
                          target_name,
                          serialize(postedChunk{
                              id, 0, {destination, plain_bytes, 0}, raw ? plain_bytes : 2, raw})),
                      NIXL_SUCCESS);
        }
        nixl_notifs_t message;
        ASSERT_TRUE(progressUntil([&] {
            EXPECT_EQ(sender_.agent->getNotifs(message), NIXL_SUCCESS);
            return !message.empty();
        }));
        ASSERT_EQ(message[target_name].size(), 1u);
        const auto reply = parseSymmetricMessage(message[target_name][0]);
        ASSERT_TRUE(reply);
        const auto *done = std::get_if<writeDone>(&*reply);
        ASSERT_NE(done, nullptr);
        EXPECT_EQ(done->id, id);
        EXPECT_EQ(done->status, expected);
        ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(writeDelete{id})), NIXL_SUCCESS);
    };

    const auto alternate = address(destination_) + 2 * block_bytes;
    destination_[2 * block_bytes] = 0xff;
    destination_[2 * block_bytes + 1] = 0x31;
    constexpr size_t slot = 32 * 1024 * 1024;
    ASSERT_NO_FATAL_FAILURE(send_case(1, slot, alternate, NIXL_SUCCESS));
    EXPECT_EQ(destination_[2 * block_bytes + block_bytes - 1], 0x31);
    EXPECT_EQ(destination_.front(), 0);
    ASSERT_NO_FATAL_FAILURE(send_case(2, slot / 2, alternate, NIXL_ERR_INVALID_PARAM));
    ASSERT_NO_FATAL_FAILURE(send_case(
        3, slot, std::numeric_limits<uintptr_t>::max() - block_bytes + 1, NIXL_ERR_INVALID_PARAM));
    ASSERT_NE(target_.control.payload, 0u);
    ASSERT_NE(target_.control.headers, 0u);
    ASSERT_NO_FATAL_FAILURE(send_case(
        4, slot, target_.control.payload - block_bytes, NIXL_ERR_INVALID_PARAM, 2 * block_bytes));
    ASSERT_NO_FATAL_FAILURE(send_case(5, slot, target_.control.headers, NIXL_ERR_INVALID_PARAM));
    // Only the first half of this range has codec registration.
    ASSERT_NO_FATAL_FAILURE(
        send_case(6, slot, address(destination_), NIXL_ERR_NOT_FOUND, 2 * block_bytes));
    ASSERT_NO_FATAL_FAILURE(send_case(7,
                                      slot,
                                      std::numeric_limits<uintptr_t>::max() - block_bytes + 1,
                                      NIXL_SUCCESS,
                                      block_bytes,
                                      true));
    EXPECT_EQ(target_.control.decodePosts, 1u);
}

class operationsReadTest : public operationsWriteTest {
protected:
    void
    checkFirstRawRead(bool capture) {
        env_.unsetVar("NIXL_TELEMETRY_ENABLE");
        sender_.capture = capture;
        target_.capture = capture;
        target_.control.failEncodePost = 1;
        const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
        ASSERT_NO_FATAL_FAILURE(createPeers());
        ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
        source_.fill(0xa5);
        destination_.fill(0x31);

        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeRead(0, 1, request, options()));
        nixl_xfer_telem_t telemetry{};
        telemetry.totalBytes = 17;
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_ERR_NOT_POSTED : NIXL_ERR_NO_TELEMETRY);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_IN_PROG : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        ASSERT_EQ(await(request), NIXL_SUCCESS);
        EXPECT_EQ(target_.control.encodePosts, 1u);
        EXPECT_EQ(sender_.control.decodePrepares, 0u);
        EXPECT_TRUE(
            std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry),
                  capture ? NIXL_SUCCESS : NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, capture ? block_bytes : size_t{17});
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
};

TEST_F(operationsReadTest, ReportsWireBytesOnFirstAllRawRead) {
    ASSERT_NO_FATAL_FAILURE(checkFirstRawRead(true));
}

TEST_F(operationsReadTest, FirstAllRawReadCompletesWithCaptureDisabled) {
    ASSERT_NO_FATAL_FAILURE(checkFirstRawRead(false));
}

TEST_F(operationsReadTest, PreparedReadUsesResponderTransportWithManualProgress) {
    sender_.transportProgress = false;
    target_.transportProgress = false;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    const gtest::LogIgnoreGuard observer_warning("does not support notification callbacks");
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    using testing::_;
    EXPECT_CALL(*sender_.transportObserver, prepXfer(NIXL_READ, _, _, _, _, _)).Times(0);

    const nixlBasicDesc source_desc(address(source_), source_.size(), 0);
    const nixlBasicDesc target_desc(address(destination_), destination_.size(), 0);
    nixl_opt_args_t local_registration;
    local_registration.backends = {sender_observer, sender_.codec};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, source_desc, DRAM_SEG, &local_registration));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, target_desc, DRAM_SEG));
    source_.fill(0xa5);
    destination_.fill(0x31);

    constexpr size_t offset = 8;
    constexpr size_t length = 12;
    const std::array indices{0};
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(source_) + offset, length, 0});
    remote.addDesc({address(destination_) + offset, length, 0});
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    // Capture a local prepared list in which the observer is the only data transport.
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    nixl_opt_args_t incoming_write;
    incoming_write.backends = {sender_.ucx};
    incoming_write.includeConnInfo = true;
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, source_desc, DRAM_SEG, &incoming_write));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, remote, remote_list), NIXL_SUCCESS);

    // Give the responder only the UCX registration for its payload WRITEs.
    nixl_reg_dlist_t exposed(DRAM_SEG);
    exposed.addDesc(nixlBlobDesc(source_desc, {}));
    nixl_blob_t metadata;
    ASSERT_EQ(sender_.agent->getLocalPartialMD(exposed, metadata, &incoming_write), NIXL_SUCCESS);
    std::string loaded;
    ASSERT_EQ(target_.agent->loadRemoteMD(metadata, loaded), NIXL_SUCCESS);
    ASSERT_EQ(loaded, sender_name);

    auto args = options(true);
    nixlOperationsXferReqH *request = nullptr;
    const auto prepare = [&] {
        return sender_.operations->makeXferReq(
            NIXL_READ, local_list, indices, remote_list, indices, request, &args);
    };

    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin() + offset,
                           source_.begin() + offset + length,
                           destination_.begin() + offset));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    source_.fill(0xa5);
    args.notif = "read completed";

    // Only the responder's encoded staging buffer loses UCX coverage. Both
    // user buffers and the RREQ notification still have a working UCX path.
    nixl_opt_args_t ucx_only;
    ucx_only.backends = {target_.ucx};
    ASSERT_NE(target_.control.payload, 0u);
    nixl_reg_dlist_t pool(DRAM_SEG);
    pool.addDesc({target_.control.payload, 8 * payload_slot_bytes, 0});
    ASSERT_EQ(target_.agent->deregisterMem(pool, &ucx_only), NIXL_SUCCESS);
    const gtest::LogIgnoreGuard transport_submit(
        "no specified or potential backend had the required");
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");

    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_ERR_NOT_FOUND);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(target_.control.encodePosts, 2u);
    EXPECT_EQ(source_[offset], 0xa5);
    EXPECT_TRUE(received_.empty());

    target_.control.failEncodePost = 3;
    ASSERT_EQ(prepare(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{}), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_TRUE(std::equal(source_.begin() + offset,
                           source_.begin() + offset + length,
                           destination_.begin() + offset));
    EXPECT_EQ(source_[offset - 1], 0xa5);
    EXPECT_EQ(source_[offset + length], 0xa5);
    EXPECT_EQ(target_.control.encodePosts, 3u);
    EXPECT_EQ(sender_.control.decodePrepares, 1u);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{nixl_blob_t{}}));

    ASSERT_EQ(target_.agent->registerMem(pool, &ucx_only), NIXL_SUCCESS);

    // These observer registrations cover user buffers only. Remove them before pool teardown.
    nixl_opt_args_t observer_only;
    observer_only.backends = {sender_observer};
    ASSERT_EQ(sender_.agent->deregisterMem(exposed, &observer_only), NIXL_SUCCESS);
    observer_only.backends = {target_observer};
    exposed[0] = nixlBlobDesc(target_desc, {});
    ASSERT_EQ(target_.agent->deregisterMem(exposed, &observer_only), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, PostsFinalPayloadWithPriorPutOutstanding) {
    using testing::_;

    sender_.transportProgress = false;
    target_.transportProgress = false;
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *sender_observer = nullptr, *target_observer = nullptr;
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(sender_, sender_observer));
    ASSERT_NO_FATAL_FAILURE(createTransportObserver(target_, target_observer));
    attachPeer(sender_);
    attachPeer(target_);

    // The responder must use the mock transport for the destination buffer.
    nixl_opt_args_t mock_only;
    mock_only.backends = {sender_observer};
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers(&mock_only));

    size_t posts = 0;
    auto payload_status = NIXL_IN_PROG;
    auto &transport = *target_.transportObserver;
    ON_CALL(transport, postXfer(NIXL_WRITE, _, _, _, _, _))
        .WillByDefault([&](auto &, auto &, auto &, auto &, nixlBackendReqH *&, auto *) {
            ++posts;
            return NIXL_IN_PROG;
        });
    ON_CALL(transport, checkXfer(_)).WillByDefault([&](nixlBackendReqH *) {
        return payload_status;
    });

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 2, request, options()));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_TRUE(progressUntil([&] { return target_.control.encodePosts == 2; }));
    // The next manual pass polls the two encodes and posts both payloads.
    EXPECT_EQ(target_.operations->getNotifs(received_), NIXL_SUCCESS);
    EXPECT_EQ(posts, 2u);

    const gtest::LogIgnoreGuard transport_poll("MOCK_BACKEND.*returned error status");
    payload_status = NIXL_ERR_BACKEND;
    EXPECT_EQ(await(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, ReturnsDecodedAndRawChunksWithIdleResponder) {
    sender_.operationsProgress = true;
    target_.operationsProgress = true;
    target_.control.failEncodePrepare = 1;
    target_.control.failEncodePoll = 1;
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());

    for (size_t i = 0; i < 4; ++i) {
        std::fill_n(destination_.begin() + i * block_bytes, block_bytes, i == 2 ? 0x31 : 0x21 + i);
    }
    auto args = options(true);
    args.notif = "at creation";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 4, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"read decoded"}), NIXL_IN_PROG);

    auto status = NIXL_IN_PROG;
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    do {
        status = sender_.operations->getXferStatus(request);
        std::this_thread::sleep_for(1ms);
    } while (status == NIXL_IN_PROG && std::chrono::steady_clock::now() < deadline);
    ASSERT_EQ(status, NIXL_SUCCESS);
    EXPECT_EQ(source_, destination_);
    EXPECT_EQ(sender_.control.decodePrepares, 2u);
    EXPECT_EQ(sender_.control.decodePosts, 2u);
    EXPECT_EQ(target_.control.encodePrepares, 4u);
    EXPECT_EQ(target_.control.encodePosts, 3u);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 3 * block_bytes + 2);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_TRUE(progressUntil([&] { return !received_.empty(); }));
    EXPECT_EQ(received_[sender_name], (std::vector<nixl_blob_t>{"read decoded"}));
}

TEST_F(operationsReadTest, ShutsDownWithActivePeerWork) {
    target_.operationsProgress = true;
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x31);
    target_.control.holdEncode = 1;

    // Start responder-owned work without creating an initiator request to release.
    const nixlBasicDesc source{address(destination_), block_bytes, 0};
    const nixlBasicDesc destination{address(source_), block_bytes, 0};
    readQuery query{};
    query.id = 1;
    query.chunks = 1;
    query.slotBytes = payload_slot_bytes;
    query.stride = payload_slot_bytes;
    query.sourceMem = DRAM_SEG;
    query.destinationMem = DRAM_SEG;
    query.codec = "MOCK_CODEC";
    query.pairs.push_back({source, destination});
    nixl_opt_args_t ucx;
    ucx.backends = {sender_.ucx};
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(query), &ucx), NIXL_SUCCESS);
    const bool started = progressUntil([&] { return target_.control.encodePosts == 1; });
    if (!started) {
        target_.control.holdEncode = 0;
    }
    ASSERT_TRUE(started);

    // A native child may need to finish during teardown. Let it drain after requesting stop.
    const std::jthread release_codec([&] {
        std::this_thread::sleep_for(10ms);
        target_.control.holdEncode = 0;
    });
    target_.operations.reset();
}

TEST_F(operationsReadTest, DecodeFailureDrainsBothPeersAndIsolatesConcurrentRead) {
    sender_.control.failDecode = 1;
    sender_.control.holdDecode = true;
    sender_.control.holdDecodeAttempt = 2;
    target_.control.holdEncode = 3;
    const gtest::LogIgnoreGuard decode_failure("MOCK_CODEC.*returned error status");
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    destination_.fill(0x31);
    source_.fill(0x6a);

    nixlOperationsXferReqH *bad = nullptr, *good = nullptr;
    const auto args = options();
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 3, bad, args));
    ASSERT_EQ(sender_.operations->postXferReq(bad), NIXL_IN_PROG);
    const bool admitted = progressUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return sender_.control.decodePosts == 2 && target_.control.encodePosts == 3;
    });
    EXPECT_TRUE(admitted);
    sender_.control.holdDecode = false;
    EXPECT_TRUE(progressUntil([&] {
        EXPECT_EQ(sender_.operations->getXferStatus(bad), NIXL_IN_PROG);
        return sender_.control.decodeFailures == 1;
    }));

    // Let the local decode drain while the responder still owns the third encode.
    sender_.control.holdDecodeAttempt = 0;
    ASSERT_NO_FATAL_FAILURE(makeRead(3, 1, good, args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    const auto good_status = await(good);
    const auto bad_while_responder_held = sender_.operations->getXferStatus(bad);
    target_.control.holdEncode = 0;
    ASSERT_EQ(good_status, NIXL_SUCCESS);
    EXPECT_EQ(bad_while_responder_held, NIXL_IN_PROG);
    ASSERT_EQ(await(bad), NIXL_ERR_BACKEND);
    ASSERT_EQ(sender_.operations->releaseXferReq(bad), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);

    std::fill_n(source_.begin(), 3 * block_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(makeRead(3, 1, good, args));
    ASSERT_EQ(sender_.operations->postXferReq(good), NIXL_IN_PROG);
    ASSERT_EQ(await(good), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(good), NIXL_SUCCESS);
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + 3 * block_bytes, [](uint8_t value) {
        return value == 0x6a;
    }));
    EXPECT_TRUE(std::equal(
        source_.begin() + 3 * block_bytes, source_.end(), destination_.begin() + 3 * block_bytes));
}

TEST_F(operationsReadTest, CapturesEncodedSizeOnResponderAndRejectsSelfRead) {
    sender_.capture = false;
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    const auto args = options();
    nixl_xfer_dlist_t local(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    nixlOperationsXferReqH *request = nullptr;
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, local, sender_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    nixlOperationsDlistH *local_list = nullptr, *self_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(sender_name, local, self_list), NIXL_SUCCESS);
    const std::array indices{0};
    EXPECT_EQ(sender_.operations->makeXferReq(
                  NIXL_READ, local_list, indices, self_list, indices, request, &args),
              NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(self_list), NIXL_SUCCESS);

    destination_.fill(0x31);
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 1, request, args));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, OppositeReadsShareAnIdAndIgnoreLateControls) {
    ASSERT_NO_FATAL_FAILURE(createPeers());
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    std::fill_n(destination_.begin(), block_bytes, 0x31);
    std::fill_n(source_.begin() + block_bytes, block_bytes, 0x32);

    nixlOperationsXferReqH *forward = nullptr, *reverse = nullptr;
    const auto args = options();
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 1, forward, args));
    auto reverse_args = args;
    reverse_args.ops.front().backendCfg->handle = target_.codec;
    reverse_args.ops.back().backendCfg->handle = target_.codec;
    nixl_xfer_dlist_t local(DRAM_SEG), remote(DRAM_SEG);
    local.addDesc({address(destination_) + block_bytes, block_bytes, 0});
    remote.addDesc({address(source_) + block_bytes, block_bytes, 0});
    ASSERT_EQ(target_.operations->createXferReq(
                  NIXL_READ, local, remote, sender_name, reverse, &reverse_args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(forward), NIXL_IN_PROG);
    ASSERT_EQ(target_.operations->postXferReq(reverse), NIXL_IN_PROG);

    auto forward_status = NIXL_IN_PROG, reverse_status = NIXL_IN_PROG;
    ASSERT_TRUE(progressUntil([&] {
        forward_status = sender_.operations->getXferStatus(forward);
        reverse_status = target_.operations->getXferStatus(reverse);
        return forward_status != NIXL_IN_PROG && reverse_status != NIXL_IN_PROG;
    }));
    EXPECT_EQ(forward_status, NIXL_SUCCESS);
    EXPECT_EQ(reverse_status, NIXL_SUCCESS);
    EXPECT_TRUE(
        std::equal(source_.begin(), source_.begin() + 2 * block_bytes, destination_.begin()));
    ASSERT_EQ(sender_.operations->releaseXferReq(forward), NIXL_SUCCESS);
    ASSERT_EQ(target_.operations->releaseXferReq(reverse), NIXL_SUCCESS);

    ASSERT_EQ(target_.agent->genNotif(sender_name, serialize(readAbortAck{1})), NIXL_SUCCESS);
    ASSERT_EQ(target_.agent->genNotif(sender_name, serialize(readReject{1, NIXL_ERR_BACKEND})),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(readAbort{1})), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(makeRead(0, 1, forward, args));
    ASSERT_EQ(sender_.operations->postXferReq(forward), NIXL_IN_PROG);
    EXPECT_EQ(await(forward), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(forward), NIXL_SUCCESS);
}

TEST_F(operationsReadTest, ResolvesResponderCodecAndWritesRawPayload) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    ASSERT_NO_FATAL_FAILURE(registerHostBuffers());
    target_.control.failEncodePost = 1;
    destination_.fill(0x31);
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    constexpr size_t slot = 32 * 1024 * 1024;
    readQuery query{
        1,
        1,
        slot,
        slot,
        DRAM_SEG,
        DRAM_SEG,
        "ABSENT_CODEC",
        {},
        {{{address(destination_), block_bytes, 0}, {address(source_), block_bytes, 0}}}};
    const auto exchange_query = [&](nixl_notifs_t &messages) {
        ASSERT_EQ(sender_.agent->genNotif(target_name, serialize(query)), NIXL_SUCCESS);
        EXPECT_TRUE(progressUntil([&] {
            EXPECT_EQ(sender_.agent->getNotifs(messages), NIXL_SUCCESS);
            return !messages.empty();
        }));
        ASSERT_EQ(messages[target_name].size(), 1u);
    };
    nixl_notifs_t messages;
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto rejected = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(rejected);
    const auto *reject = std::get_if<readReject>(&*rejected);
    ASSERT_NE(reject, nullptr);
    EXPECT_EQ(reject->id, query.id);
    EXPECT_EQ(reject->status, NIXL_ERR_NOT_FOUND);
    EXPECT_EQ(target_.control.encodePosts, 0u);
    EXPECT_EQ(source_.front(), 0);

    query.id++;
    query.slotBytes /= 2;
    query.codec = "MOCK_CODEC";
    messages.clear();
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto mismatch = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(mismatch);
    reject = std::get_if<readReject>(&*mismatch);
    ASSERT_NE(reject, nullptr);
    EXPECT_EQ(reject->status, NIXL_ERR_INVALID_PARAM);

    query.id++;
    query.slotBytes = slot;
    messages.clear();
    ASSERT_NO_FATAL_FAILURE(exchange_query(messages));
    const auto accepted = parseSymmetricMessage(messages[target_name].front());
    ASSERT_TRUE(accepted);
    const auto *posted = std::get_if<postedChunk>(&*accepted);
    ASSERT_NE(posted, nullptr);
    EXPECT_EQ(posted->id, query.id);
    EXPECT_TRUE(posted->read);
    EXPECT_TRUE(posted->raw);
    EXPECT_EQ(target_.control.encodePosts, 1u);
    EXPECT_TRUE(std::equal(source_.begin(), source_.begin() + block_bytes, destination_.begin()));
}

class operationsStorageTest : public operationsWriteTest {
protected:
    void
    createStoragePeers(bool real_codec = false) {
        // Exercise contiguous UCX I/O for the storage headers and payloads.
        env_.addVar("NIXL_PLUGIN_UCX_SGL_ENABLE", "0");
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, real_codec));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, real_codec, false));
    }

    void
    createMockStoragePeers() {
        sender_.useUcx = false;
        target_.useUcx = false;
        ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
        ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
        const auto type = gtest::GetMockBackendName();
        for (auto *peer : {&sender_, &target_}) {
            peer->storageTransport = std::make_unique<mockStorageTransport>();
            nixl_b_params_t params;
            peer->storageTransport->engine.SetToParams(params);
            ASSERT_EQ(peer->agent->createBackend(type, params, peer->alternate), NIXL_SUCCESS);
        }
        // The recording transport handles storage I/O and has no callback path.
        const gtest::LogIgnoreGuard no_callback(
            "registered a notification callback, but no loaded backend supports it");
        sender_.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
            .agent = sender_.agent.get(), .backends = {{"MOCK_CODEC", sender_.codec}}});
    }

    template<typename Condition>
    bool
    progressStorageUntil(nixlOperationsXferReqH *request, Condition condition) {
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        do {
            sender_.operations->getXferStatus(request);
            if (condition()) {
                return true;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    }

    nixl_operations_opt_args_t
    storageOptions(nixl_xfer_op_t op) const {
        nixl_operations_opt_args_t args;
        const backendSpecificCfg codec{sender_.codec, {}};
        if (op == NIXL_WRITE) {
            args.ops = {opElement(compression::op_compress_lossless_t{}, codec), op_xfer_t{}};
        } else {
            args.ops = {op_xfer_t{}, opElement(compression::op_decompress_lossless_t{}, codec)};
        }
        return args;
    }

    nixl_status_t
    awaitStorage(nixlOperationsXferReqH *request) {
        auto status = NIXL_IN_PROG;
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        do {
            status = sender_.operations->getXferStatus(request);
            if (status != NIXL_IN_PROG) {
                return status;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        return status;
    }

    void
    makeStorage(nixl_xfer_op_t op,
                const nixl_xfer_dlist_t &local,
                const nixl_xfer_dlist_t &stored,
                nixlOperationsXferReqH *&request,
                bool prepared = false) {
        const auto args = storageOptions(op);
        if (!prepared) {
            ASSERT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                NIXL_SUCCESS);
            return;
        }
        nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list),
                  NIXL_SUCCESS);
        std::vector<int> indices;
        for (int i = 0; i < local.descCount(); ++i) {
            indices.push_back(i);
        }
        const auto status = sender_.operations->makeXferReq(
            op, local_list, indices, remote_list, indices, request, &args);
        EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
        ASSERT_EQ(status, NIXL_SUCCESS);
    }

    void
    checkMixedPayloadAndSkippedGap(bool fail_encode_poll);

    void
    completeStorage(nixlOperationsXferReqH *request,
                    size_t bytes,
                    const std::optional<nixl_blob_t> &notif = std::nullopt) {
        ASSERT_EQ(sender_.operations->postXferReq(request, notif), NIXL_IN_PROG);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        nixl_xfer_telem_t telemetry{};
        ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
        EXPECT_EQ(telemetry.totalBytes, bytes);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
};

TEST_F(operationsStorageTest, PublishesHeadersOutOfOrderAndNotifiesAfterAllComplete) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    constexpr size_t descriptor_count = 3;
    std::vector<uint8_t> object(descriptor_count * extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    auto &mock = *sender_.storageTransport;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    for (size_t i = 0; i < descriptor_count; ++i) {
        local.addDesc({address(source_) + i * block_bytes, block_bytes, 0});
        stored.addDesc({object_addr + i * extent, extent, 0});
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }

    auto args = storageOptions(NIXL_WRITE);
    args.notif = "published";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NOT_POSTED);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 5; }));
    EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_IN_PROG);
    EXPECT_EQ(mock.transfers[1].remoteAddress, object_addr);
    EXPECT_EQ(mock.transfers[3].remoteAddress, object_addr + extent);
    EXPECT_NE(mock.transfers[1].localAddress, mock.transfers[3].localAddress);
    EXPECT_EQ(mock.transfers[4].remoteAddress, object_addr + 2 * extent + storage_header_bytes);
    for (size_t i = 0; i < descriptor_count; ++i) {
        EXPECT_EQ(object[i * extent], 0xa5);
        EXPECT_EQ(object[i * extent + storage_header_bytes + 1], 0x31);
    }
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[3].released; }));
    EXPECT_EQ(object[extent], 'N');
    EXPECT_EQ(object[0], 0xa5);
    EXPECT_EQ(mock.transfers.size(), 5u);
    EXPECT_TRUE(mock.notifications.empty());

    mock.blocked[object_addr] = NIXL_SUCCESS;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 6; }));
    EXPECT_EQ(object[0], 'N');
    EXPECT_EQ(object[2 * extent], 0xa5);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(mock.transfers.back().remoteAddress, object_addr + 2 * extent);
    EXPECT_EQ(mock.transfers.back().notif, "published");

    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    EXPECT_EQ(object[2 * extent], 'N');
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"published"}));
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, descriptor_count * (storage_header_bytes + 2));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    // A failed header leaves the request active until all other posted headers drain.
    mock.transfers.clear();
    mock.notifications.clear();
    for (size_t i = 0; i < descriptor_count; ++i) {
        mock.blocked[object_addr + i * extent] = NIXL_IN_PROG;
    }
    args.notif.reset();
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 6; }));
    mock.blocked[object_addr] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[1].released; }));
    EXPECT_FALSE(mock.transfers[3].released);
    EXPECT_FALSE(mock.transfers[5].released);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    mock.blocked[object_addr + extent] = NIXL_SUCCESS;
    mock.blocked[object_addr + 2 * extent] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_TRUE(mock.transfers[3].released);
    EXPECT_TRUE(mock.transfers[5].released);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OrdersPackedWritesAndDrainsHeldSiblingOnPayloadError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t second_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t extent = second_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    local.addDesc({plain_addr + payload_slot_bytes, block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    stored.addDesc({object_addr + extent, extent, 0});
    auto &mock = *sender_.storageTransport;
    mock.blocked[object_addr + storage_header_bytes] = NIXL_IN_PROG;
    mock.blocked[object_addr + second_offset] = NIXL_IN_PROG;
    sender_.control.holdEncode = 1;
    sender_.control.failEncodePost = 2;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "unpublished";
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.encodePosts == 2; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_TRUE(mock.transfers.empty());
    sender_.control.holdEncode = 0;

    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers.size() == 2; }));
    EXPECT_EQ(mock.transfers[0].remoteAddress, object_addr + storage_header_bytes);
    EXPECT_EQ(mock.transfers[0].bytes, 2u);
    EXPECT_EQ(mock.transfers[1].remoteAddress, object_addr + second_offset);
    EXPECT_EQ(mock.transfers[1].bytes, block_bytes);
    mock.blocked[object_addr + storage_header_bytes] = NIXL_ERR_REMOTE_DISCONNECT;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return mock.transfers[0].released; }));
    EXPECT_FALSE(mock.transfers[1].released);
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);

    mock.blocked[object_addr + second_offset] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_REMOTE_DISCONNECT);
    EXPECT_TRUE(mock.transfers[1].released);
    EXPECT_EQ(mock.transfers.size(), 2u);
    EXPECT_EQ(sender_.control.encodePosts, 2u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(object).first(second_offset),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(second_offset, block_bytes),
                                    [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::ranges::all_of(std::span(object).subspan(extent),
                                    [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
}

TEST_F(operationsStorageTest, OverlapsPayloadReadWithDecodeAndDrainsOnDecodeError) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    const gtest::LogIgnoreGuard decode_poll("MOCK_CODEC.*returned error status");
    constexpr size_t chunks = 3;
    constexpr size_t extent = storage_header_bytes + chunks * storage_payload_alignment;
    constexpr size_t wire_bytes = storage_header_bytes + 2 * chunks;
    std::vector<uint8_t> object(extent, 0xa5);
    storageHeader header;
    header.version = htole32(storage_header_version);
    header.plainBytes = htole64(chunks * block_bytes);
    constexpr std::string_view codec = "MOCK_CODEC";
    std::ranges::copy(codec, header.codec.begin());
    for (size_t i = 0; i < chunks; ++i) {
        header.chunks[i] = {htole32(block_bytes), htole32(2)};
        const auto offset = storage_header_bytes + i * storage_payload_alignment;
        object[offset] = 0xff;
        object[offset + 1] = static_cast<uint8_t>(0x31 + i);
    }
    std::memcpy(object.data(), &header, sizeof(header));
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    const auto second_payload = object_addr + storage_header_bytes + storage_payload_alignment;
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), chunks * block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    auto &mock = *sender_.storageTransport;
    mock.blocked[second_payload] = NIXL_IN_PROG;
    sender_.control.holdDecodeAttempt = 1;
    sender_.control.failDecode = 1;
    source_.fill(0x6a);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_READ);
    args.notif = "decoded";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_TRUE(progressStorageUntil(
        request, [&] { return mock.transfers.size() == 3 && sender_.control.decodePosts == 1; }));
    EXPECT_TRUE(mock.transfers[0].released);
    EXPECT_EQ(mock.transfers[0].bytes, storage_header_bytes);
    EXPECT_EQ(mock.transfers[2].remoteAddress, second_payload);
    EXPECT_FALSE(mock.transfers[2].released);
    EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0x6a; }));

    sender_.control.holdDecodeAttempt = 0;
    ASSERT_TRUE(progressStorageUntil(request, [&] { return sender_.control.decodeFailures == 1; }));
    EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
    EXPECT_FALSE(mock.transfers[2].released);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
    mock.blocked[second_payload] = NIXL_SUCCESS;
    ASSERT_EQ(awaitStorage(request), NIXL_ERR_BACKEND);
    EXPECT_EQ(mock.transfers.size(), 3u);
    EXPECT_TRUE(mock.transfers[2].released);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(mock.notifications.empty());
    EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(block_bytes),
                                    [](uint8_t value) { return value == 0x6a; }));
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes));
    EXPECT_EQ(mock.notifications, (std::vector<nixl_blob_t>{"decoded"}));
    for (size_t i = 0; i < chunks; ++i) {
        EXPECT_TRUE(std::ranges::all_of(std::span(source_).subspan(i * block_bytes, block_bytes),
                                        [i](uint8_t value) { return value == 0x31 + i; }));
    }
}

TEST_F(operationsStorageTest, EnforcesPlaintextChunkCeilingAtCreationForDirectAndPrepared) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    constexpr size_t ceiling = payload_slot_bytes * max_chunks_per_descriptor;
    constexpr size_t granularity = 16; // Default scalar geometry in createPeer.
    constexpr uintptr_t plain_address = uintptr_t{1} << 44;
    constexpr uintptr_t stored_address = uintptr_t{2} << 44;
    constexpr size_t extent = storage_header_bytes + block_bytes;
    nixl_opt_args_t local_hint, remote_hint;
    local_hint.backends = {sender_.alternate};
    remote_hint.backends = {target_.alternate};
    // The mock registers these extents without accessing them. No request is posted.
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {plain_address, ceiling + granularity, 0}, DRAM_SEG, &local_hint));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(target_, {stored_address, extent, 0}, DRAM_SEG, &remote_hint));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t stored(DRAM_SEG);
    stored.addDesc({stored_address, extent, 0});
    nixlOperationsDlistH *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    constexpr std::array indices{0};
    for (const size_t length : {ceiling, ceiling + granularity}) {
        SCOPED_TRACE(length);
        const auto expected = length == ceiling ? NIXL_SUCCESS : NIXL_ERR_INVALID_PARAM;
        nixl_xfer_dlist_t local(DRAM_SEG);
        local.addDesc({plain_address, length, 0});
        nixlOperationsDlistH *local_list = nullptr;
        ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
        for (auto op : {NIXL_WRITE, NIXL_READ}) {
            SCOPED_TRACE(op);
            auto args = storageOptions(op);
            nixlOperationsXferReqH *request = nullptr;
            EXPECT_EQ(
                sender_.operations->createXferReq(op, local, stored, target_name, request, &args),
                expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
            EXPECT_EQ(sender_.operations->makeXferReq(
                          op, local_list, indices, remote_list, indices, request, &args),
                      expected);
            if (request) {
                EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
            }
        }
        EXPECT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    }
    EXPECT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    EXPECT_TRUE(sender_.storageTransport->transfers.empty());
}

void
operationsStorageTest::checkMixedPayloadAndSkippedGap(bool fail_encode_poll) {
    if (fail_encode_poll) {
        sender_.control.failEncodePoll = 2;
    } else {
        sender_.control.failEncodePrepare = 2;
    }
    const gtest::LogIgnoreGuard encode_prepare("MOCK_CODEC.*failed to prepare the transfer");
    const gtest::LogIgnoreGuard encode_poll("MOCK_CODEC.*returned error status");
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t plain_bytes = payload_slot_bytes + block_bytes;
    constexpr size_t wire_bytes = storage_header_bytes + 2 + block_bytes;
    constexpr size_t raw_offset = storage_header_bytes + storage_payload_alignment;
    constexpr size_t stored_bytes = raw_offset + block_bytes;
    std::unique_ptr<uint8_t, decltype(&std::free)> plain(
        static_cast<uint8_t *>(std::aligned_alloc(64, plain_bytes)), std::free);
    ASSERT_NE(plain, nullptr);
    std::fill_n(plain.get(), payload_slot_bytes, 0x31);
    std::fill_n(plain.get() + payload_slot_bytes, block_bytes, 0x42);
    std::vector<uint8_t> object(stored_bytes + block_bytes, 0xa5);
    const auto plain_addr = reinterpret_cast<uintptr_t>(plain.get());
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, {plain_addr, plain_bytes, 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({plain_addr, plain_bytes, 0});
    stored.addDesc({stored_addr, stored_bytes, 0});
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes));
    EXPECT_EQ(sender_.control.encodePrepares, 2u);
    EXPECT_EQ(sender_.control.encodePosts, fail_encode_poll ? 2u : 1u);

    storageHeader header;
    std::memcpy(&header, object.data(), sizeof(header));
    EXPECT_EQ(header.magic, (std::array<char, 4>{'N', 'X', 'S', 'T'}));
    EXPECT_EQ(le32toh(header.version), storage_header_version);
    EXPECT_EQ(le64toh(header.plainBytes), plain_bytes);
    EXPECT_EQ(std::string_view(header.codec.data(), 10), "MOCK_CODEC");
    EXPECT_EQ(le32toh(header.chunks[0].plainBytes), payload_slot_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    EXPECT_EQ(le32toh(header.chunks[1].plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[1].wireBytesAndRaw), storage_raw_flag | block_bytes);
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.begin() + raw_offset,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + raw_offset,
                            object.begin() + stored_bytes,
                            [](uint8_t value) { return value == 0x42; }));

    std::fill_n(plain.get(), plain_bytes, 0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, wire_bytes));
    EXPECT_EQ(sender_.control.decodePrepares, 1u);
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(plain.get(), plain.get() + payload_slot_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    EXPECT_TRUE(std::all_of(plain.get() + payload_slot_bytes,
                            plain.get() + plain_bytes,
                            [](uint8_t value) { return value == 0x42; }));
    EXPECT_TRUE(std::all_of(
        object.begin() + stored_bytes, object.end(), [](uint8_t value) { return value == 0xa5; }));

    const auto &transfers = sender_.storageTransport->transfers;
    ASSERT_EQ(transfers.size(), 6u);
    const std::array expected_offsets{
        storage_header_bytes, raw_offset, size_t{0}, size_t{0}, storage_header_bytes, raw_offset};
    const std::array expected_sizes{
        size_t{2}, block_bytes, storage_header_bytes, storage_header_bytes, size_t{2}, block_bytes};
    size_t written = 0, read = 0;
    for (size_t i = 0; i < transfers.size(); ++i) {
        EXPECT_EQ(transfers[i].op, i < 3 ? NIXL_WRITE : NIXL_READ);
        EXPECT_EQ(transfers[i].remoteAddress, stored_addr + expected_offsets[i]);
        EXPECT_EQ(transfers[i].bytes, expected_sizes[i]);
        (i < 3 ? written : read) += transfers[i].bytes;
    }
    EXPECT_EQ(written, wire_bytes);
    EXPECT_EQ(read, wire_bytes);

    // The first payload fits, but the raw tail would cross the descriptor boundary.
    std::fill(object.begin(), object.end(), 0xa5);
    sender_.control.failEncodePost = sender_.control.encodePosts + 2;
    sender_.storageTransport->transfers.clear();
    nixl_xfer_dlist_t short_store(DRAM_SEG);
    short_store.addDesc({stored_addr, stored_bytes - 1, 0});
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(transfers.size(), 1u);
    EXPECT_EQ(transfers.front().remoteAddress, stored_addr + storage_header_bytes);
    EXPECT_EQ(transfers.front().bytes, 2u);
    EXPECT_TRUE(std::all_of(object.begin(),
                            object.begin() + storage_header_bytes,
                            [](uint8_t value) { return value == 0xa5; }));
    EXPECT_TRUE(std::all_of(object.begin() + storage_header_bytes + 2,
                            object.end(),
                            [](uint8_t value) { return value == 0xa5; }));
}

TEST_F(operationsStorageTest, RecordsMixedPayloadAndSkippedGapInBothDirections) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(false));
}

TEST_F(operationsStorageTest, FallsBackToOriginalBytesAfterEncodePollError) {
    ASSERT_NO_FATAL_FAILURE(checkMixedPayloadAndSkippedGap(true));
}

TEST_F(operationsStorageTest, RejectsMalformedHeadersBeforeReadingPayload) {
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({stored_addr, object.size(), 0});
    source_.fill(0x31);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    storageHeader valid;
    std::memcpy(&valid, object.data(), sizeof(valid));
    using edit_t = void (*)(storageHeader &);
    const std::array<edit_t, 6> edits{
        [](storageHeader &h) { h.magic[0] = '?'; },
        [](storageHeader &h) { h.version = htole32(storage_header_version + 1); },
        [](storageHeader &h) { h.plainBytes = htole64(block_bytes + 1); },
        [](storageHeader &h) { h.chunks[0].wireBytesAndRaw = htole32(storage_raw_flag | 2); },
        [](storageHeader &h) { h.codec[0] = '?'; },
        [](storageHeader &h) { h.chunks[1].wireBytesAndRaw = htole32(1); },
    };
    source_.fill(0x6a);
    for (size_t i = 0; i < edits.size(); ++i) {
        SCOPED_TRACE(i);
        auto broken = valid;
        edits[i](broken);
        std::memcpy(object.data(), &broken, sizeof(broken));
        sender_.storageTransport->transfers.clear();
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        ASSERT_EQ(sender_.storageTransport->transfers.size(), 1u);
        EXPECT_EQ(sender_.storageTransport->transfers[0].bytes, storage_header_bytes);
        EXPECT_EQ(sender_.control.decodePosts, 0u);
        EXPECT_TRUE(std::ranges::all_of(source_, [](uint8_t value) { return value == 0x6a; }));
    }
    std::memcpy(object.data(), &valid, sizeof(valid));
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, DisabledTelemetryTakesPrecedenceOverRequestStatus) {
    env_.unsetVar("NIXL_TELEMETRY_ENABLE");
    sender_.capture = false;
    sender_.control.failEncodePost = 1;
    const gtest::LogIgnoreGuard encode_post("MOCK_CODEC.*failed to post the transfer");
    ASSERT_NO_FATAL_FAILURE(createMockStoragePeers());

    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(extent, 0xa5);
    const auto object_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {object_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc({object_addr, extent, 0});
    source_.fill(0x31);

    for (const auto op : {NIXL_WRITE, NIXL_READ}) {
        SCOPED_TRACE(op);
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(op, local, stored, request));
        nixl_xfer_telem_t telemetry{};
        telemetry.totalBytes = 17;
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
        ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
        EXPECT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_ERR_NO_TELEMETRY);
        EXPECT_EQ(telemetry.totalBytes, 17u);
        EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
        if (op == NIXL_WRITE) {
            source_.fill(0xa5);
        }
    }
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
    EXPECT_TRUE(std::equal(
        source_.begin(), source_.begin() + block_bytes, object.begin() + storage_header_bytes));
    EXPECT_EQ(source_.front(), 0x31);
}

TEST_F(operationsStorageTest, OverflowReturnsTerminalErrorAndReleasesLeases) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> object(2 * extent, 0xa5);
    const auto stored_addr = reinterpret_cast<uintptr_t>(object.data());
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, {stored_addr, object.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), short_store(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    short_store.addDesc({stored_addr, storage_header_bytes + 1, 0});
    stored.addDesc({stored_addr, extent, 0});
    source_.fill(0x31);

    // Cycle beyond the header pool capacity with a failure after encoding.
    for (size_t i = 0; i <= storage_header_slots; ++i) {
        nixlOperationsXferReqH *request = nullptr;
        ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, short_store, request));
        ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
        if (i == 0) {
            sender_.control.holdEncode = 1;
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->getXferStatus(request), NIXL_IN_PROG);
            EXPECT_EQ(sender_.operations->releaseXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            EXPECT_EQ(sender_.operations->postXferReq(request), NIXL_ERR_REPOST_ACTIVE);
            sender_.control.holdEncode = 0;
        }
        ASSERT_EQ(awaitStorage(request), NIXL_ERR_INVALID_PARAM);
        ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    }
    EXPECT_TRUE(std::ranges::all_of(object, [](uint8_t value) { return value == 0xa5; }));

    local.addDesc({address(source_) + block_bytes, block_bytes, 0});
    stored.addDesc({stored_addr + extent, extent, 0});
    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request, nixl_blob_t{"published"}), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, 2 * (storage_header_bytes + 2));
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    nixl_notifs_t messages;
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    do {
        ASSERT_EQ(target_.agent->getNotifs(messages), NIXL_SUCCESS);
        if (!messages.empty()) {
            break;
        }
        std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    EXPECT_EQ(messages[sender_name], (std::vector<nixl_blob_t>{"published"}));
    EXPECT_EQ(object[storage_header_bytes], 0xff);
    EXPECT_EQ(object[storage_header_bytes + 1], 0x31);
    EXPECT_EQ(object[extent + storage_header_bytes], 0xff);
    EXPECT_EQ(object[extent + storage_header_bytes + 1], 0x31);
    source_.fill(0x6a);

    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, 2 * (storage_header_bytes + 2)));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + 2 * block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, RecreatesPreparedStorageHandlesAfterMetadataReload) {
    ASSERT_NO_FATAL_FAILURE(createStoragePeers());
    constexpr size_t extent = storage_header_bytes + block_bytes;
    std::vector<uint8_t> original(extent, 0xa5), replacement(extent, 0x6a);
    const nixlBasicDesc old_object{reinterpret_cast<uintptr_t>(original.data()), extent, 0};
    const nixlBasicDesc new_object{reinterpret_cast<uintptr_t>(replacement.data()), extent, 0};
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, old_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    source_.fill(0x31);

    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(old_object);
    nixlOperationsDlistH *local_list = nullptr, *remote_list = nullptr;
    ASSERT_EQ(sender_.operations->prepXferDlist(local, local_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->prepXferDlist(target_name, stored, remote_list), NIXL_SUCCESS);
    const std::array indices{0};
    const auto args = storageOptions(NIXL_WRITE);
    nixlOperationsXferReqH *request = nullptr;
    ASSERT_EQ(sender_.operations->makeXferReq(
                  NIXL_WRITE, local_list, indices, remote_list, indices, request, &args),
              NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->getXferStatus(request), NIXL_ERR_NOT_POSTED);

    ASSERT_EQ(sender_.agent->invalidateRemoteMD(target_name), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(remote_list), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releasedDlistH(local_list), NIXL_SUCCESS);
    nixl_reg_dlist_t registration(DRAM_SEG);
    registration.addDesc(nixlBlobDesc(old_object, {}));
    ASSERT_EQ(target_.agent->deregisterMem(registration), NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, new_object, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(loadPeer(sender_, target_, target_name));

    stored[0] = new_object;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::ranges::all_of(original, [](uint8_t value) { return value == 0xa5; }));
    EXPECT_EQ(replacement[storage_header_bytes + 1], 0x31);

    source_.fill(0x6a);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request, true));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
}

TEST_F(operationsStorageTest, DefaultCodecMustAdvertiseLosslessDecode) {
    sender_.supportedOps = "compress_lossless";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    // Install a test codec in the lossless default slot with an encode-only instance.
    sender_.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
        .agent = sender_.agent.get(), .backends = {{"NVCOMP", sender_.codec}}});

    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{address(source_), block_bytes, 0};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(DRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    nixl_operations_opt_args_t args;
    args.ops = {compression::op_compress_lossless_t{}, op_xfer_t{}};
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    args.ops = {op_xfer_t{}, compression::op_decompress_lossless_t{}};
    EXPECT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, target_name, request, &args),
        NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);
    EXPECT_EQ(sender_.control.decodePrepares, 0u);
}

#ifdef HAVE_POSIX_OPERATIONS_TEST
TEST_F(operationsStorageTest, PosixStorageRoundTrip) {
    // POSIX handles the stored extent locally and UCX delivers the completion notification.
    env_.addVar("UCX_TLS", "self,tcp,cuda_copy");
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    nixlBackendH *posix = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("POSIX", {}, posix), NIXL_SUCCESS);
    sender_.operations = std::make_unique<nixlOperationsAgent>(nixlOperationsAgentConfig{
        .agent = sender_.agent.get(), .backends = {{"MOCK_CODEC", sender_.codec}}});

    const auto close_file = [](FILE *file) { std::fclose(file); };
    const std::unique_ptr<FILE, decltype(close_file)> file(std::tmpfile(), close_file);
    ASSERT_NE(file, nullptr);
    const auto fd = fileno(file.get());
    constexpr size_t file_bytes = storage_header_bytes + block_bytes;
    ASSERT_EQ(ftruncate(fd, file_bytes), 0);
    const nixlBasicDesc extent{0, file_bytes, static_cast<uint64_t>(fd)};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, extent, FILE_SEG));
    ASSERT_NO_FATAL_FAILURE(
        registerBuffer(sender_, {address(source_), source_.size(), 0}, DRAM_SEG));
    nixl_xfer_dlist_t local(DRAM_SEG), stored(FILE_SEG);
    local.addDesc({address(source_), block_bytes, 0});
    stored.addDesc(extent);
    source_.fill(0x31);

    const auto expect_notification = [&](const nixl_blob_t &expected) {
        nixl_notifs_t messages;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        do {
            ASSERT_EQ(sender_.operations->getNotifs(messages), NIXL_SUCCESS);
            if (!messages.empty()) {
                break;
            }
            std::this_thread::sleep_for(1ms);
        } while (std::chrono::steady_clock::now() < deadline);
        EXPECT_EQ(messages, (nixl_notifs_t{{sender_name, {expected}}}));
        messages.clear();
        ASSERT_EQ(sender_.operations->getNotifs(messages), NIXL_SUCCESS);
        EXPECT_TRUE(messages.empty());
    };

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.notif = "write at creation";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2, nixl_blob_t{}));
    storageHeader header;
    ASSERT_EQ(pread(fd, &header, sizeof(header), 0), static_cast<ssize_t>(sizeof(header)));
    EXPECT_EQ(header.magic, storage_magic);
    EXPECT_EQ(le32toh(header.version), storage_header_version);
    EXPECT_EQ(le64toh(header.plainBytes), block_bytes);
    EXPECT_EQ(le32toh(header.chunks[0].wireBytesAndRaw), 2u);
    ASSERT_NO_FATAL_FAILURE(expect_notification(""));

    source_.fill(0x6a);
    args = storageOptions(NIXL_READ);
    args.notif = "read decoded";
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_READ, local, stored, sender_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + 2));
    EXPECT_EQ(sender_.control.decodePosts, 1u);
    EXPECT_TRUE(std::all_of(source_.begin(), source_.begin() + block_bytes, [](uint8_t value) {
        return value == 0x31;
    }));
    ASSERT_NO_FATAL_FAILURE(expect_notification("read decoded"));
}
#endif

#ifdef HAVE_NVCOMP_OPERATIONS_TEST
TEST_F(operationsStorageTest, ExplicitCodecMustAdvertiseLossyEncode) {
    sender_.control.registerVramOnly = true;
    sender_.supportedOps = "compress_lossy";
    ASSERT_NO_FATAL_FAILURE(createPeer(sender_, sender_name, false, false));
    ASSERT_NO_FATAL_FAILURE(createPeer(target_, target_name, false, false));
    nixlBackendH *nvcomp = nullptr;
    ASSERT_EQ(sender_.agent->createBackend("NVCOMP", {}, nvcomp), NIXL_SUCCESS);
    sender_.operations = std::make_unique<nixlOperationsAgent>(
        nixlOperationsAgentConfig{.agent = sender_.agent.get(),
                                  .backends = {{"NVCOMP", nvcomp}, {"MOCK_CODEC", sender_.codec}}});

    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *plaintext = nullptr;
    ASSERT_EQ(cudaMalloc(&plaintext, block_bytes), cudaSuccess);
    gpuSource_.reset(plaintext);
    std::vector<uint8_t> object(storage_header_bytes + block_bytes);
    const nixlBasicDesc input{
        reinterpret_cast<uintptr_t>(plaintext), block_bytes, static_cast<uint64_t>(device)};
    const nixlBasicDesc extent{reinterpret_cast<uintptr_t>(object.data()), object.size(), 0};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, input, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, extent, DRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(DRAM_SEG);
    local.addDesc(input);
    stored.addDesc(extent);

    nixlOperationsXferReqH *request = nullptr;
    auto args = storageOptions(NIXL_WRITE);
    args.ops.front().backendCfg->handle = nvcomp;
    const auto create = [&] {
        return sender_.operations->createXferReq(
            NIXL_WRITE, local, stored, target_name, request, &args);
    };
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    args.ops.front().op = compression::op_compress_lossy_t{};
    EXPECT_EQ(create(), NIXL_ERR_NOT_SUPPORTED);
    EXPECT_EQ(request, nullptr);

    args.ops.front().backendCfg->handle = sender_.codec;
    ASSERT_EQ(create(), NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);
    EXPECT_EQ(sender_.control.encodePrepares, 0u);
}

TEST_F(operationsStorageTest, UcxNvcompStorageRoundTrip) {
    env_.popVar();
    ASSERT_NO_FATAL_FAILURE(createStoragePeers(true));
    constexpr size_t bytes = 1024 * 1024;
    constexpr size_t capacity = bytes + storage_header_bytes;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    const auto device_id = static_cast<uint64_t>(device);
    void *plain = nullptr, *object = nullptr;
    ASSERT_EQ(cudaMalloc(&plain, bytes), cudaSuccess);
    gpuSource_.reset(plain);
    ASSERT_EQ(cudaMalloc(&object, capacity), cudaSuccess);
    gpuDestination_.reset(object);
    const nixlBasicDesc local_desc{reinterpret_cast<uintptr_t>(plain), bytes, device_id};
    const nixlBasicDesc stored_desc{reinterpret_cast<uintptr_t>(object), capacity, device_id};
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, local_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, stored_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());
    nixl_xfer_dlist_t local(VRAM_SEG), stored(VRAM_SEG);
    local.addDesc(local_desc);
    stored.addDesc(stored_desc);
    ASSERT_EQ(cudaMemset(plain, 0x31, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    nixlOperationsXferReqH *request = nullptr;
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_WRITE, local, stored, request));
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(awaitStorage(request), NIXL_SUCCESS);
    storageHeader header;
    ASSERT_EQ(cudaMemcpy(&header, object, sizeof(header), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(std::string_view(header.codec.data(), 6), "NVCOMP");
    const auto encoded = le32toh(header.chunks[0].wireBytesAndRaw);
    EXPECT_EQ(encoded & storage_raw_flag, 0u);
    EXPECT_GT(encoded, 0u);
    EXPECT_LT(encoded, bytes);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_EQ(telemetry.totalBytes, storage_header_bytes + encoded);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    ASSERT_EQ(cudaMemset(plain, 0x6a, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(makeStorage(NIXL_READ, local, stored, request));
    ASSERT_NO_FATAL_FAILURE(completeStorage(request, storage_header_bytes + encoded));
    std::vector<uint8_t> restored(bytes);
    ASSERT_EQ(cudaMemcpy(restored.data(), plain, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(restored, [](uint8_t byte) { return byte == 0x31; }));
}

TEST_F(operationsWriteTest, UcxNvcompWrite) {
    // Use the configured CUDA-capable transport for this device-to-device WRITE.
    env_.popVar();
    sender_.operationsProgress = true;
    target_.operationsProgress = true;
    ASSERT_NO_FATAL_FAILURE(createPeers(true, true));
    nixl_b_params_t params;
    nixl_mem_list_t mems;
    ASSERT_EQ(sender_.agent->getPluginParams("NVCOMP", mems, params), NIXL_SUCCESS);
    EXPECT_FALSE(params.contains("telemetry_capture_enabled"));
    ASSERT_EQ(sender_.agent->getBackendParams(sender_.codec, mems, params), NIXL_SUCCESS);
    EXPECT_EQ(params.at("telemetry_capture_enabled"), "true");
    constexpr size_t bytes = 1024 * 1024;
    int device = 0;
    ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
    void *src = nullptr, *dst = nullptr;
    ASSERT_EQ(cudaMalloc(&src, bytes), cudaSuccess);
    gpuSource_.reset(src);
    ASSERT_EQ(cudaMalloc(&dst, bytes), cudaSuccess);
    gpuDestination_.reset(dst);
    ASSERT_EQ(cudaMemset(src, 0x19, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemset(dst, 0xa5, bytes), cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const nixlBasicDesc src_desc(reinterpret_cast<uintptr_t>(src), bytes, device);
    const nixlBasicDesc dst_desc(reinterpret_cast<uintptr_t>(dst), bytes, device);
    ASSERT_NO_FATAL_FAILURE(registerBuffer(sender_, src_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(registerBuffer(target_, dst_desc, VRAM_SEG));
    ASSERT_NO_FATAL_FAILURE(exchange());

    nixl_xfer_dlist_t local(VRAM_SEG), remote(VRAM_SEG);
    local.addDesc(src_desc);
    remote.addDesc(dst_desc);
    auto args = options(true);
    nixlOperationsXferReqH *request = nullptr;
    const std::array invalid_params{
        nixl_b_params_t{{"mock_dictionary", "encoder=v2"}},
        nixl_b_params_t{{"data_type", "int16"}},
        nixl_b_params_t{{"compression_algorithm", "ans"}},
        nixl_b_params_t{{"data_type", "UCHAR\ncompression_algorithm=ANS"}},
    };
    for (const auto &params : invalid_params) {
        auto invalid_args = args;
        invalid_args.ops.front().backendCfg->params = params;
        EXPECT_EQ(sender_.operations->createXferReq(
                      NIXL_WRITE, local, remote, target_name, request, &invalid_args),
                  NIXL_ERR_INVALID_PARAM);
        EXPECT_EQ(request, nullptr);
    }
    ASSERT_EQ(
        sender_.operations->createXferReq(NIXL_WRITE, local, remote, target_name, request, &args),
        NIXL_SUCCESS);
    ASSERT_EQ(sender_.operations->postXferReq(request), NIXL_IN_PROG);
    ASSERT_EQ(await(request), NIXL_SUCCESS);
    nixl_xfer_telem_t telemetry{};
    ASSERT_EQ(sender_.operations->getXferTelemetry(request, telemetry), NIXL_SUCCESS);
    EXPECT_GT(telemetry.totalBytes, 0u);
    EXPECT_LT(telemetry.totalBytes, bytes);
    ASSERT_EQ(sender_.operations->releaseXferReq(request), NIXL_SUCCESS);

    std::vector<uint8_t> output(bytes);
    ASSERT_EQ(cudaMemcpy(output.data(), dst, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(std::ranges::all_of(output, [](uint8_t value) { return value == 0x19; }));
}
#endif

} // namespace
