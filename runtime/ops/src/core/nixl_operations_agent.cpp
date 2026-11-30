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
#include "nixl_operations_agent.h"
#include "storage_runtime.h"
#include "symmetric_runtime.h"

#include "common/nixl_log.h"
#include "serdes/serdes.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace nixlOperations;

constexpr size_t payload_slots = 8;
constexpr size_t payload_bytes = payload_slot_bytes * payload_slots;
constexpr size_t host_alignment = 4096;

void
checkStatus(nixl_status_t status, std::string_view action) {
    if (status != NIXL_SUCCESS) {
        throw std::runtime_error(std::string(action) + ": " + nixlEnumStrings::statusStr(status));
    }
}

void
checkCuda(cudaError_t status, const char *action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

int
currentDevice() {
    int device = 0;
    checkCuda(cudaGetDevice(&device), "Get current CUDA device for operations");
    return device;
}

using allocation_t = std::unique_ptr<void, void (*)(void *)>;

allocation_t
allocateHost(size_t bytes, size_t alignment = host_alignment) {
    allocation_t memory(std::aligned_alloc(alignment, bytes), std::free);
    if (!memory) {
        throw std::runtime_error("Allocate operations host pool");
    }
    return memory;
}

allocation_t
allocateDevice(size_t bytes) {
    void *ptr = nullptr;
    checkCuda(cudaMalloc(&ptr, bytes), "Allocate operations GPU pool");
    return allocation_t(ptr, [](void *memory) { cudaFree(memory); });
}

class registeredRegion {
public:
    registeredRegion(nixlAgent &agent,
                     nixl_mem_t mem,
                     size_t bytes,
                     uint64_t device,
                     allocation_t allocation,
                     size_t alignment = 1)
        : agent_(agent),
          memory_(std::move(allocation)),
          registration_(mem) {
        const auto base = reinterpret_cast<uintptr_t>(memory_.get());
        const auto aligned = base + (alignment - base % alignment) % alignment;
        registration_.addDesc(nixlBlobDesc{aligned, bytes, device});
        checkStatus(agent_.registerMem(registration_), "Register operations pool");
    }

    ~registeredRegion() {
        const auto status = agent_.deregisterMem(registration_);
        // Another backend may have other registrations of this memory type and no entry
        // for this region. Core still removes every matching entry in that case.
        if (status != NIXL_SUCCESS && status != NIXL_ERR_NOT_FOUND) {
            NIXL_ERROR << "Deregister operations pool: " << nixlEnumStrings::statusStr(status);
        }
    }

    registeredRegion(const registeredRegion &) = delete;
    registeredRegion &
    operator=(const registeredRegion &) = delete;

    [[nodiscard]] nixl_mem_t
    memType() const noexcept {
        return registration_.getType();
    }

    [[nodiscard]] const nixlBasicDesc &
    descriptor() const noexcept {
        return registration_[0];
    }

    void
    checkCodec(const nixl_backend_t &type, nixlBackendH *codec) const {
        nixl_opt_args_t hint;
        hint.backends = {codec};
        nixl_xfer_dlist_t descs(memType());
        descs.addDesc(registration_[0]);
        nixlDlistH *list = nullptr;
        const auto status = agent_.prepXferDlist(descs, list, &hint);
        if (status != NIXL_SUCCESS) {
            checkStatus(status, "Prepare operations payload pool for codec " + type);
        }
        checkStatus(agent_.releasedDlistH(list), "Release operations payload pool preparation");
    }

private:
    nixlAgent &agent_;
    allocation_t memory_;
    nixl_reg_dlist_t registration_;
};

codec_map_t
readCodecs(nixlAgent &agent, const nixlOperationsAgentConfig &cfg) {
    codec_map_t codecs;
    for (const auto &[type, handle] : cfg.backends) {
        if (!handle) {
            throw std::runtime_error("Missing operations codec handle for " + type);
        }
        codecBackend codec{handle, {}, {}};
        checkStatus(agent.getBackendParams(handle, codec.mems, codec.params),
                    "Query operations codec " + type);
        if (!validCodecRequirements(codec.params)) {
            throw std::runtime_error("Invalid operations codec requirements for " + type);
        }
        const auto capture = codec.params.find("telemetry_capture_enabled");
        codec.captureTelemetry = capture != codec.params.end() && capture->second == "true";
        codecs.emplace(type, std::move(codec));
    }
    return codecs;
}

std::string
localName(nixlAgent &agent) {
    nixl_blob_t metadata;
    checkStatus(agent.getLocalPartialMD(nixl_reg_dlist_t(DRAM_SEG), metadata),
                "Read operations agent metadata");
    nixlSerDes reader;
    checkStatus(reader.importStr(metadata), "Read operations agent metadata");
    auto name = reader.getStr("Agent");
    if (name.empty()) {
        throw std::runtime_error("Read operations agent name");
    }
    return name;
}

nixlAgent &
configuredAgent(const nixlOperationsAgentConfig &cfg) {
    if (!cfg.agent) {
        throw std::runtime_error("Operations agent requires a nixlAgent");
    }
    return *cfg.agent;
}

bool
validOperation(nixl_xfer_op_t operation) {
    return operation == NIXL_WRITE || operation == NIXL_READ;
}

bool
symmetricOperations(const nixl_operations_opt_args_t &args) {
    if (args.ops.size() != 3 || !std::holds_alternative<op_xfer_t>(args.ops[1].op) ||
        args.ops[1].backendCfg) {
        return false;
    }
    const auto &encode = args.ops.front().op;
    const auto &decode = args.ops.back().op;
    return (std::holds_alternative<compression::op_compress_lossless_t>(encode) &&
            std::holds_alternative<compression::op_decompress_lossless_t>(decode)) ||
        (std::holds_alternative<compression::op_compress_lossy_t>(encode) &&
         std::holds_alternative<compression::op_decompress_lossy_t>(decode));
}

const opElement *
storageCodec(nixl_xfer_op_t operation, const nixl_operations_opt_args_t *args) {
    if (!args || args->ops.size() != 2) {
        return nullptr;
    }
    const bool write = operation == NIXL_WRITE;
    const auto &transfer = args->ops[write ? 1 : 0];
    const auto &codec = args->ops[write ? 0 : 1];
    if (!std::holds_alternative<op_xfer_t>(transfer.op) || transfer.backendCfg) {
        return nullptr;
    }
    const bool valid = write ?
        std::holds_alternative<compression::op_compress_lossless_t>(codec.op) ||
            std::holds_alternative<compression::op_compress_lossy_t>(codec.op) :
        std::holds_alternative<compression::op_decompress_lossless_t>(codec.op) ||
            std::holds_alternative<compression::op_decompress_lossy_t>(codec.op);
    return valid ? &codec : nullptr;
}

nixl_status_t
plainOptions(const nixl_operations_opt_args_t *args, nixl_opt_args_t &opts) {
    if (!args) {
        return NIXL_SUCCESS;
    }
    if (args->ops.size() != 1 || !std::holds_alternative<op_xfer_t>(args->ops.front().op)) {
        return NIXL_ERR_NOT_SUPPORTED;
    }
    if (args->ops.front().backendCfg) {
        return NIXL_ERR_INVALID_PARAM;
    }
    opts.notif = args->notif;
    opts.customParam = args->customParam;
    return NIXL_SUCCESS;
}

} // namespace

class nixlOperationsDlistH {
public:
    template<typename Descs>
    nixlOperationsDlistH(const nixlOperationsAgentData &owner,
                         const std::string &agent_name,
                         const Descs &descs)
        : owner(owner),
          agentName(agent_name),
          descriptors(descs) {}

    const nixlOperationsAgentData &owner;
    const std::string agentName;
    const std::variant<nixl_xfer_dlist_t, nixl_stride_dlist_t> descriptors;
    nixlDlistH *inner = nullptr;
};

namespace {

nixl_xfer_dlist_t
selectDescriptors(const nixlOperationsDlistH &list, std::span<const int> indices) {
    return std::visit(
        [&](const auto &descs) {
            nixl_xfer_dlist_t selected(descs.getType());
            selected.reserve(indices.size());
            for (const auto index : indices) {
                if (index < 0) {
                    selected.clear();
                    break;
                }
                size_t offset = static_cast<size_t>(index);
                if constexpr (std::is_same_v<std::decay_t<decltype(descs)>, nixl_xfer_dlist_t>) {
                    if (offset >= static_cast<size_t>(descs.descCount())) {
                        selected.clear();
                        break;
                    }
                    selected.addDesc(descs[offset]);
                } else {
                    for (const auto &run : descs) {
                        if (offset < run.count) {
                            selected.addDesc({run.addr + offset * run.stride, run.len, run.devId});
                            break;
                        }
                        offset -= run.count;
                    }
                }
            }
            if (static_cast<size_t>(selected.descCount()) != indices.size()) {
                selected.clear();
            }
            return selected;
        },
        list.descriptors);
}

} // namespace

class nixlOperationsXferReqH {
public:
    explicit nixlOperationsXferReqH(const nixlOperationsAgentData &owner) : owner(owner) {}

    const nixlOperationsAgentData &owner;
    nixlXferReqH *inner = nullptr;
    std::unique_ptr<symmetricRequest> symmetric;
    std::unique_ptr<storageRequest> storage;
    nixl_status_t status = NIXL_ERR_NOT_POSTED;
    bool posted = false;
};

class nixlOperationsAgentData {
public:
    explicit nixlOperationsAgentData(const nixlOperationsAgentConfig &cfg)
        : agent(configuredAgent(cfg)),
          codecs_(readCodecs(agent, cfg)),
          name_(localName(agent)),
          device_(currentDevice()),
          hostPayload_(agent,
                       DRAM_SEG,
                       payload_bytes,
                       0,
                       allocateHost(payload_bytes,
                                    std::max(host_alignment, payloadAlignment(codecs_, DRAM_SEG)))),
          gpuPayloadAlignment_(payloadAlignment(codecs_, VRAM_SEG)),
          gpuPayload_(agent,
                      VRAM_SEG,
                      payload_bytes,
                      device_,
                      allocateDevice(payload_bytes + gpuPayloadAlignment_ - 1),
                      gpuPayloadAlignment_),
          storageHeaders_(agent,
                          DRAM_SEG,
                          storage_header_slots * storage_header_slot_bytes,
                          0,
                          allocateHost(storage_header_slots * storage_header_slot_bytes)),
          symmetric_(agent,
                     codecs_,
                     name_,
                     hostPayload_.descriptor(),
                     gpuPayload_.descriptor(),
                     storageHeaders_.descriptor()),
          storage_(agent,
                   codecs_,
                   name_,
                   hostPayload_.descriptor(),
                   gpuPayload_.descriptor(),
                   storageHeaders_.descriptor()) {
        for (const auto &[type, codec] : codecs_) {
            for (const registeredRegion *pool : {&hostPayload_, &gpuPayload_}) {
                if (std::ranges::find(codec.mems, pool->memType()) != codec.mems.end()) {
                    pool->checkCodec(type, codec.handle);
                }
            }
        }

        checkStatus(agent.registerNotifCallback(
                        operations_prefix,
                        [this](std::string_view sender, std::string_view message) {
                            const std::lock_guard lock(queueMutex_);
                            notifications_.emplace_back(sender, message);
                            queueChanged_.notify_one();
                            return true;
                        },
                        registration_),
                    "Register operations notification callback for " + name_);
        if (cfg.useProgThread) {
            startProgress();
        }
    }

    ~nixlOperationsAgentData() {
        registration_.reset();
        if (progressThread_.joinable()) {
            progressThread_.request_stop();
            progressThread_.join();
        }
    }

    template<typename Descs>
    nixl_status_t
    prepare(const std::string &agent_name, const Descs &descs, nixlOperationsDlistH *&out) const {
        out = nullptr;
        if (descs.isEmpty()) {
            return NIXL_ERR_INVALID_PARAM;
        }
        auto list = std::make_unique<nixlOperationsDlistH>(*this, agent_name, descs);
        const auto status =
            agent.prepXferDlist(agent_name, std::get<Descs>(list->descriptors), list->inner);
        if (status == NIXL_SUCCESS) {
            out = list.release();
        }
        return status;
    }

    nixl_status_t
    prepareSymmetric(nixl_xfer_op_t operation,
                     const nixl_xfer_dlist_t &local,
                     const nixl_xfer_dlist_t &remote,
                     const std::string &peer,
                     const nixl_operations_opt_args_t &params,
                     nixlOperationsXferReqH &request) const {
        auto symmetric = std::make_unique<symmetricRequest>();
        const auto status = symmetric_.prepare(operation, local, remote, peer, params, *symmetric);
        if (status == NIXL_SUCCESS) {
            request.symmetric = std::move(symmetric);
        }
        return status;
    }

    nixl_status_t
    prepareStorage(nixl_xfer_op_t operation,
                   const nixl_xfer_dlist_t &local,
                   const nixl_xfer_dlist_t &remote,
                   const std::string &peer,
                   const opElement &codec,
                   const nixl_operations_opt_args_t &params,
                   nixlOperationsXferReqH &request) const {
        auto storage = std::make_unique<storageRequest>();
        const auto status =
            storage_.prepare(operation, local, remote, peer, codec, params, *storage);
        if (status == NIXL_SUCCESS) {
            request.storage = std::move(storage);
        }
        return status;
    }

    nixl_status_t
    post(nixlOperationsXferReqH &request, const std::optional<nixl_blob_t> &notif) {
        const std::lock_guard lock(requestMutex_);
        if (request.posted) {
            return NIXL_ERR_REPOST_ACTIVE;
        }

        // Reserve the tracking entry before handing work to the backend.
        activeRequests_.push_back(&request);
        request.posted = true;
        try {
            if (request.symmetric) {
                request.status = symmetric_.start(*request.symmetric, notif);
            } else if (request.storage) {
                request.status = storage_.start(*request.storage, notif);
            } else {
                nixl_opt_args_t opts;
                opts.notif = notif;
                request.status = agent.postXferReq(request.inner, notif ? &opts : nullptr);
            }
        }
        catch (...) {
            activeRequests_.pop_back();
            throw;
        }
        if (request.status != NIXL_IN_PROG) {
            activeRequests_.pop_back();
        } else if (progressThread_.joinable()) {
            const std::lock_guard queue_lock(queueMutex_);
            requestsPosted_ = true;
            queueChanged_.notify_one();
        }
        return request.status;
    }

    [[nodiscard]] nixl_status_t
    getStatus(const nixlOperationsXferReqH &request) {
        progressOnCaller();
        const std::lock_guard lock(requestMutex_);
        return request.status;
    }

    [[nodiscard]] nixl_status_t
    getTelemetry(const nixlOperationsXferReqH &request, nixl_xfer_telem_t &telemetry) const {
        const std::lock_guard lock(requestMutex_);
        if (request.inner) {
            return agent.getXferTelemetry(request.inner, telemetry);
        }
        const bool capture = request.symmetric ? request.symmetric->capture :
                                                 request.storage->codec.captureTelemetry;
        if (!capture) {
            return NIXL_ERR_NO_TELEMETRY;
        }
        if (request.status != NIXL_SUCCESS) {
            return request.status;
        }
        telemetry = request.symmetric ? request.symmetric->telemetry : request.storage->telemetry;
        return NIXL_SUCCESS;
    }

    nixl_status_t
    release(nixlOperationsXferReqH &request) const {
        const std::lock_guard lock(requestMutex_);
        if (request.status == NIXL_IN_PROG) {
            return NIXL_ERR_REPOST_ACTIVE;
        }
        return request.inner ? agent.releaseXferReq(request.inner) : NIXL_SUCCESS;
    }

    void
    progressOnCaller() {
        if (!progressThread_.joinable()) {
            progressRequests();
        }
    }

    nixlAgent &agent;

private:
    bool
    progressRequests(bool *local_work = nullptr) {
        const std::lock_guard lock(requestMutex_);
        decltype(notifications_) messages;
        {
            const std::lock_guard queue_lock(queueMutex_);
            messages.swap(notifications_);
        }
        for (const auto &[sender, message] : messages) {
            symmetric_.receive(sender, message);
        }
        const bool peer_busy = symmetric_.progressPeers(local_work);
        std::erase_if(activeRequests_, [this, local_work](auto *request) {
            if (request->symmetric) {
                request->status = symmetric_.progress(*request->symmetric, local_work);
            } else if (request->storage) {
                request->status = storage_.progress(*request->storage);
            } else {
                request->status = agent.getXferStatus(request->inner);
            }
            return request->status != NIXL_IN_PROG;
        });
        return peer_busy || !activeRequests_.empty();
    }

    void
    startProgress() {
        std::promise<cudaError_t> device_result;
        auto ready = device_result.get_future();
        progressThread_ =
            std::jthread([this, result = std::move(device_result)](std::stop_token stop) mutable {
                const auto status = cudaSetDevice(device_);
                result.set_value(status);
                if (status == cudaSuccess) {
                    progressLoop(stop);
                }
            });
        checkCuda(ready.get(), "Select operations progress thread CUDA device");
    }

    void
    progressLoop(std::stop_token stop) {
        using namespace std::chrono_literals;
        const auto has_work = [this] { return requestsPosted_ || !notifications_.empty(); };
        bool active = false;
        bool local_work = false;
        while (!stop.stop_requested()) {
            {
                std::unique_lock lock(queueMutex_);
                if (active && local_work) {
                    const auto deadline = std::chrono::steady_clock::now() + 5us;
                    while (!stop.stop_requested() && !has_work()) {
                        lock.unlock();
                        const bool expired = std::chrono::steady_clock::now() >= deadline;
                        lock.lock();
                        if (expired) {
                            break;
                        }
                    }
                } else if (active) {
                    queueChanged_.wait_for(lock, stop, 100us, has_work);
                } else {
                    queueChanged_.wait(lock, stop, has_work);
                }
                requestsPosted_ = false;
            }
            if (!stop.stop_requested()) {
                local_work = false;
                active = progressRequests(&local_work);
            }
        }
    }

    const codec_map_t codecs_;
    const std::string name_;
    const int device_;
    const registeredRegion hostPayload_;
    const size_t gpuPayloadAlignment_;
    const registeredRegion gpuPayload_;
    const registeredRegion storageHeaders_;
    symmetricRuntime symmetric_;
    storageRuntime storage_;

    mutable std::mutex requestMutex_;
    std::vector<nixlOperationsXferReqH *> activeRequests_;

    // UCX progress can invoke the callback while a request is locked.
    std::mutex queueMutex_;
    std::condition_variable_any queueChanged_;
    std::deque<std::pair<std::string, std::string>> notifications_;
    bool requestsPosted_ = false;
    std::jthread progressThread_;
    nixlNotifRegistration registration_;
};

nixlOperationsAgent::nixlOperationsAgent(const nixlOperationsAgentConfig &cfg)
    : data_(std::make_unique<nixlOperationsAgentData>(cfg)) {}

nixlOperationsAgent::~nixlOperationsAgent() = default;

nixl_status_t
nixlOperationsAgent::prepXferDlist(const std::string &agent_name,
                                   const nixl_xfer_dlist_t &descs,
                                   nixlOperationsDlistH *&dlist_hndl) const {
    return data_->prepare(agent_name, descs, dlist_hndl);
}

nixl_status_t
nixlOperationsAgent::prepXferDlist(const nixl_xfer_dlist_t &descs,
                                   nixlOperationsDlistH *&dlist_hndl) const {
    return prepXferDlist(NIXL_INIT_AGENT, descs, dlist_hndl);
}

nixl_status_t
nixlOperationsAgent::prepXferDlist(const std::string &agent_name,
                                   const nixl_stride_dlist_t &descs,
                                   nixlOperationsDlistH *&dlist_hndl) const {
    return data_->prepare(agent_name, descs, dlist_hndl);
}

nixl_status_t
nixlOperationsAgent::prepXferDlist(const nixl_stride_dlist_t &descs,
                                   nixlOperationsDlistH *&dlist_hndl) const {
    return prepXferDlist(NIXL_INIT_AGENT, descs, dlist_hndl);
}

nixl_status_t
nixlOperationsAgent::releasedDlistH(nixlOperationsDlistH *dlist_hndl) const {
    if (!dlist_hndl) {
        return NIXL_SUCCESS;
    }
    if (&dlist_hndl->owner != data_.get()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto status = data_->agent.releasedDlistH(dlist_hndl->inner);
    if (status == NIXL_SUCCESS) {
        delete dlist_hndl;
    }
    return status;
}

nixl_status_t
nixlOperationsAgent::makeXferReq(const nixl_xfer_op_t &operation,
                                 const nixlOperationsDlistH *local_side,
                                 std::span<const int> local_indices,
                                 const nixlOperationsDlistH *remote_side,
                                 std::span<const int> remote_indices,
                                 nixlOperationsXferReqH *&req_hndl,
                                 const nixl_operations_opt_args_t *extra_params) const {
    req_hndl = nullptr;
    if (!validOperation(operation) || !local_side || !remote_side ||
        &local_side->owner != data_.get() || &remote_side->owner != data_.get() ||
        local_side->agentName != NIXL_INIT_AGENT || remote_side->agentName == NIXL_INIT_AGENT) {
        return NIXL_ERR_INVALID_PARAM;
    }
    nixl_opt_args_t opts;
    const auto validation = plainOptions(extra_params, opts);
    const bool plain = validation == NIXL_SUCCESS;
    const auto *storage = storageCodec(operation, extra_params);
    if (!plain && !storage && !symmetricOperations(*extra_params)) {
        return validation;
    }

    auto request = std::make_unique<nixlOperationsXferReqH>(*data_);
    nixl_status_t status;
    if (plain) {
        if (extra_params) {
            opts.skipDescMerge = std::get<op_xfer_t>(extra_params->ops.front().op).skipDescMerge;
        }
        status = data_->agent.makeXferReq(operation,
                                          *local_side->inner,
                                          local_indices,
                                          *remote_side->inner,
                                          remote_indices,
                                          request->inner,
                                          &opts);
    } else {
        const auto local = selectDescriptors(*local_side, local_indices);
        const auto remote = selectDescriptors(*remote_side, remote_indices);
        if (storage) {
            // Native header and payload requests validate their equal-sized subranges.
            status = data_->prepareStorage(operation,
                                           local,
                                           remote,
                                           remote_side->agentName,
                                           *storage,
                                           *extra_params,
                                           *request);
        } else {
            status = data_->prepareSymmetric(
                operation, local, remote, remote_side->agentName, *extra_params, *request);
        }
        if (!storage && status == NIXL_SUCCESS && operation == NIXL_WRITE) {
            // Use the original lists to validate metadata and transport coverage for a raw send.
            opts.customParam = extra_params->customParam;
            nixlXferReqH *check = nullptr;
            status = data_->agent.makeXferReq(operation,
                                              *local_side->inner,
                                              local_indices,
                                              *remote_side->inner,
                                              remote_indices,
                                              check,
                                              &opts);
            if (status == NIXL_SUCCESS) {
                status = data_->agent.releaseXferReq(check);
            }
        }
    }
    if (status == NIXL_SUCCESS) {
        req_hndl = request.release();
    }
    return status;
}

nixl_status_t
nixlOperationsAgent::createXferReq(const nixl_xfer_op_t &operation,
                                   const nixl_xfer_dlist_t &local_descs,
                                   const nixl_xfer_dlist_t &remote_descs,
                                   const std::string &remote_agent,
                                   nixlOperationsXferReqH *&req_hndl,
                                   const nixl_operations_opt_args_t *extra_params) const {
    req_hndl = nullptr;
    if (!validOperation(operation) || local_descs.isEmpty() || remote_descs.isEmpty()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    nixl_opt_args_t opts;
    const auto validation = plainOptions(extra_params, opts);
    const bool plain = validation == NIXL_SUCCESS;
    const auto *storage = storageCodec(operation, extra_params);
    if (!plain && !storage && !symmetricOperations(*extra_params)) {
        return validation;
    }
    auto request = std::make_unique<nixlOperationsXferReqH>(*data_);
    nixl_status_t status;
    if (plain) {
        status = data_->agent.createXferReq(
            operation, local_descs, remote_descs, remote_agent, request->inner, &opts);
    } else if (storage) {
        status = data_->prepareStorage(
            operation, local_descs, remote_descs, remote_agent, *storage, *extra_params, *request);
    } else {
        status = data_->prepareSymmetric(
            operation, local_descs, remote_descs, remote_agent, *extra_params, *request);
    }
    if (status == NIXL_SUCCESS) {
        req_hndl = request.release();
    }
    return status;
}

nixl_status_t
nixlOperationsAgent::postXferReq(nixlOperationsXferReqH *req_hndl,
                                 const std::optional<nixl_blob_t> &notif) const {
    if (!req_hndl || &req_hndl->owner != data_.get()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return data_->post(*req_hndl, notif);
}

nixl_status_t
nixlOperationsAgent::getXferStatus(nixlOperationsXferReqH *req_hndl) const {
    if (!req_hndl || &req_hndl->owner != data_.get()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return data_->getStatus(*req_hndl);
}

nixl_status_t
nixlOperationsAgent::getXferTelemetry(const nixlOperationsXferReqH *req_hndl,
                                      nixl_xfer_telem_t &telemetry) const {
    if (!req_hndl || &req_hndl->owner != data_.get()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    return data_->getTelemetry(*req_hndl, telemetry);
}

nixl_status_t
nixlOperationsAgent::releaseXferReq(nixlOperationsXferReqH *req_hndl) const {
    if (!req_hndl || &req_hndl->owner != data_.get()) {
        return NIXL_ERR_INVALID_PARAM;
    }
    const auto status = data_->release(*req_hndl);
    if (status == NIXL_SUCCESS) {
        delete req_hndl;
    }
    return status;
}

nixl_status_t
nixlOperationsAgent::getNotifs(nixl_notifs_t &notif_map, const nixl_opt_args_t *extra_params) {
    const auto status = data_->agent.getNotifs(notif_map, extra_params);
    data_->progressOnCaller();
    return status;
}
