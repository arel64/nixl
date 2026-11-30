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
#include "nixl.h"

#include <gtest/gtest.h>

#include <memory>
#include <string_view>
#include <utility>

#ifdef HAVE_UCX_BACKEND
#include "common.h"

#include <chrono>
#include <future>
#include <string>
#include <thread>
#include <vector>
#endif

namespace {

TEST(NotifCallbacks, ValidatesAndReusesPrefixes) {
    nixlAgent receiving("notification-receiver", {});
    nixlAgent other("notification-other", {});
    nixlNotifRegistration first, second;
    const auto consume = [](std::string_view, std::string_view) { return true; };

    EXPECT_EQ(receiving.registerNotifCallback("prefix", {}, first), NIXL_ERR_INVALID_PARAM);
    ASSERT_EQ(receiving.registerNotifCallback("prefix", consume, first), NIXL_SUCCESS);
    EXPECT_EQ(receiving.registerNotifCallback("pre", consume, second), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(receiving.registerNotifCallback("prefix:", consume, second), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(receiving.registerNotifCallback("other", consume, first), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(other.deregisterNotifCallback(first), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(receiving.registerNotifCallback("prefix", consume, second), NIXL_ERR_INVALID_PARAM);
    EXPECT_TRUE(first);
    EXPECT_FALSE(second);

    nixlNotifRegistration moved(std::move(first));
    EXPECT_FALSE(first);
    EXPECT_TRUE(moved);
    ASSERT_EQ(receiving.deregisterNotifCallback(moved), NIXL_SUCCESS);
    EXPECT_EQ(receiving.deregisterNotifCallback(moved), NIXL_SUCCESS);

    ASSERT_EQ(receiving.registerNotifCallback("", consume, first), NIXL_SUCCESS);
    EXPECT_EQ(receiving.registerNotifCallback("", consume, second), NIXL_ERR_INVALID_PARAM);
    EXPECT_EQ(receiving.registerNotifCallback("prefix", consume, second), NIXL_SUCCESS);
}

TEST(NotifCallbacks, TokenCanOutliveItsAgent) {
    nixlNotifRegistration token;
    const auto capture = std::make_shared<int>(1);
    {
        nixlAgent agent("notification-draining", {});
        ASSERT_EQ(agent.registerNotifCallback(
                      "prefix",
                      [capture](std::string_view, std::string_view) { return *capture != 0; },
                      token),
                  NIXL_SUCCESS);
        EXPECT_TRUE(token);
        EXPECT_GT(capture.use_count(), 1);
    }
    EXPECT_FALSE(token);
    EXPECT_EQ(capture.use_count(), 1);

    nixlAgent other("notification-successor", {});
    EXPECT_EQ(other.deregisterNotifCallback(token), NIXL_ERR_INVALID_PARAM);
    ASSERT_EQ(other.registerNotifCallback(
                  "prefix", [](std::string_view, std::string_view) { return true; }, token),
              NIXL_SUCCESS);
    token.reset();
    EXPECT_FALSE(token);
}

#ifdef HAVE_UCX_BACKEND
using namespace std::chrono_literals;

class ucxNotifCallbacksTest : public testing::Test {
private:
    gtest::ScopedEnv env_;
    const gtest::LogIgnoreGuard ibWarning_{
        "IB device\\(s\\) were detected, but accelerated IB support was not found"};
    const gtest::LogIgnoreGuard efaWarning_{
        "Amazon EFA\\(s\\) were detected, but the UCX backend was configured"};
    const gtest::LogIgnoreGuard mockPluginProbe_{
        "Plugin file does not exist: .*/test/gtest/mocks/libplugin_UCX.so"};

protected:
    void
    createPeers(bool receiver_progress_thread) {
        env_.addVar("NIXL_PLUGIN_DIR", std::string(BUILD_DIR) + "/src/plugins/ucx");
        nixlAgentConfig cfg;
        cfg.useProgThread = receiver_progress_thread;
        receiver_ = std::make_unique<nixlAgent>(receiverName, cfg);
        cfg.useProgThread = true;
        sender_ = std::make_unique<nixlAgent>(senderName, cfg);

        nixlBackendH *backend = nullptr;
        ASSERT_EQ(receiver_->createBackend("UCX", {}, backend), NIXL_SUCCESS);
        ASSERT_EQ(sender_->createBackend("UCX", {}, backend), NIXL_SUCCESS);
        nixl_blob_t metadata;
        ASSERT_EQ(receiver_->getLocalMD(metadata), NIXL_SUCCESS);
        std::string loaded_name;
        ASSERT_EQ(sender_->loadRemoteMD(metadata, loaded_name), NIXL_SUCCESS);
        ASSERT_EQ(loaded_name, receiverName);
    }

    std::vector<nixl_blob_t>
    receive(size_t expected_count) {
        nixl_notifs_t pending;
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (pending[senderName].size() < expected_count &&
               std::chrono::steady_clock::now() < deadline) {
            if (receiver_->getNotifs(pending) != NIXL_SUCCESS) {
                ADD_FAILURE() << "UCX notification polling failed";
                break;
            }
            if (pending[senderName].size() < expected_count) {
                std::this_thread::sleep_for(1ms);
            }
        }
        return pending[senderName];
    }

    static constexpr char receiverName[] = "callback-target";
    static constexpr char senderName[] = "callback-source";
    std::unique_ptr<nixlAgent> receiver_, sender_;
};

TEST_F(ucxNotifCallbacksTest, ExistingUcxRoutesCallbacksAndApplicationMessages) {
    ASSERT_NO_FATAL_FAILURE(createPeers(false));
    using namespace std::string_literals;
    const auto binary_message = "prefix:\0payload"s;
    std::vector<std::pair<std::string, std::string>> delivered;
    {
        nixlNotifRegistration token;
        ASSERT_EQ(receiver_->registerNotifCallback(
                      "prefix:",
                      [&](std::string_view sender, std::string_view message) {
                          delivered.emplace_back(sender, message);
                          return message != "prefix:declined";
                      },
                      token),
                  NIXL_SUCCESS);
        ASSERT_EQ(sender_->genNotif(receiverName, binary_message), NIXL_SUCCESS);
        ASSERT_EQ(sender_->genNotif(receiverName, "prefix:declined"), NIXL_SUCCESS);
        ASSERT_EQ(sender_->genNotif(receiverName, "application"), NIXL_SUCCESS);

        using notification_t = std::pair<std::string, std::string>;
        EXPECT_EQ(receive(2), (std::vector<nixl_blob_t>{"prefix:declined", "application"}));
        EXPECT_EQ(delivered,
                  (std::vector<notification_t>{{senderName, binary_message},
                                               {senderName, "prefix:declined"}}));
    }
    ASSERT_EQ(sender_->genNotif(receiverName, "prefix:after-detach"), NIXL_SUCCESS);
    EXPECT_EQ(receive(1), (std::vector<nixl_blob_t>{"prefix:after-detach"}));
}

TEST_F(ucxNotifCallbacksTest, ResetWaitsForUcxDelivery) {
    ASSERT_NO_FATAL_FAILURE(createPeers(true));
    std::promise<void> entered, unblock, resetting;
    auto release = unblock.get_future();
    nixlNotifRegistration token;
    ASSERT_EQ(receiver_->registerNotifCallback(
                  "prefix:",
                  [&](std::string_view sender, std::string_view message) {
                      EXPECT_EQ(sender, senderName);
                      EXPECT_EQ(message, "prefix:held");
                      entered.set_value();
                      release.wait();
                      return true;
                  },
                  token),
              NIXL_SUCCESS);

    const auto sent = sender_->genNotif(receiverName, "prefix:held");
    const auto entered_status = entered.get_future().wait_for(5s);
    auto reset = std::async(std::launch::async, [&] {
        resetting.set_value();
        token.reset();
    });
    resetting.get_future().wait();
    const auto reset_status = reset.wait_for(20ms);
    unblock.set_value();
    reset.get();

    EXPECT_EQ(sent, NIXL_SUCCESS);
    EXPECT_EQ(entered_status, std::future_status::ready);
    EXPECT_EQ(reset_status, std::future_status::timeout);
    EXPECT_FALSE(token);

    ASSERT_EQ(sender_->genNotif(receiverName, "prefix:after-reset"), NIXL_SUCCESS);
    EXPECT_EQ(receive(1), (std::vector<nixl_blob_t>{"prefix:after-reset"}));
}
#endif

} // namespace
