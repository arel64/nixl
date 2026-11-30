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

#include "nvcomp_frame.h"

#include <gtest/gtest.h>

namespace nixl::nvcomp {

TEST(NvcompFrameSizing, TailReservationAcceptsEquality) {
    constexpr size_t tail_bytes = 32768;
    constexpr size_t stride = 69632;
    constexpr size_t reservation = 32 + 16 + stride;
    EXPECT_EQ(selectTail(reservation, tail_bytes, stride), phase_action::COMPRESS);
    EXPECT_EQ(selectTail(reservation - 1, tail_bytes, stride), phase_action::COPY);
    EXPECT_EQ(selectTail(32 + tail_bytes, tail_bytes, stride), phase_action::COPY);
    EXPECT_FALSE(selectTail(32 + tail_bytes - 1, tail_bytes, stride));
}

TEST(NvcompFrameSizing, FirstReservationIncludesHeaderAndBothTables) {
    constexpr size_t stride = 69632;
    constexpr size_t reservation = 32 + 2 * (16 + stride);
    EXPECT_TRUE(fits(reservation, 0, 2, stride));
    EXPECT_FALSE(fits(reservation - 1, 0, 2, stride));
    EXPECT_FALSE(fits(31, 0, 1, stride));
    EXPECT_FALSE(fits(reservation, 0, std::numeric_limits<size_t>::max(), stride));
    EXPECT_FALSE(fits(reservation, 0, 2, std::numeric_limits<size_t>::max()));
}

TEST(NvcompFrameSizing, WholeChunkSplitAtSmallestValidLength) {
    EXPECT_EQ(phaseOneBytes(64 << 10), 0U);
    EXPECT_EQ(phaseOneBytes((96 << 10) - 16), 0U);
    EXPECT_EQ(phaseOneBytes(96 << 10), 64U << 10);
    EXPECT_EQ(chunkCount(max_plain_bytes), 1048576U);
}

} // namespace nixl::nvcomp
