// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Exercises the SPFRESH index through Knowhere's IndexFactory, the same way
// Milvus builds, searches and loads it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "knowhere/bitsetview.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/dataset.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/version.h"

namespace {

constexpr int64_t kDim = 32;
constexpr int64_t kRows = 4000;
constexpr int64_t kTopK = 10;

std::vector<float>
RandomVectors(int64_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> data(rows * kDim);
    for (auto& x : data) {
        x = dist(rng);
    }
    return data;
}

knowhere::Index<knowhere::IndexNode>
CreateSpfresh() {
    auto created = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(
        "SPFRESH", knowhere::Version::GetCurrentVersion().VersionNumber());
    EXPECT_TRUE(created.has_value());
    return std::move(created.value());
}

knowhere::Json
BuildConfig() {
    return knowhere::Json{{knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                          {knowhere::meta::DIM, kDim},
                          {"posting_size_limit", 64},
                          {"merge_threshold", 4}};
}

knowhere::Json
LoadConfig() {
    return knowhere::Json{{knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                          {knowhere::meta::DIM, kDim}};
}

knowhere::Json
SearchConfig(int nprobe) {
    return knowhere::Json{{knowhere::meta::METRIC_TYPE, knowhere::metric::L2},
                          {knowhere::meta::DIM, kDim},
                          {knowhere::meta::TOPK, kTopK},
                          {knowhere::indexparam::NPROBE, nprobe}};
}

}  // namespace

TEST(SpfreshIndexNode, RegisteredForDenseFloatTypes) {
    auto& factory = knowhere::IndexFactory::Instance();
    EXPECT_TRUE(factory.FeatureCheck("SPFRESH", knowhere::feature::FLOAT32));
    EXPECT_TRUE(factory.FeatureCheck("SPFRESH", knowhere::feature::FP16));
    EXPECT_TRUE(factory.FeatureCheck("SPFRESH", knowhere::feature::BF16));
    EXPECT_FALSE(factory.FeatureCheck("SPFRESH", knowhere::feature::BINARY));
}

TEST(SpfreshIndexNode, BuildSearchAndReload) {
    const auto base = RandomVectors(kRows, 7);
    const auto queries = RandomVectors(5, 8);

    auto index = CreateSpfresh();
    ASSERT_EQ(index.Build(knowhere::GenDataSet(kRows, kDim, base.data()),
                          BuildConfig()),
              knowhere::Status::success);
    EXPECT_EQ(index.Count(), kRows);
    EXPECT_EQ(index.Dim(), kDim);
    EXPECT_EQ(index.Type(), "SPFRESH");

    // Probing every posting is exact: each query's top hit is its brute-force
    // nearest neighbor.
    auto query_set = knowhere::GenDataSet(5, kDim, queries.data());
    auto exact = index.Search(query_set, SearchConfig(65536), nullptr);
    ASSERT_TRUE(exact.has_value());
    for (int64_t q = 0; q < 5; ++q) {
        int64_t best = -1;
        float best_d = std::numeric_limits<float>::max();
        for (int64_t i = 0; i < kRows; ++i) {
            float d = 0;
            for (int64_t j = 0; j < kDim; ++j) {
                const float diff = queries[q * kDim + j] - base[i * kDim + j];
                d += diff * diff;
            }
            if (d < best_d) {
                best_d = d;
                best = i;
            }
        }
        EXPECT_EQ(exact.value()->GetIds()[q * kTopK], best);
    }

    // The bitset hides vectors from the search.
    std::vector<uint8_t> bits((kRows + 7) / 8, 0);
    const int64_t hidden = exact.value()->GetIds()[0];
    bits[hidden / 8] |= static_cast<uint8_t>(1 << (hidden % 8));
    knowhere::BitsetView bitset(bits.data(), kRows);
    auto filtered = index.Search(query_set, SearchConfig(65536), bitset);
    ASSERT_TRUE(filtered.has_value());
    for (int64_t i = 0; i < kTopK; ++i) {
        EXPECT_NE(filtered.value()->GetIds()[i], hidden);
    }

    // Serialize, load into a fresh node, and get the same answers back.
    knowhere::BinarySet binset;
    ASSERT_EQ(index.Serialize(binset), knowhere::Status::success);
    auto loaded = CreateSpfresh();
    ASSERT_EQ(loaded.Deserialize(binset, LoadConfig()),
              knowhere::Status::success);
    EXPECT_EQ(loaded.Count(), kRows);
    auto before = index.Search(query_set, SearchConfig(16), nullptr);
    auto after = loaded.Search(query_set, SearchConfig(16), nullptr);
    ASSERT_TRUE(before.has_value());
    ASSERT_TRUE(after.has_value());
    for (int64_t i = 0; i < 5 * kTopK; ++i) {
        EXPECT_EQ(before.value()->GetIds()[i], after.value()->GetIds()[i]);
    }

    // Raw vectors come back as they were added.
    const int64_t wanted[] = {0, kRows - 1};
    auto vectors =
        loaded.GetVectorByIds(knowhere::GenIdsDataSet(2, wanted), nullptr);
    ASSERT_TRUE(vectors.has_value());
    const auto* got = static_cast<const float*>(vectors.value()->GetTensor());
    EXPECT_TRUE(std::equal(got, got + kDim, base.begin()));
    EXPECT_TRUE(std::equal(
        got + kDim, got + 2 * kDim, base.begin() + (kRows - 1) * kDim));
}

TEST(SpfreshIndexNode, RangeSearchStaysInRange) {
    const auto base = RandomVectors(kRows, 11);
    auto index = CreateSpfresh();
    ASSERT_EQ(index.Build(knowhere::GenDataSet(kRows, kDim, base.data()),
                          BuildConfig()),
              knowhere::Status::success);

    auto config = SearchConfig(65536);
    config[knowhere::meta::RADIUS] = 64.0f;
    config[knowhere::meta::RANGE_FILTER] = 40.0f;
    auto result = index.RangeSearch(
        knowhere::GenDataSet(1, kDim, base.data()), config, nullptr);
    ASSERT_TRUE(result.has_value());
    const auto* lims = result.value()->GetLims();
    const auto* distances = result.value()->GetDistance();
    for (size_t i = lims[0]; i < lims[1]; ++i) {
        EXPECT_GE(distances[i], 40.0f);
        EXPECT_LT(distances[i], 64.0f);
    }
}

TEST(SpfreshIndexNode, RejectsInvalidParams) {
    auto index = CreateSpfresh();
    const auto base = RandomVectors(100, 3);
    auto config = BuildConfig();
    config["merge_threshold"] = 32;  // must be below half of the limit
    EXPECT_NE(index.Build(knowhere::GenDataSet(100, kDim, base.data()), config),
              knowhere::Status::success);

    auto loaded = CreateSpfresh();
    knowhere::BinarySet binset;
    std::shared_ptr<uint8_t[]> junk(new uint8_t[16]());
    binset.Append("SPFRESH", junk, 16);
    EXPECT_EQ(loaded.Deserialize(binset, LoadConfig()),
              knowhere::Status::invalid_binary_set);
}
