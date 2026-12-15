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

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <thread>
#include <unordered_set>
#include <vector>

#include "index/vector/spfresh/SpfreshEngine.h"

namespace milvus::index::spfresh {
namespace {

// Gaussian blobs: realistic enough for clustering to matter.
std::vector<float>
MakeBlobs(int64_t n,
          int64_t dim,
          int clusters,
          uint64_t seed,
          float spread = 1.0f,
          float offset = 0.0f) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> centers(static_cast<size_t>(clusters) * dim);
    for (auto& c : centers) {
        c = normal(rng) * 10.0f + offset;
    }
    std::uniform_int_distribution<int> pick(0, clusters - 1);
    std::vector<float> data(static_cast<size_t>(n) * dim);
    for (int64_t i = 0; i < n; ++i) {
        const int c = pick(rng);
        for (int64_t j = 0; j < dim; ++j) {
            data[i * dim + j] = centers[c * dim + j] + normal(rng) * spread;
        }
    }
    return data;
}

float
Distance(Metric metric, const float* a, const float* b, int64_t dim) {
    double dot = 0, na = 0, nb = 0, l2 = 0;
    for (int64_t j = 0; j < dim; ++j) {
        dot += a[j] * b[j];
        na += a[j] * a[j];
        nb += b[j] * b[j];
        l2 += (a[j] - b[j]) * (a[j] - b[j]);
    }
    switch (metric) {
        case Metric::L2:
            return static_cast<float>(l2);
        case Metric::IP:
            return static_cast<float>(dot);
        case Metric::COSINE:
            return static_cast<float>(dot / std::sqrt(na * nb));
    }
    return 0;
}

// Exact top-k ids over the vectors that `keep` accepts.
std::vector<int64_t>
BruteForce(Metric metric,
           const std::vector<float>& data,
           int64_t dim,
           const float* q,
           int64_t k,
           const std::function<bool(int64_t)>& keep) {
    const int64_t n = static_cast<int64_t>(data.size()) / dim;
    std::vector<std::pair<float, int64_t>> all;
    for (int64_t i = 0; i < n; ++i) {
        if (!keep(i)) {
            continue;
        }
        float d = Distance(metric, data.data() + i * dim, q, dim);
        all.emplace_back(LargerIsCloser(metric) ? -d : d, i);
    }
    const auto top = std::min<int64_t>(k, static_cast<int64_t>(all.size()));
    std::partial_sort(all.begin(), all.begin() + top, all.end());
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < top; ++i) {
        ids.push_back(all[i].second);
    }
    return ids;
}

double
Recall(
    SpfreshIndex& index,
    Metric metric,
    const std::vector<float>& data,
    const std::vector<float>& queries,
    int64_t dim,
    int64_t k,
    int64_t nprobe,
    const std::function<bool(int64_t)>& keep = [](int64_t) { return true; }) {
    const int64_t nq = static_cast<int64_t>(queries.size()) / dim;
    int64_t hit = 0, total = 0;
    std::vector<int64_t> ids(k);
    std::vector<float> dist(k);
    IdFilter filter = [&](int64_t id) { return !keep(id); };
    for (int64_t i = 0; i < nq; ++i) {
        const float* q = queries.data() + i * dim;
        index.Search(q, k, nprobe, &filter, ids.data(), dist.data());
        auto truth = BruteForce(metric, data, dim, q, k, keep);
        std::unordered_set<int64_t> truth_set(truth.begin(), truth.end());
        for (int64_t id : ids) {
            if (id >= 0 && truth_set.count(id)) {
                ++hit;
            }
        }
        total += static_cast<int64_t>(truth.size());
    }
    return total == 0 ? 1.0 : static_cast<double>(hit) / total;
}

Params
SmallParams(int64_t dim, Metric metric, uint32_t rebuild_threads = 0) {
    Params p;
    p.dim = dim;
    p.metric = metric;
    p.posting_size_limit = 64;
    p.merge_threshold = 4;
    p.replica_count = 4;
    p.reassign_range = 16;
    p.default_nprobe = 16;
    p.rebuild_threads = rebuild_threads;
    p.build_threads = 2;
    return p;
}

TEST(SpfreshParams, ValidateRejectsBadValues) {
    Params ok = SmallParams(8, Metric::L2);
    EXPECT_NO_THROW(ok.Validate());

    auto expect_bad = [&](auto mutate) {
        Params p = ok;
        mutate(p);
        EXPECT_THROW(p.Validate(), std::invalid_argument);
    };
    expect_bad([](Params& p) { p.dim = 0; });
    expect_bad([](Params& p) { p.posting_size_limit = 2; });
    expect_bad([](Params& p) { p.merge_threshold = p.posting_size_limit; });
    expect_bad([](Params& p) { p.replica_count = 0; });
    expect_bad([](Params& p) { p.rng_factor = 0.0f; });
    expect_bad([](Params& p) { p.rng_factor = std::nanf(""); });
    expect_bad([](Params& p) { p.default_nprobe = 0; });
    expect_bad([](Params& p) { p.split_balance = 0.5f; });
    expect_bad([](Params& p) { p.split_balance = 1.0f; });
    expect_bad([](Params& p) { p.kmeans_sample = 1; });
    expect_bad([](Params& p) { p.reassign_range = 5000; });
}

TEST(SpfreshParams, ParseMetric) {
    EXPECT_EQ(ParseMetric("l2"), Metric::L2);
    EXPECT_EQ(ParseMetric("IP"), Metric::IP);
    EXPECT_EQ(ParseMetric("Cosine"), Metric::COSINE);
    EXPECT_FALSE(ParseMetric("HAMMING").has_value());
    EXPECT_STREQ(MetricName(Metric::COSINE), "COSINE");
}

class SpfreshMetricTest : public ::testing::TestWithParam<Metric> {};

TEST_P(SpfreshMetricTest, BuildAndSearchMatchesBruteForce) {
    const Metric metric = GetParam();
    const int64_t dim = 32, n = 6000;
    auto data = MakeBlobs(n, dim, 40, 1);
    auto queries = MakeBlobs(100, dim, 40, 1, 1.5f);

    SpfreshIndex index(SmallParams(dim, metric));
    index.Build(data.data(), n);
    EXPECT_EQ(index.Count(), n);
    EXPECT_EQ(index.CheckInvariants(true), "");

    const auto stats = index.GetStats();
    EXPECT_GT(stats.postings, n / 64);
    EXPECT_LE(stats.max_posting_size, 64);

    EXPECT_GE(Recall(index, metric, data, queries, dim, 10, 16), 0.9);
    // Probing every posting is exhaustive.
    EXPECT_GE(Recall(index, metric, data, queries, dim, 10, 1 << 20), 0.999);
}

TEST_P(SpfreshMetricTest, DistancesFollowMetric) {
    const Metric metric = GetParam();
    const int64_t dim = 16, n = 2000;
    auto data = MakeBlobs(n, dim, 10, 2);
    SpfreshIndex index(SmallParams(dim, metric));
    index.Build(data.data(), n);

    const float* q = data.data() + 7 * dim;
    std::vector<int64_t> ids(10);
    std::vector<float> dist(10);
    index.Search(q, 10, 1 << 20, nullptr, ids.data(), dist.data());
    for (int i = 0; i < 10; ++i) {
        ASSERT_GE(ids[i], 0);
        EXPECT_NEAR(dist[i],
                    Distance(metric, data.data() + ids[i] * dim, q, dim),
                    1e-3f * std::max(1.0f, std::fabs(dist[i])));
        if (i > 0) {
            if (LargerIsCloser(metric)) {
                EXPECT_GE(dist[i - 1], dist[i]);
            } else {
                EXPECT_LE(dist[i - 1], dist[i]);
            }
        }
    }
    if (metric != Metric::IP) {
        EXPECT_EQ(ids[0], 7);
    }
}

INSTANTIATE_TEST_SUITE_P(Metrics,
                         SpfreshMetricTest,
                         ::testing::Values(Metric::L2,
                                           Metric::IP,
                                           Metric::COSINE));

TEST(SpfreshEngine, EmptyIndexReturnsNoResults) {
    SpfreshIndex index(SmallParams(4, Metric::L2));
    std::vector<float> q(4, 1.0f);
    std::vector<int64_t> ids(3);
    std::vector<float> dist(3);
    index.Search(q.data(), 3, 0, nullptr, ids.data(), dist.data());
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(ids[i], -1);
        EXPECT_EQ(dist[i], std::numeric_limits<float>::max());
    }
    EXPECT_TRUE(
        index.RangeSearch(q.data(), 10.0f, std::nullopt, 0, nullptr).empty());
    EXPECT_EQ(index.CheckInvariants(true), "");
}

TEST(SpfreshEngine, GrowsFromEmptyHead) {
    // The growing-segment path: no training data, vectors arrive in batches.
    const int64_t dim = 24, n = 5000;
    auto data = MakeBlobs(n, dim, 30, 3);
    auto queries = MakeBlobs(80, dim, 30, 3, 1.5f);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Train(nullptr, 0);
    for (int64_t start = 0; start < n; start += 250) {
        EXPECT_EQ(index.Add(data.data() + start * dim, 250), start);
    }
    index.WaitForRebuild();
    EXPECT_EQ(index.CheckInvariants(true), "");
    const auto stats = index.GetStats();
    EXPECT_GT(stats.splits, 0);
    EXPECT_GE(stats.postings, n / 64);
    EXPECT_GE(Recall(index, Metric::L2, data, queries, dim, 10, 16), 0.9);
}

TEST(SpfreshEngine, AddWithoutTrainWorks) {
    const int64_t dim = 8;
    auto data = MakeBlobs(500, dim, 5, 4);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Add(data.data(), 500);
    index.WaitForRebuild();
    EXPECT_EQ(index.CheckInvariants(true), "");
    EXPECT_THROW(index.Train(data.data(), 10), SpfreshError);
}

TEST(SpfreshEngine, IncrementalDriftTriggersSplitsAndReassignment) {
    // Build on one distribution, then insert a shifted one: LIRE must split
    // the overloaded postings and move vectors to the new centroids.
    const int64_t dim = 16;
    auto base = MakeBlobs(2000, dim, 10, 5);
    auto drift = MakeBlobs(8000, dim, 25, 6, 1.0f, 3.0f);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(base.data(), 2000);
    const auto before = index.GetStats();
    for (int64_t start = 0; start < 8000; start += 500) {
        index.Add(drift.data() + start * dim, 500);
    }
    index.WaitForRebuild();
    const auto after = index.GetStats();
    EXPECT_GT(after.splits, before.splits);
    EXPECT_GT(after.reassigned, 0);
    EXPECT_LE(after.max_posting_size,
              64 + 64);  // live entries are checked below
    EXPECT_EQ(index.CheckInvariants(true), "");

    std::vector<float> all(base);
    all.insert(all.end(), drift.begin(), drift.end());
    auto queries = MakeBlobs(100, dim, 25, 6, 1.5f, 3.0f);
    EXPECT_GE(Recall(index, Metric::L2, all, queries, dim, 10, 16), 0.9);
}

TEST(SpfreshEngine, DeletedVectorsAreNeverReturned) {
    const int64_t dim = 16, n = 4000;
    auto data = MakeBlobs(n, dim, 20, 7);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(data.data(), n);

    for (int64_t id = 0; id < n; id += 3) {
        EXPECT_TRUE(index.Delete(id));
    }
    EXPECT_FALSE(index.Delete(0));   // already deleted
    EXPECT_FALSE(index.Delete(-1));  // unknown
    EXPECT_FALSE(index.Delete(n));   // unknown
    EXPECT_TRUE(index.IsDeleted(3));
    EXPECT_FALSE(index.IsDeleted(4));

    auto keep = [](int64_t id) { return id % 3 != 0; };
    std::vector<int64_t> ids(20);
    std::vector<float> dist(20);
    for (int64_t i = 0; i < n; i += 97) {
        index.Search(data.data() + i * dim,
                     20,
                     1 << 20,
                     nullptr,
                     ids.data(),
                     dist.data());
        for (int64_t id : ids) {
            EXPECT_TRUE(id < 0 || keep(id)) << id;
        }
    }
    auto queries = MakeBlobs(80, dim, 20, 7, 1.5f);
    EXPECT_GE(Recall(index, Metric::L2, data, queries, dim, 10, 16, keep), 0.9);

    const auto before = index.GetStats();
    index.Compact();
    const auto after = index.GetStats();
    EXPECT_GT(after.garbage_collected, before.garbage_collected);
    EXPECT_LT(after.posting_entries, before.posting_entries);
    EXPECT_EQ(index.CheckInvariants(true), "");
    EXPECT_GE(Recall(index, Metric::L2, data, queries, dim, 10, 16, keep), 0.9);
}

TEST(SpfreshEngine, MassDeleteMergesSmallPostings) {
    const int64_t dim = 8, n = 3000;
    auto data = MakeBlobs(n, dim, 10, 8);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(data.data(), n);
    const auto before = index.GetStats();
    // Keep one vector in fifty: most postings drop under the merge threshold.
    for (int64_t id = 0; id < n; ++id) {
        if (id % 50 != 0) {
            index.Delete(id);
        }
    }
    index.Compact();
    const auto after = index.GetStats();
    EXPECT_GT(after.merges, 0);
    EXPECT_LT(after.postings, before.postings);
    EXPECT_EQ(index.CheckInvariants(true), "");
    // Every survivor is still found.
    std::vector<int64_t> ids(1);
    std::vector<float> dist(1);
    for (int64_t id = 0; id < n; id += 50) {
        index.Search(data.data() + id * dim,
                     1,
                     1 << 20,
                     nullptr,
                     ids.data(),
                     dist.data());
        EXPECT_EQ(dist[0], 0.0f) << id;
    }
}

TEST(SpfreshEngine, FilterExcludesIds) {
    const int64_t dim = 16, n = 3000;
    auto data = MakeBlobs(n, dim, 15, 9);
    SpfreshIndex index(SmallParams(dim, Metric::COSINE));
    index.Build(data.data(), n);
    auto keep = [](int64_t id) { return id % 10 == 0; };  // 90% filtered out
    IdFilter filter = [&](int64_t id) { return !keep(id); };
    std::vector<int64_t> ids(10);
    std::vector<float> dist(10);
    index.Search(data.data(), 10, 1 << 20, &filter, ids.data(), dist.data());
    for (int64_t id : ids) {
        ASSERT_GE(id, 0);
        EXPECT_TRUE(keep(id));
    }
    auto queries = MakeBlobs(50, dim, 15, 9, 1.5f);
    EXPECT_GE(Recall(index, Metric::COSINE, data, queries, dim, 10, 32, keep),
              0.85);
}

TEST(SpfreshEngine, FilterKeepsProbingUntilKPass) {
    const int64_t dim = 16, n = 20000, k = 10;
    auto data = MakeBlobs(n, dim, 40, 21);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(data.data(), n);
    const float* q = data.data() + 5 * dim;
    // Only vectors far from the query pass, so the nearest postings hold
    // none of them. 5% pass in total, too many for the direct scan.
    std::vector<std::pair<float, int64_t>> by_dist;
    for (int64_t i = 0; i < n; ++i) {
        by_dist.emplace_back(
            Distance(Metric::L2, data.data() + i * dim, q, dim), i);
    }
    std::sort(by_dist.begin(), by_dist.end());
    std::vector<bool> pass(n, false);
    for (int64_t i = n / 2; i < n; i += 10) {
        pass[by_dist[i].second] = true;
    }
    auto keep = [&](int64_t id) { return static_cast<bool>(pass[id]); };
    IdFilter filter = [&](int64_t id) { return !keep(id); };
    std::vector<int64_t> ids(k);
    std::vector<float> dist(k);
    index.Search(q, k, 1, &filter, ids.data(), dist.data());
    auto truth = BruteForce(Metric::L2, data, dim, q, k, keep);
    std::unordered_set<int64_t> truth_set(truth.begin(), truth.end());
    int64_t hit = 0;
    for (int64_t id : ids) {
        ASSERT_GE(id, 0) << "result list was not filled";
        EXPECT_TRUE(keep(id));
        hit += truth_set.count(id);
    }
    EXPECT_GE(hit, 7);

    // Deletes that empty the probed postings are handled the same way.
    for (int64_t i = 0; i < n / 2; ++i) {
        index.Delete(by_dist[i].second);
    }
    index.Search(q, k, 1, nullptr, ids.data(), dist.data());
    for (int64_t id : ids) {
        ASSERT_GE(id, 0) << "result list was not filled after deletes";
        EXPECT_FALSE(index.IsDeleted(id));
    }
}

TEST(SpfreshEngine, VerySelectiveFilterIsExact) {
    const int64_t dim = 16, n = 20000, k = 10;
    auto data = MakeBlobs(n, dim, 40, 22);
    for (Metric metric : {Metric::L2, Metric::IP, Metric::COSINE}) {
        SpfreshIndex index(SmallParams(dim, metric));
        index.Build(data.data(), n);
        // 0.1% pass, spread over every cluster.
        auto keep = [](int64_t id) { return id % 1000 == 7; };
        index.Delete(1007);
        auto keep_live = [&](int64_t id) { return keep(id) && id != 1007; };
        IdFilter filter = [&](int64_t id) { return !keep(id); };
        auto queries = MakeBlobs(20, dim, 40, 22, 1.5f);
        std::vector<int64_t> ids(k);
        std::vector<float> dist(k);
        for (int64_t i = 0; i < 20; ++i) {
            const float* q = queries.data() + i * dim;
            index.Search(q, k, 4, &filter, ids.data(), dist.data());
            auto truth = BruteForce(metric, data, dim, q, k, keep_live);
            ASSERT_EQ(truth.size(), static_cast<size_t>(k));
            EXPECT_EQ(std::vector<int64_t>(ids.begin(), ids.end()), truth)
                << "query " << i;
        }
        // Range search over the same filter returns every passing vector in
        // range, not only those in the probed postings.
        const float* q = queries.data();
        std::vector<float> all;
        for (int64_t i = 0; i < n; ++i) {
            if (keep_live(i)) {
                all.push_back(Distance(metric, data.data() + i * dim, q, dim));
            }
        }
        std::sort(all.begin(), all.end());
        const bool larger = LargerIsCloser(metric);
        const float radius = larger ? all[all.size() - 6] : all[5];
        size_t expected = 0;
        for (float d : all) {
            expected += larger ? (d > radius) : (d < radius);
        }
        auto hits = index.RangeSearch(q, radius, std::nullopt, 4, &filter);
        EXPECT_EQ(hits.size(), expected);
        for (const auto& h : hits) {
            EXPECT_TRUE(keep_live(h.id));
        }
    }
}

TEST(SpfreshEngine, RangeSearchRespectsBounds) {
    const int64_t dim = 16, n = 3000;
    auto data = MakeBlobs(n, dim, 15, 10);
    for (Metric metric : {Metric::L2, Metric::IP}) {
        SpfreshIndex index(SmallParams(dim, metric));
        index.Build(data.data(), n);
        const float* q = data.data() + 11 * dim;
        // Pick bounds from the exact distance distribution.
        std::vector<float> all;
        for (int64_t i = 0; i < n; ++i) {
            all.push_back(Distance(metric, data.data() + i * dim, q, dim));
        }
        std::sort(all.begin(), all.end());
        float radius, range_filter;
        if (metric == Metric::L2) {
            radius = all[60];
            range_filter = all[5];
        } else {
            radius = all[n - 60];
            range_filter = all[n - 5];
        }
        auto hits =
            index.RangeSearch(q, radius, range_filter, 1 << 20, nullptr);
        auto unbounded =
            index.RangeSearch(q, radius, std::nullopt, 1 << 20, nullptr);
        EXPECT_GT(hits.size(), 40u);
        EXPECT_GT(unbounded.size(), hits.size());
        for (const auto& h : hits) {
            if (metric == Metric::L2) {
                EXPECT_LT(h.distance, radius);
                EXPECT_GE(h.distance, range_filter);
            } else {
                EXPECT_GT(h.distance, radius);
                EXPECT_LE(h.distance, range_filter);
            }
        }
        std::set<int64_t> unique;
        for (const auto& h : unbounded) {
            EXPECT_TRUE(unique.insert(h.id).second) << "duplicate id " << h.id;
        }
    }
}

TEST(SpfreshEngine, GetVectorReturnsRawData) {
    const int64_t dim = 12;
    auto data = MakeBlobs(300, dim, 4, 11);
    SpfreshIndex index(SmallParams(dim, Metric::COSINE));
    index.Build(data.data(), 300);
    std::vector<float> out(dim);
    index.GetVector(123, out.data());
    for (int64_t j = 0; j < dim; ++j) {
        EXPECT_EQ(out[j], data[123 * dim + j]);
    }
    EXPECT_THROW(index.GetVector(300, out.data()), std::out_of_range);
}

TEST(SpfreshEngine, DuplicateVectorsStillSplit) {
    const int64_t dim = 4, n = 1000;
    std::vector<float> data(n * dim, 1.0f);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(data.data(), n);
    EXPECT_EQ(index.CheckInvariants(true), "");
    std::vector<int64_t> ids(5);
    std::vector<float> dist(5);
    index.Search(data.data(), 5, 0, nullptr, ids.data(), dist.data());
    for (int i = 0; i < 5; ++i) {
        EXPECT_GE(ids[i], 0);
        EXPECT_EQ(dist[i], 0.0f);
    }
}

TEST(SpfreshEngine, KLargerThanCount) {
    const int64_t dim = 4;
    auto data = MakeBlobs(5, dim, 1, 12);
    SpfreshIndex index(SmallParams(dim, Metric::L2));
    index.Build(data.data(), 5);
    std::vector<int64_t> ids(10);
    std::vector<float> dist(10);
    index.Search(data.data(), 10, 100, nullptr, ids.data(), dist.data());
    std::set<int64_t> got;
    for (int i = 0; i < 5; ++i) {
        got.insert(ids[i]);
    }
    EXPECT_EQ(got, (std::set<int64_t>{0, 1, 2, 3, 4}));
    for (int i = 5; i < 10; ++i) {
        EXPECT_EQ(ids[i], -1);
    }
}

TEST(SpfreshEngine, SerializeRoundTrip) {
    const int64_t dim = 16, n = 3000;
    auto data = MakeBlobs(n, dim, 15, 13);
    Params p = SmallParams(dim, Metric::IP);
    SpfreshIndex index(p);
    index.Build(data.data(), n);
    for (int64_t id = 0; id < n; id += 7) {
        index.Delete(id);
    }
    auto blob = index.Serialize();
    auto loaded = SpfreshIndex::Deserialize(blob.data(), blob.size(), p);
    EXPECT_EQ(loaded->Count(), n);
    EXPECT_EQ(loaded->Dim(), dim);
    EXPECT_EQ(loaded->GetParams().metric, Metric::IP);
    EXPECT_EQ(loaded->CheckInvariants(true), "");
    EXPECT_TRUE(loaded->IsDeleted(14));

    std::vector<int64_t> a(10), b(10);
    std::vector<float> da(10), db(10);
    for (int64_t i = 0; i < n; i += 131) {
        const float* q = data.data() + i * dim;
        index.Search(q, 10, 8, nullptr, a.data(), da.data());
        loaded->Search(q, 10, 8, nullptr, b.data(), db.data());
        EXPECT_EQ(a, b);
        EXPECT_EQ(da, db);
    }

    // The loaded index keeps accepting inserts.
    auto more = MakeBlobs(500, dim, 15, 14);
    EXPECT_EQ(loaded->Add(more.data(), 500), n);
    loaded->WaitForRebuild();
    EXPECT_EQ(loaded->CheckInvariants(true), "");
}

TEST(SpfreshEngine, DeserializeRejectsCorruptData) {
    const int64_t dim = 8;
    auto data = MakeBlobs(400, dim, 4, 15);
    Params p = SmallParams(dim, Metric::L2);
    SpfreshIndex index(p);
    index.Build(data.data(), 400);
    auto blob = index.Serialize();

    EXPECT_THROW(SpfreshIndex::Deserialize(nullptr, 0, p), SpfreshError);
    EXPECT_THROW(SpfreshIndex::Deserialize(blob.data(), 10, p), SpfreshError);
    for (size_t cut : {blob.size() - 1, blob.size() / 2, size_t{20}}) {
        EXPECT_THROW(SpfreshIndex::Deserialize(blob.data(), cut, p),
                     SpfreshError)
            << cut;
    }
    auto flipped = blob;
    flipped[flipped.size() / 3] ^= 0x5a;
    EXPECT_THROW(SpfreshIndex::Deserialize(flipped.data(), flipped.size(), p),
                 SpfreshError);
}

TEST(SpfreshEngine, ConcurrentAddSearchDelete) {
    const int64_t dim = 16, n0 = 2000, per_writer = 3000;
    const int writers = 3;
    auto base = MakeBlobs(n0, dim, 20, 16);
    SpfreshIndex index(SmallParams(dim, Metric::L2, /*rebuild_threads=*/2));
    index.Build(base.data(), n0);

    std::vector<std::vector<float>> batches;
    for (int w = 0; w < writers; ++w) {
        batches.push_back(
            MakeBlobs(per_writer, dim, 20, 100 + w, 1.0f, 2.0f * w));
    }
    std::atomic<bool> done{false};
    std::atomic<int64_t> searches{0};
    std::vector<std::thread> threads;
    for (int w = 0; w < writers; ++w) {
        threads.emplace_back([&, w] {
            for (int64_t s = 0; s < per_writer; s += 100) {
                index.Add(batches[w].data() + s * dim, 100);
            }
        });
    }
    for (int r = 0; r < 3; ++r) {
        threads.emplace_back([&, r] {
            std::vector<int64_t> ids(10);
            std::vector<float> dist(10);
            std::mt19937 rng(r);
            while (!done.load()) {
                const int64_t i = rng() % n0;
                index.Search(base.data() + i * dim,
                             10,
                             8,
                             nullptr,
                             ids.data(),
                             dist.data());
                index.RangeSearch(
                    base.data() + i * dim, 50.0f, std::nullopt, 4, nullptr);
                ++searches;
            }
        });
    }
    threads.emplace_back([&] {
        for (int64_t id = 0; id < n0; id += 5) {
            index.Delete(id);
        }
    });
    for (int i = 0; i < writers; ++i) {
        threads[i].join();
    }
    threads.back().join();
    done = true;
    for (size_t i = writers; i + 1 < threads.size(); ++i) {
        threads[i].join();
    }
    index.WaitForRebuild();
    EXPECT_GT(searches.load(), 0);
    EXPECT_EQ(index.Count(), n0 + writers * per_writer);
    EXPECT_EQ(index.CheckInvariants(true), "");
    EXPECT_EQ(index.GetStats().pending_jobs, 0);

    // Every live vector is still found as its own nearest neighbor.
    std::vector<int64_t> ids(1);
    std::vector<float> dist(1);
    std::vector<float> v(dim);
    int64_t misses = 0, checked = 0;
    for (int64_t id = 1; id < index.Count(); id += 37) {
        if (index.IsDeleted(id)) {
            continue;
        }
        index.GetVector(id, v.data());
        index.Search(v.data(), 1, 8, nullptr, ids.data(), dist.data());
        misses += dist[0] == 0.0f ? 0 : 1;
        ++checked;
    }
    EXPECT_LE(misses, checked / 100);
}

TEST(SpfreshEngine, BackgroundAndInlineRebuildAgreeOnInvariants) {
    const int64_t dim = 8, n = 4000;
    auto data = MakeBlobs(n, dim, 12, 17);
    for (uint32_t threads : {0u, 1u, 4u}) {
        SpfreshIndex index(SmallParams(dim, Metric::L2, threads));
        index.Train(data.data(), 500);
        for (int64_t s = 0; s < n; s += 400) {
            index.Add(data.data() + s * dim, 400);
        }
        index.WaitForRebuild();
        EXPECT_EQ(index.CheckInvariants(true), "") << threads;
        EXPECT_EQ(index.GetStats().pending_jobs, 0) << threads;
    }
}

TEST(SpfreshEngine, ReplicasAreBoundedAndUnique) {
    const int64_t dim = 16, n = 3000;
    auto data = MakeBlobs(n, dim, 15, 18);
    Params p = SmallParams(dim, Metric::L2);
    p.replica_count = 1;
    SpfreshIndex single(p);
    single.Build(data.data(), n);
    // One copy per vector once nothing is stale.
    single.Compact();
    EXPECT_EQ(single.GetStats().posting_entries, n);

    p.replica_count = 4;
    SpfreshIndex replicated(p);
    replicated.Build(data.data(), n);
    replicated.Compact();
    const auto entries = replicated.GetStats().posting_entries;
    EXPECT_GT(entries, n);
    EXPECT_LE(entries, 4 * n);
}

}  // namespace
}  // namespace milvus::index::spfresh
