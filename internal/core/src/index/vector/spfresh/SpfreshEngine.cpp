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

#include "index/vector/spfresh/SpfreshEngine.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>

namespace milvus::index::spfresh {

namespace {

// Eight independent accumulators let the compiler vectorize the loops
// without -ffast-math.
inline float
DotProduct(const float* a, const float* b, int64_t d) {
    std::array<float, 8> acc{};
    int64_t i = 0;
    for (; i + 8 <= d; i += 8) {
        for (int j = 0; j < 8; ++j) {
            acc[j] += a[i + j] * b[i + j];
        }
    }
    float sum = 0;
    for (; i < d; ++i) {
        sum += a[i] * b[i];
    }
    for (int j = 0; j < 8; ++j) {
        sum += acc[j];
    }
    return sum;
}

inline float
L2Sqr(const float* a, const float* b, int64_t d) {
    std::array<float, 8> acc{};
    int64_t i = 0;
    for (; i + 8 <= d; i += 8) {
        for (int j = 0; j < 8; ++j) {
            const float diff = a[i + j] - b[i + j];
            acc[j] += diff * diff;
        }
    }
    float sum = 0;
    for (; i < d; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    for (int j = 0; j < 8; ++j) {
        sum += acc[j];
    }
    return sum;
}

inline float
InverseNorm(const float* a, int64_t d) {
    const float norm = std::sqrt(DotProduct(a, a, d));
    return norm > 0 ? 1.0f / norm : 0.0f;
}

void
NormalizeInPlace(float* a, int64_t d) {
    const float inv = InverseNorm(a, d);
    if (inv > 0) {
        for (int64_t i = 0; i < d; ++i) {
            a[i] *= inv;
        }
    }
}

constexpr char kMagic[8] = {'S', 'P', 'F', 'R', 'E', 'S', 'H', '1'};
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kReinsertLocks = 256;

uint64_t
Fnv1a(const uint8_t* data, size_t size) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

class Writer {
 public:
    template <typename T>
    void
    Put(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        PutBytes(&value, sizeof(T));
    }
    void
    PutBytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        buf_.insert(buf_.end(), b, b + n);
    }
    std::vector<uint8_t>&
    Buffer() {
        return buf_;
    }

 private:
    std::vector<uint8_t> buf_;
};

class Reader {
 public:
    Reader(const uint8_t* data, size_t size) : data_(data), size_(size) {
    }
    template <typename T>
    T
    Get() {
        static_assert(std::is_trivially_copyable_v<T>);
        T value;
        GetBytes(&value, sizeof(T));
        return value;
    }
    void
    GetBytes(void* out, size_t n) {
        if (n > size_ - pos_) {
            throw SpfreshError("spfresh: truncated index data");
        }
        std::memcpy(out, data_ + pos_, n);
        pos_ += n;
    }
    size_t
    Remaining() const {
        return size_ - pos_;
    }

 private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_ = 0;
};

std::mutex&
ReinsertLock(int64_t id) {
    static std::array<std::mutex, kReinsertLocks> locks;
    return locks[static_cast<size_t>(id) % kReinsertLocks];
}

}  // namespace

std::optional<Metric>
ParseMetric(const std::string& name) {
    std::string upper(name);
    std::transform(
        upper.begin(), upper.end(), upper.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
    if (upper == "L2") {
        return Metric::L2;
    }
    if (upper == "IP") {
        return Metric::IP;
    }
    if (upper == "COSINE") {
        return Metric::COSINE;
    }
    return std::nullopt;
}

const char*
MetricName(Metric metric) {
    switch (metric) {
        case Metric::L2:
            return "L2";
        case Metric::IP:
            return "IP";
        case Metric::COSINE:
            return "COSINE";
    }
    return "UNKNOWN";
}

void
Params::Validate() const {
    auto fail = [](const std::string& msg) {
        throw std::invalid_argument("spfresh: " + msg);
    };
    if (dim <= 0 || dim > 65536) {
        fail("dim must be in [1, 65536]");
    }
    if (metric != Metric::L2 && metric != Metric::IP &&
        metric != Metric::COSINE) {
        fail("unsupported metric");
    }
    if (posting_size_limit < 4 || posting_size_limit > 65536) {
        fail("posting_size_limit must be in [4, 65536]");
    }
    if (merge_threshold >= posting_size_limit / 2) {
        fail("merge_threshold must be below half of posting_size_limit");
    }
    if (replica_count < 1 || replica_count > 64) {
        fail("replica_count must be in [1, 64]");
    }
    if (!(rng_factor > 0.0f) || rng_factor > 16.0f) {
        fail("rng_factor must be in (0, 16]");
    }
    if (reassign_range > 4096) {
        fail("reassign_range must be at most 4096");
    }
    if (default_nprobe < 1 || default_nprobe > 65536) {
        fail("default_nprobe must be in [1, 65536]");
    }
    if (kmeans_iterations < 1 || kmeans_iterations > 1000) {
        fail("kmeans_iterations must be in [1, 1000]");
    }
    if (kmeans_sample < 2) {
        fail("kmeans_sample must be at least 2");
    }
    if (!(split_balance > 0.5f) || !(split_balance < 1.0f)) {
        fail("split_balance must be in (0.5, 1)");
    }
    if (rebuild_threads > 256 || build_threads > 1024) {
        fail("too many threads");
    }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

SpfreshIndex::SpfreshIndex(const Params& params) : params_(params) {
    params_.Validate();
    for (uint32_t i = 0; i < params_.rebuild_threads; ++i) {
        workers_.emplace_back([this] { RebuilderLoop(); });
    }
}

SpfreshIndex::~SpfreshIndex() {
    {
        std::lock_guard<std::mutex> lock(job_mu_);
        stopping_ = true;
    }
    job_cv_.notify_all();
    for (auto& t : workers_) {
        t.join();
    }
}

// ---------------------------------------------------------------------------
// Storage and distances
// ---------------------------------------------------------------------------

void
SpfreshIndex::ReserveRowsLocked(int64_t rows) {
    if (rows > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw SpfreshError("spfresh: more than 2^32-1 vectors in one index");
    }
    const int64_t need = (rows + kChunkRows - 1) / kChunkRows;
    while (static_cast<int64_t>(chunks_.size()) < need) {
        chunks_.emplace_back(new float[kChunkRows * params_.dim]);
        inv_norm_chunks_.emplace_back(new float[kChunkRows]);
        version_chunks_.emplace_back(new std::atomic<uint8_t>[kChunkRows]);
    }
}

float
SpfreshIndex::Score(const float* a, const float* b) const {
    if (params_.metric == Metric::L2) {
        return L2Sqr(a, b, params_.dim);
    }
    return -DotProduct(a, b, params_.dim);
}

float
SpfreshIndex::ScoreToId(const float* prepared_query, int64_t id) const {
    switch (params_.metric) {
        case Metric::L2:
            return L2Sqr(prepared_query, Vec(id), params_.dim);
        case Metric::IP:
            return -DotProduct(prepared_query, Vec(id), params_.dim);
        case Metric::COSINE:
            return -DotProduct(prepared_query, Vec(id), params_.dim) *
                   InvNormOf(id);
    }
    return 0;
}

float
SpfreshIndex::ToDistance(float score) const {
    return params_.metric == Metric::L2 ? score : -score;
}

void
SpfreshIndex::Prepare(const float* src, float* dst) const {
    std::memcpy(dst, src, sizeof(float) * params_.dim);
    if (params_.metric == Metric::COSINE) {
        NormalizeInPlace(dst, params_.dim);
    }
}

void
SpfreshIndex::PreparedVec(int64_t id, float* dst) const {
    const float* src = Vec(id);
    if (params_.metric == Metric::COSINE) {
        const float inv = InvNormOf(id);
        for (int64_t i = 0; i < params_.dim; ++i) {
            dst[i] = src[i] * inv;
        }
    } else {
        std::memcpy(dst, src, sizeof(float) * params_.dim);
    }
}

bool
SpfreshIndex::IsLive(const Entry& e) const {
    const uint8_t v = VersionOf(e.id).load(std::memory_order_acquire);
    return (v & kDeletedBit) == 0 && (v & kVersionMask) == e.version;
}

// ---------------------------------------------------------------------------
// Head index
// ---------------------------------------------------------------------------

std::vector<std::pair<float, uint32_t>>
SpfreshIndex::NearestPostingsLocked(const float* prepared, size_t count) const {
    std::vector<std::pair<float, uint32_t>> heap;
    if (count == 0) {
        return heap;
    }
    heap.reserve(count + 1);
    for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
        if (!slots_[slot]) {
            continue;
        }
        const float s = Score(prepared, Centroid(slot));
        if (heap.size() < count) {
            heap.emplace_back(s, slot);
            std::push_heap(heap.begin(), heap.end());
        } else if (s < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {s, slot};
            std::push_heap(heap.begin(), heap.end());
        }
    }
    std::sort_heap(heap.begin(), heap.end());
    return heap;
}

uint32_t
SpfreshIndex::AddPostingLocked(const float* centroid,
                               std::vector<Entry> entries) {
    uint32_t slot;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else {
        slot = static_cast<uint32_t>(slots_.size());
        slots_.emplace_back();
        centroids_.resize(centroids_.size() + params_.dim);
    }
    std::memcpy(centroids_.data() + static_cast<size_t>(slot) * params_.dim,
                centroid,
                sizeof(float) * params_.dim);
    auto posting = std::make_shared<Posting>();
    posting->uid = next_uid_.fetch_add(1);
    posting->entries = std::move(entries);
    slots_[slot] = std::move(posting);
    ++live_postings_;
    return slot;
}

void
SpfreshIndex::RemovePostingLocked(uint32_t slot) {
    slots_[slot].reset();
    free_slots_.push_back(slot);
    --live_postings_;
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

std::vector<uint32_t>
SpfreshIndex::ChoosePostingsLocked(const float* prepared) const {
    const size_t pool =
        std::max<size_t>(8, static_cast<size_t>(params_.replica_count) * 4);
    auto candidates = NearestPostingsLocked(prepared, pool);
    std::vector<uint32_t> chosen;
    if (candidates.empty()) {
        return chosen;
    }
    chosen.push_back(candidates[0].second);
    const float rng2 = params_.rng_factor * params_.rng_factor;
    for (size_t i = 1;
         i < candidates.size() && chosen.size() < params_.replica_count;
         ++i) {
        const uint32_t c = candidates[i].second;
        const float to_vector = L2Sqr(prepared, Centroid(c), params_.dim);
        bool keep = true;
        for (uint32_t p : chosen) {
            if (rng2 * L2Sqr(Centroid(p), Centroid(c), params_.dim) <
                to_vector) {
                keep = false;
                break;
            }
        }
        if (keep) {
            chosen.push_back(c);
        }
    }
    return chosen;
}

bool
SpfreshIndex::RouteLocked(int64_t id, uint8_t version, const float* prepared) {
    if (live_postings_ == 0) {
        return false;
    }
    const auto chosen = ChoosePostingsLocked(prepared);
    for (size_t i = 0; i < chosen.size(); ++i) {
        const auto& posting = slots_[chosen[i]];
        size_t size;
        {
            std::lock_guard<std::mutex> lock(posting->mu);
            // The nearest posting always takes the vector; replicas are
            // best effort and never push a posting over the limit.
            if (i != 0 &&
                posting->entries.size() >= params_.posting_size_limit) {
                continue;
            }
            posting->entries.push_back({static_cast<uint32_t>(id), version});
            size = posting->entries.size();
        }
        if (size > params_.posting_size_limit) {
            Enqueue(JobType::kSplitOrGc, chosen[i], posting->uid);
        }
    }
    return true;
}

bool
SpfreshIndex::Reinsert(int64_t id) {
    std::lock_guard<std::mutex> id_lock(ReinsertLock(id));
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    auto& version = VersionOf(id);
    uint8_t current = version.load(std::memory_order_acquire);
    if (current & kDeletedBit) {
        return false;
    }
    const uint8_t next = static_cast<uint8_t>((current + 1) & kVersionMask);
    std::vector<float> prepared(params_.dim);
    PreparedVec(id, prepared.data());
    // Write the new entries first and switch versions afterwards, so readers
    // always see one complete set of entries for the vector.
    if (!RouteLocked(id, next, prepared.data())) {
        return false;
    }
    return version.compare_exchange_strong(
        current, next, std::memory_order_acq_rel);
}

// ---------------------------------------------------------------------------
// Clustering
// ---------------------------------------------------------------------------

SpfreshIndex::Bisection
SpfreshIndex::Bisect(const std::vector<int64_t>& ids,
                     const std::function<const float*(size_t)>& vec_at,
                     uint64_t seed) const {
    const int64_t d = params_.dim;
    const size_t n = ids.size();
    Bisection out;
    out.c0.assign(d, 0.0f);
    out.c1.assign(d, 0.0f);
    out.side.assign(n, 0);
    if (n < 2) {
        if (n == 1) {
            std::memcpy(out.c0.data(), vec_at(0), sizeof(float) * d);
            out.c1 = out.c0;
        }
        return out;
    }

    std::mt19937_64 rng(seed);
    // Sample for the k-means iterations.
    std::vector<size_t> sample(n);
    for (size_t i = 0; i < n; ++i) {
        sample[i] = i;
    }
    if (n > params_.kmeans_sample) {
        std::shuffle(sample.begin(), sample.end(), rng);
        sample.resize(params_.kmeans_sample);
    }

    auto score_to = [&](const float* v, const std::vector<float>& c) {
        return Score(v, c.data());
    };
    auto renormalize = [&](std::vector<float>& c) {
        if (params_.metric == Metric::COSINE) {
            NormalizeInPlace(c.data(), d);
        }
    };

    // k-means++ style seeding: first centre at random, second the sample
    // point farthest from it.
    std::uniform_int_distribution<size_t> pick(0, sample.size() - 1);
    std::memcpy(out.c0.data(), vec_at(sample[pick(rng)]), sizeof(float) * d);
    {
        float best = -std::numeric_limits<float>::infinity();
        size_t far = sample[0];
        for (size_t s : sample) {
            const float dist = L2Sqr(vec_at(s), out.c0.data(), d);
            if (dist > best) {
                best = dist;
                far = s;
            }
        }
        std::memcpy(out.c1.data(), vec_at(far), sizeof(float) * d);
    }

    std::vector<double> sum0(d), sum1(d);
    for (uint32_t iter = 0; iter < params_.kmeans_iterations; ++iter) {
        std::fill(sum0.begin(), sum0.end(), 0.0);
        std::fill(sum1.begin(), sum1.end(), 0.0);
        size_t n0 = 0, n1 = 0;
        for (size_t s : sample) {
            const float* v = vec_at(s);
            if (score_to(v, out.c0) <= score_to(v, out.c1)) {
                for (int64_t j = 0; j < d; ++j) sum0[j] += v[j];
                ++n0;
            } else {
                for (int64_t j = 0; j < d; ++j) sum1[j] += v[j];
                ++n1;
            }
        }
        if (n0 == 0 || n1 == 0) {
            // All points collapsed onto one centre (for example duplicate
            // vectors). The balance step below still splits them.
            break;
        }
        for (int64_t j = 0; j < d; ++j) {
            out.c0[j] = static_cast<float>(sum0[j] / n0);
            out.c1[j] = static_cast<float>(sum1[j] / n1);
        }
        renormalize(out.c0);
        renormalize(out.c1);
    }

    // Balanced assignment over all points: order by preference for side 0
    // and cut at the natural boundary, clamped to the balance limit.
    std::vector<std::pair<float, size_t>> pref(n);
    size_t natural0 = 0;
    for (size_t i = 0; i < n; ++i) {
        const float* v = vec_at(i);
        const float diff = score_to(v, out.c0) - score_to(v, out.c1);
        pref[i] = {diff, i};
        if (diff < 0) {
            ++natural0;
        }
    }
    const size_t max_side = std::max<size_t>(
        1,
        std::min<size_t>(
            n - 1, static_cast<size_t>(std::floor(params_.split_balance * n))));
    const size_t min_side = n - max_side;
    const size_t cut = std::clamp(natural0, min_side, max_side);
    std::nth_element(pref.begin(), pref.begin() + cut, pref.end());
    for (size_t i = 0; i < n; ++i) {
        out.side[pref[i].second] = i < cut ? 0 : 1;
    }

    // Final centroids are the means of the balanced sides.
    std::fill(sum0.begin(), sum0.end(), 0.0);
    std::fill(sum1.begin(), sum1.end(), 0.0);
    size_t n0 = 0, n1 = 0;
    for (size_t i = 0; i < n; ++i) {
        const float* v = vec_at(i);
        auto& sum = out.side[i] == 0 ? sum0 : sum1;
        for (int64_t j = 0; j < d; ++j) sum[j] += v[j];
        (out.side[i] == 0 ? n0 : n1)++;
    }
    for (int64_t j = 0; j < d; ++j) {
        out.c0[j] = static_cast<float>(sum0[j] / std::max<size_t>(n0, 1));
        out.c1[j] = static_cast<float>(sum1[j] / std::max<size_t>(n1, 1));
    }
    renormalize(out.c0);
    renormalize(out.c1);
    return out;
}

void
SpfreshIndex::TrainRecursive(std::vector<int64_t> rows,
                             const float* prepared_data,
                             uint64_t seed,
                             std::vector<std::vector<float>>& out_centroids,
                             std::mutex& out_mu,
                             std::atomic<int>& spare_threads) const {
    const int64_t d = params_.dim;
    const size_t leaf = std::max<size_t>(1, params_.posting_size_limit / 2);
    auto vec_at = [&](size_t i) { return prepared_data + rows[i] * d; };
    if (rows.size() <= leaf) {
        std::vector<double> sum(d, 0.0);
        for (size_t i = 0; i < rows.size(); ++i) {
            const float* v = vec_at(i);
            for (int64_t j = 0; j < d; ++j) sum[j] += v[j];
        }
        std::vector<float> c(d);
        for (int64_t j = 0; j < d; ++j) {
            c[j] =
                static_cast<float>(sum[j] / std::max<size_t>(rows.size(), 1));
        }
        if (params_.metric == Metric::COSINE) {
            NormalizeInPlace(c.data(), d);
        }
        std::lock_guard<std::mutex> lock(out_mu);
        out_centroids.push_back(std::move(c));
        return;
    }
    auto bisection = Bisect(rows, vec_at, seed);
    std::vector<int64_t> left, right;
    left.reserve(rows.size() / 2 + 1);
    right.reserve(rows.size() / 2 + 1);
    for (size_t i = 0; i < rows.size(); ++i) {
        (bisection.side[i] == 0 ? left : right).push_back(rows[i]);
    }
    rows.clear();
    rows.shrink_to_fit();
    const uint64_t seed_left = seed * 6364136223846793005ULL + 1;
    const uint64_t seed_right = seed * 6364136223846793005ULL + 3;

    // Hand the left half to another thread while one is spare.
    if (spare_threads.fetch_sub(1) > 0) {
        std::thread worker([&, l = std::move(left)]() mutable {
            TrainRecursive(std::move(l),
                           prepared_data,
                           seed_left,
                           out_centroids,
                           out_mu,
                           spare_threads);
        });
        TrainRecursive(std::move(right),
                       prepared_data,
                       seed_right,
                       out_centroids,
                       out_mu,
                       spare_threads);
        worker.join();
        spare_threads.fetch_add(1);
    } else {
        spare_threads.fetch_add(1);
        TrainRecursive(std::move(left),
                       prepared_data,
                       seed_left,
                       out_centroids,
                       out_mu,
                       spare_threads);
        TrainRecursive(std::move(right),
                       prepared_data,
                       seed_right,
                       out_centroids,
                       out_mu,
                       spare_threads);
    }
}

// ---------------------------------------------------------------------------
// Public operations
// ---------------------------------------------------------------------------

void
SpfreshIndex::Train(const float* data, int64_t n) {
    if (n < 0 || (n > 0 && data == nullptr)) {
        throw std::invalid_argument("spfresh: invalid training data");
    }
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        if (trained_ || count_.load() > 0 || live_postings_ > 0) {
            throw SpfreshError(
                "spfresh: Train must be called once, before Add");
        }
    }
    std::vector<std::vector<float>> centroids;
    if (n > 0) {
        const int64_t d = params_.dim;
        std::vector<float> normalized;
        const float* prepared = data;
        if (params_.metric == Metric::COSINE) {
            normalized.assign(data, data + n * d);
            for (int64_t i = 0; i < n; ++i) {
                NormalizeInPlace(normalized.data() + i * d, d);
            }
            prepared = normalized.data();
        }
        std::vector<int64_t> rows(n);
        for (int64_t i = 0; i < n; ++i) rows[i] = i;
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const int threads = static_cast<int>(
            params_.build_threads == 0 ? hw : params_.build_threads);
        std::atomic<int> spare(threads - 1);
        std::mutex out_mu;
        TrainRecursive(
            std::move(rows), prepared, params_.seed, centroids, out_mu, spare);
        // Thread scheduling decides the discovery order; sort so that the
        // slot layout does not depend on it.
        std::sort(centroids.begin(), centroids.end());
    }
    std::unique_lock<std::shared_mutex> lock(structure_mu_);
    if (trained_ || count_.load() > 0 || live_postings_ > 0) {
        throw SpfreshError("spfresh: Train must be called once, before Add");
    }
    for (const auto& c : centroids) {
        AddPostingLocked(c.data(), {});
    }
    trained_ = true;
}

void
SpfreshIndex::Build(const float* data, int64_t n) {
    Train(data, n);
    Add(data, n);
    WaitForRebuild();
}

int64_t
SpfreshIndex::Add(const float* data, int64_t n) {
    if (n < 0 || (n > 0 && data == nullptr)) {
        throw std::invalid_argument("spfresh: invalid vectors");
    }
    const int64_t d = params_.dim;
    int64_t start;
    {
        std::lock_guard<std::mutex> append(append_mu_);
        start = count_.load();
        if (n == 0) {
            return start;
        }
        {
            std::unique_lock<std::shared_mutex> lock(structure_mu_);
            ReserveRowsLocked(start + n);
            trained_ = true;
        }
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t id = start + i;
            std::memcpy(MutableVec(id), data + i * d, sizeof(float) * d);
            inv_norm_chunks_[id / kChunkRows][id % kChunkRows] =
                InverseNorm(data + i * d, d);
            VersionOf(id).store(0, std::memory_order_release);
        }
        count_.store(start + n, std::memory_order_release);
    }

    auto route_range = [&](int64_t begin, int64_t end) {
        std::vector<float> prepared(d);
        for (int64_t id = begin; id < end; ++id) {
            Prepare(data + (id - start) * d, prepared.data());
            {
                std::shared_lock<std::shared_mutex> lock(structure_mu_);
                if (RouteLocked(id, 0, prepared.data())) {
                    continue;
                }
            }
            // Empty head: the first vector becomes the first posting.
            std::unique_lock<std::shared_mutex> lock(structure_mu_);
            if (live_postings_ == 0) {
                AddPostingLocked(prepared.data(),
                                 {{static_cast<uint32_t>(id), 0}});
                continue;
            }
            lock.unlock();
            std::shared_lock<std::shared_mutex> shared(structure_mu_);
            RouteLocked(id, 0, prepared.data());
        }
    };

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int64_t threads = std::min<int64_t>(
        params_.build_threads == 0 ? hw : params_.build_threads,
        std::max<int64_t>(1, n / 1024));
    if (threads <= 1) {
        route_range(start, start + n);
    } else {
        std::vector<std::thread> workers;
        const int64_t per = (n + threads - 1) / threads;
        for (int64_t t = 0; t < threads; ++t) {
            const int64_t b = start + t * per;
            const int64_t e = std::min(start + n, b + per);
            if (b < e) {
                workers.emplace_back(route_range, b, e);
            }
        }
        for (auto& w : workers) {
            w.join();
        }
    }
    if (params_.rebuild_threads == 0) {
        DrainInline();
    }
    return start;
}

bool
SpfreshIndex::Delete(int64_t id) {
    if (id < 0 || id >= count_.load(std::memory_order_acquire)) {
        return false;
    }
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    auto& version = VersionOf(id);
    uint8_t current = version.load(std::memory_order_acquire);
    while (!(current & kDeletedBit)) {
        if (version.compare_exchange_weak(
                current, current | kDeletedBit, std::memory_order_acq_rel)) {
            deleted_.fetch_add(1);
            return true;
        }
    }
    return false;
}

bool
SpfreshIndex::IsDeleted(int64_t id) const {
    if (id < 0 || id >= count_.load(std::memory_order_acquire)) {
        return true;
    }
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    return (VersionOf(id).load(std::memory_order_acquire) & kDeletedBit) != 0;
}

namespace {
// Ids sampled to estimate how many vectors a filter lets through.
constexpr int64_t kFilterSample = 1024;
}  // namespace

bool
SpfreshIndex::PreferExactScan(const IdFilter& filter, int64_t nprobe) const {
    const int64_t n = count_.load(std::memory_order_acquire);
    const int64_t budget =
        nprobe * static_cast<int64_t>(params_.posting_size_limit);
    if (n <= budget) {
        return true;
    }
    const int64_t samples = std::min(n, kFilterSample);
    const int64_t stride = n / samples;
    int64_t passing = 0;
    for (int64_t i = 0; i < samples; ++i) {
        if (!filter(i * stride + stride / 2)) {
            ++passing;
        }
    }
    return passing * n / samples <= budget;
}

template <typename Visit>
void
SpfreshIndex::ForEachPassing(const IdFilter& filter, Visit&& visit) const {
    const int64_t n = count_.load(std::memory_order_acquire);
    for (int64_t id = 0; id < n; ++id) {
        if (VersionOf(id).load(std::memory_order_acquire) & kDeletedBit) {
            continue;
        }
        if (filter(id)) {
            continue;
        }
        visit(id);
    }
}

void
SpfreshIndex::Search(const float* query,
                     int64_t k,
                     int64_t nprobe,
                     const IdFilter* filter,
                     int64_t* ids,
                     float* distances) const {
    if (k <= 0) {
        return;
    }
    const float worst = LargerIsCloser(params_.metric)
                            ? std::numeric_limits<float>::lowest()
                            : std::numeric_limits<float>::max();
    std::fill(ids, ids + k, -1);
    std::fill(distances, distances + k, worst);
    if (nprobe <= 0) {
        nprobe = params_.default_nprobe;
    }
    std::vector<float> q(params_.dim);
    Prepare(query, q.data());

    // Max-heap on score keeps the best k.
    std::vector<std::pair<float, int64_t>> heap;
    heap.reserve(k + 1);
    auto offer = [&](int64_t id) {
        const float s = ScoreToId(q.data(), id);
        if (static_cast<int64_t>(heap.size()) < k) {
            heap.emplace_back(s, id);
            std::push_heap(heap.begin(), heap.end());
        } else if (s < heap.front().first) {
            std::pop_heap(heap.begin(), heap.end());
            heap.back() = {s, id};
            std::push_heap(heap.begin(), heap.end());
        }
    };
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        if (filter != nullptr && PreferExactScan(*filter, nprobe)) {
            // Few vectors pass: scoring them directly is exact and cheaper
            // than reading postings that are mostly filtered out.
            ForEachPassing(*filter, offer);
        } else {
            std::unordered_set<uint32_t> visited;
            visited.reserve(static_cast<size_t>(nprobe) *
                            params_.posting_size_limit);
            auto scan = [&](const std::pair<float, uint32_t>& probe) {
                const auto& posting = slots_[probe.second];
                size_t stale = 0;
                size_t size;
                {
                    std::lock_guard<std::mutex> plock(posting->mu);
                    size = posting->entries.size();
                    for (const Entry& e : posting->entries) {
                        if (!IsLive(e)) {
                            ++stale;
                            continue;
                        }
                        if (!visited.insert(e.id).second) {
                            continue;
                        }
                        if (filter != nullptr && (*filter)(e.id)) {
                            continue;
                        }
                        offer(e.id);
                    }
                }
                // A posting that is mostly stale is cleaned up in the
                // background.
                if (stale >= 8 && stale * 2 > size) {
                    Enqueue(JobType::kSplitOrGc, probe.second, posting->uid);
                }
            };
            // Probe the nprobe nearest postings. When a filter or deletes
            // leave fewer than k results, widen to the next nearest postings
            // until k are found or every posting has been read.
            size_t want = static_cast<size_t>(nprobe);
            size_t done = 0;
            while (true) {
                const auto probes = NearestPostingsLocked(q.data(), want);
                for (size_t i = done; i < probes.size(); ++i) {
                    scan(probes[i]);
                }
                const bool exhausted = probes.size() < want;
                done = probes.size();
                if (static_cast<int64_t>(heap.size()) >= k || exhausted) {
                    break;
                }
                want *= 2;
            }
        }
    }
    std::sort_heap(heap.begin(), heap.end());
    for (size_t i = 0; i < heap.size(); ++i) {
        ids[i] = heap[i].second;
        distances[i] = ToDistance(heap[i].first);
    }
}

std::vector<RangeHit>
SpfreshIndex::RangeSearch(const float* query,
                          float radius,
                          std::optional<float> range_filter,
                          int64_t nprobe,
                          const IdFilter* filter) const {
    if (nprobe <= 0) {
        nprobe = params_.default_nprobe;
    }
    std::vector<float> q(params_.dim);
    Prepare(query, q.data());
    const bool larger_closer = LargerIsCloser(params_.metric);
    auto in_range = [&](float dist) {
        if (larger_closer) {
            return dist > radius && (!range_filter || dist <= *range_filter);
        }
        return dist < radius && (!range_filter || dist >= *range_filter);
    };
    std::vector<RangeHit> hits;
    auto offer = [&](int64_t id) {
        const float dist = ToDistance(ScoreToId(q.data(), id));
        if (in_range(dist)) {
            hits.push_back({id, dist});
        }
    };
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        if (filter != nullptr && PreferExactScan(*filter, nprobe)) {
            ForEachPassing(*filter, offer);
        } else {
            const auto probes =
                NearestPostingsLocked(q.data(), static_cast<size_t>(nprobe));
            std::unordered_set<uint32_t> visited;
            for (const auto& probe : probes) {
                const auto& posting = slots_[probe.second];
                std::lock_guard<std::mutex> plock(posting->mu);
                for (const Entry& e : posting->entries) {
                    if (!IsLive(e) || !visited.insert(e.id).second) {
                        continue;
                    }
                    if (filter != nullptr && (*filter)(e.id)) {
                        continue;
                    }
                    offer(e.id);
                }
            }
        }
    }
    std::sort(
        hits.begin(), hits.end(), [&](const RangeHit& a, const RangeHit& b) {
            if (a.distance != b.distance) {
                return larger_closer ? a.distance > b.distance
                                     : a.distance < b.distance;
            }
            return a.id < b.id;
        });
    return hits;
}

void
SpfreshIndex::GetVector(int64_t id, float* out) const {
    if (id < 0 || id >= count_.load(std::memory_order_acquire)) {
        throw std::out_of_range("spfresh: vector id out of range");
    }
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    std::memcpy(out, Vec(id), sizeof(float) * params_.dim);
}

int64_t
SpfreshIndex::Count() const {
    return count_.load(std::memory_order_acquire);
}

int64_t
SpfreshIndex::MemoryBytes() const {
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    int64_t bytes = static_cast<int64_t>(chunks_.size()) * kChunkRows *
                    (params_.dim * sizeof(float) + sizeof(float) + 1);
    bytes += static_cast<int64_t>(centroids_.size() * sizeof(float));
    for (const auto& p : slots_) {
        if (p) {
            std::lock_guard<std::mutex> plock(p->mu);
            bytes += static_cast<int64_t>(
                p->entries.capacity() * sizeof(Entry) + sizeof(Posting));
        }
    }
    return bytes;
}

Stats
SpfreshIndex::GetStats() const {
    Stats s;
    s.vectors = Count();
    s.live_vectors = s.vectors - deleted_.load();
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        s.postings = live_postings_;
        for (const auto& p : slots_) {
            if (p) {
                std::lock_guard<std::mutex> plock(p->mu);
                const auto size = static_cast<int64_t>(p->entries.size());
                s.posting_entries += size;
                s.max_posting_size = std::max(s.max_posting_size, size);
            }
        }
    }
    s.splits = splits_.load();
    s.merges = merges_.load();
    s.reassigned = reassigned_.load();
    s.garbage_collected = garbage_collected_.load();
    {
        std::lock_guard<std::mutex> lock(job_mu_);
        s.pending_jobs = static_cast<int64_t>(jobs_.size()) + running_jobs_;
    }
    return s;
}

std::string
SpfreshIndex::CheckInvariants(bool strict_sizes) const {
    std::shared_lock<std::shared_mutex> lock(structure_mu_);
    const int64_t n = Count();
    std::vector<uint8_t> found(n, 0);
    int64_t live_slots = 0;
    for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
        const auto& p = slots_[slot];
        if (!p) {
            continue;
        }
        ++live_slots;
        std::lock_guard<std::mutex> plock(p->mu);
        std::unordered_set<uint32_t> live_ids;
        for (const Entry& e : p->entries) {
            if (e.id >= n) {
                return "posting " + std::to_string(slot) +
                       " references unknown id " + std::to_string(e.id);
            }
            if (IsLive(e)) {
                found[e.id] = 1;
                live_ids.insert(e.id);
            }
        }
        if (strict_sizes && live_ids.size() > params_.posting_size_limit) {
            return "posting " + std::to_string(slot) + " has " +
                   std::to_string(live_ids.size()) + " live vectors, limit " +
                   std::to_string(params_.posting_size_limit);
        }
    }
    if (live_slots != live_postings_) {
        return "live posting count mismatch";
    }
    for (int64_t id = 0; id < n; ++id) {
        const uint8_t v = VersionOf(id).load();
        if (!(v & kDeletedBit) && !found[id]) {
            return "vector " + std::to_string(id) +
                   " is not reachable from any posting";
        }
    }
    return {};
}

// ---------------------------------------------------------------------------
// Local rebuilder
// ---------------------------------------------------------------------------

void
SpfreshIndex::Enqueue(JobType type, uint32_t slot, uint64_t uid) const {
    const uint64_t key = uid * 2 + static_cast<uint64_t>(type);
    {
        std::lock_guard<std::mutex> lock(job_mu_);
        if (stopping_ || !queued_uids_.insert(key).second) {
            return;
        }
        jobs_.push_back({type, slot, uid});
    }
    job_cv_.notify_one();
}

void
SpfreshIndex::RunJob(const Job& job) {
    try {
        if (job.type == JobType::kSplitOrGc) {
            SplitOrGc(job.slot, job.uid);
        } else {
            Merge(job.slot, job.uid);
        }
    } catch (...) {
        // A failed maintenance job leaves the index searchable: the posting
        // keeps its entries and is retried the next time it is touched.
    }
}

void
SpfreshIndex::DrainInline() {
    while (true) {
        Job job;
        {
            std::lock_guard<std::mutex> lock(job_mu_);
            if (jobs_.empty()) {
                return;
            }
            job = jobs_.front();
            jobs_.pop_front();
            ++running_jobs_;
        }
        RunJob(job);
        {
            std::lock_guard<std::mutex> lock(job_mu_);
            --running_jobs_;
            queued_uids_.erase(job.uid * 2 + static_cast<uint64_t>(job.type));
            if (jobs_.empty() && running_jobs_ == 0) {
                idle_cv_.notify_all();
            }
        }
    }
}

void
SpfreshIndex::RebuilderLoop() {
    while (true) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(job_mu_);
            job_cv_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
            if (stopping_) {
                return;
            }
            job = jobs_.front();
            jobs_.pop_front();
            ++running_jobs_;
        }
        RunJob(job);
        {
            std::lock_guard<std::mutex> lock(job_mu_);
            --running_jobs_;
            queued_uids_.erase(job.uid * 2 + static_cast<uint64_t>(job.type));
            if (jobs_.empty() && running_jobs_ == 0) {
                idle_cv_.notify_all();
            }
        }
    }
}

void
SpfreshIndex::WaitForRebuild() {
    if (params_.rebuild_threads == 0) {
        DrainInline();
    }
    std::unique_lock<std::mutex> lock(job_mu_);
    idle_cv_.wait(lock, [&] { return jobs_.empty() && running_jobs_ == 0; });
}

void
SpfreshIndex::Compact() {
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
            if (slots_[slot]) {
                Enqueue(JobType::kSplitOrGc, slot, slots_[slot]->uid);
            }
        }
    }
    WaitForRebuild();
}

void
SpfreshIndex::SplitOrGc(uint32_t slot, uint64_t uid) {
    const int64_t d = params_.dim;
    std::vector<int64_t> members;
    std::vector<Entry> member_entries;
    std::vector<float> member_vecs;
    std::vector<float> old_centroid;
    size_t snapshot_size;
    Bisection bisection;
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        if (slot >= slots_.size() || !slots_[slot] ||
            slots_[slot]->uid != uid) {
            return;
        }
        const auto& posting = slots_[slot];
        std::vector<Entry> snapshot;
        {
            std::lock_guard<std::mutex> plock(posting->mu);
            snapshot = posting->entries;
        }
        snapshot_size = snapshot.size();
        std::unordered_set<uint32_t> seen;
        std::vector<Entry> live;
        for (const Entry& e : snapshot) {
            if (IsLive(e) && seen.insert(e.id).second) {
                live.push_back(e);
            }
        }
        if (live.size() <= params_.posting_size_limit) {
            // Garbage collection only: keep live entries and anything appended
            // since the snapshot.
            bool resplit = false;
            bool merge = false;
            {
                std::lock_guard<std::mutex> plock(posting->mu);
                std::vector<Entry> kept = std::move(live);
                kept.insert(kept.end(),
                            posting->entries.begin() + snapshot_size,
                            posting->entries.end());
                garbage_collected_.fetch_add(static_cast<int64_t>(
                    posting->entries.size() - kept.size()));
                posting->entries = std::move(kept);
                // Appends may have raced past the limit; come back later.
                resplit = posting->entries.size() > params_.posting_size_limit;
                merge = !resplit &&
                        posting->entries.size() < params_.merge_threshold &&
                        live_postings_ > 1;
            }
            if (resplit) {
                Enqueue(JobType::kSplitOrGc, slot, uid);
            } else if (merge) {
                Enqueue(JobType::kMerge, slot, uid);
            }
            return;
        }
        members.reserve(live.size());
        member_entries = live;
        member_vecs.resize(live.size() * d);
        for (size_t i = 0; i < live.size(); ++i) {
            members.push_back(live[i].id);
            PreparedVec(live[i].id, member_vecs.data() + i * d);
        }
        old_centroid.assign(Centroid(slot), Centroid(slot) + d);
        bisection = Bisect(
            members,
            [&](size_t i) { return member_vecs.data() + i * d; },
            params_.seed ^ uid);
    }

    std::vector<uint32_t> new_slots;
    std::vector<uint64_t> new_uids;
    {
        std::unique_lock<std::shared_mutex> lock(structure_mu_);
        if (slot >= slots_.size() || !slots_[slot] ||
            slots_[slot]->uid != uid) {
            return;
        }
        auto posting = slots_[slot];
        std::vector<Entry> side0, side1;
        // Keep the snapshot versions: a member that was reinserted or deleted
        // meanwhile becomes a stale entry here instead of a second live copy.
        for (size_t i = 0; i < member_entries.size(); ++i) {
            (bisection.side[i] == 0 ? side0 : side1)
                .push_back(member_entries[i]);
        }
        {
            std::lock_guard<std::mutex> plock(posting->mu);
            std::vector<float> v(d);
            for (size_t i = snapshot_size; i < posting->entries.size(); ++i) {
                const Entry& e = posting->entries[i];
                if (!IsLive(e)) {
                    continue;
                }
                PreparedVec(e.id, v.data());
                const bool left = Score(v.data(), bisection.c0.data()) <=
                                  Score(v.data(), bisection.c1.data());
                (left ? side0 : side1).push_back(e);
            }
            garbage_collected_.fetch_add(static_cast<int64_t>(
                posting->entries.size() - side0.size() - side1.size()));
        }
        RemovePostingLocked(slot);
        new_slots.push_back(
            AddPostingLocked(bisection.c0.data(), std::move(side0)));
        new_slots.push_back(
            AddPostingLocked(bisection.c1.data(), std::move(side1)));
        for (uint32_t s : new_slots) {
            new_uids.push_back(slots_[s]->uid);
        }
    }
    splits_.fetch_add(1);

    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        for (size_t i = 0; i < new_slots.size(); ++i) {
            const auto& p = slots_[new_slots[i]];
            if (!p || p->uid != new_uids[i]) {
                continue;
            }
            std::lock_guard<std::mutex> plock(p->mu);
            if (p->entries.size() > params_.posting_size_limit) {
                Enqueue(JobType::kSplitOrGc, new_slots[i], new_uids[i]);
            }
        }
    }
    ReassignAfterSplit(old_centroid, new_slots, new_uids, members);
}

void
SpfreshIndex::ReassignAfterSplit(const std::vector<float>& old_centroid,
                                 const std::vector<uint32_t>& new_slots,
                                 const std::vector<uint64_t>& new_uids,
                                 const std::vector<int64_t>& split_members) {
    const int64_t d = params_.dim;
    std::vector<int64_t> to_move;
    {
        std::shared_lock<std::shared_mutex> lock(structure_mu_);
        std::vector<const float*> new_centroids;
        std::unordered_set<uint32_t> new_slot_set;
        for (size_t i = 0; i < new_slots.size(); ++i) {
            const auto& p = slots_[new_slots[i]];
            if (p && p->uid == new_uids[i]) {
                new_centroids.push_back(Centroid(new_slots[i]));
                new_slot_set.insert(new_slots[i]);
            }
        }
        if (new_centroids.empty()) {
            return;
        }
        std::vector<float> v(d);
        auto nearest_new = [&](const float* x) {
            float best = std::numeric_limits<float>::max();
            for (const float* c : new_centroids) {
                best = std::min(best, Score(x, c));
            }
            return best;
        };
        // Nearest posting of a vector and its score; slot -1 when none.
        auto home_of = [&](const float* x) -> std::pair<float, int64_t> {
            auto nearest = NearestPostingsLocked(x, 1);
            if (nearest.empty()) {
                return {0.0f, -1};
            }
            return {nearest[0].first, nearest[0].second};
        };
        std::unordered_set<int64_t> checked;

        // Condition 1: a vector of the split posting may belong elsewhere when
        // the old centroid was at least as close as both new ones.
        for (int64_t id : split_members) {
            if ((VersionOf(id).load(std::memory_order_acquire) & kDeletedBit) ||
                !checked.insert(id).second) {
                continue;
            }
            PreparedVec(id, v.data());
            const float to_new = nearest_new(v.data());
            if (Score(v.data(), old_centroid.data()) <= to_new) {
                // Move only on a strict improvement, so that ties (for
                // example duplicate vectors) cannot bounce between postings.
                const auto [home_score, home] = home_of(v.data());
                if (home >= 0 &&
                    !new_slot_set.count(static_cast<uint32_t>(home)) &&
                    home_score < to_new) {
                    to_move.push_back(id);
                }
            }
        }

        // Condition 2: a vector of a neighboring posting may move into a new
        // posting only when a new centroid is closer than its own centroid.
        const auto neighbors = NearestPostingsLocked(
            old_centroid.data(), params_.reassign_range + new_slots.size());
        for (const auto& [score, nslot] : neighbors) {
            if (new_slot_set.count(nslot)) {
                continue;
            }
            const auto& p = slots_[nslot];
            std::vector<Entry> entries;
            {
                std::lock_guard<std::mutex> plock(p->mu);
                entries = p->entries;
            }
            const float* own = Centroid(nslot);
            for (const Entry& e : entries) {
                if (!IsLive(e) || checked.count(e.id)) {
                    continue;
                }
                PreparedVec(e.id, v.data());
                if (nearest_new(v.data()) < Score(v.data(), own)) {
                    checked.insert(e.id);
                    const auto [home_score, home] = home_of(v.data());
                    if (home >= 0 &&
                        new_slot_set.count(static_cast<uint32_t>(home))) {
                        to_move.push_back(e.id);
                    }
                }
            }
        }
    }
    for (int64_t id : to_move) {
        if (Reinsert(id)) {
            reassigned_.fetch_add(1);
        }
    }
}

void
SpfreshIndex::Merge(uint32_t slot, uint64_t uid) {
    std::vector<int64_t> survivors;
    {
        std::unique_lock<std::shared_mutex> lock(structure_mu_);
        if (slot >= slots_.size() || !slots_[slot] ||
            slots_[slot]->uid != uid || live_postings_ <= 1) {
            return;
        }
        const auto& posting = slots_[slot];
        std::unordered_set<uint32_t> seen;
        {
            std::lock_guard<std::mutex> plock(posting->mu);
            for (const Entry& e : posting->entries) {
                if (IsLive(e) && seen.insert(e.id).second) {
                    survivors.push_back(e.id);
                }
            }
            if (survivors.size() >= params_.merge_threshold) {
                return;
            }
            garbage_collected_.fetch_add(static_cast<int64_t>(
                posting->entries.size() - survivors.size()));
        }
        RemovePostingLocked(slot);
    }
    merges_.fetch_add(1);
    // Reinserting bumps each version, which retires the vector's replicas in
    // other postings; they are collected lazily.
    for (int64_t id : survivors) {
        Reinsert(id);
    }
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

std::vector<uint8_t>
SpfreshIndex::Serialize() {
    WaitForRebuild();
    std::unique_lock<std::shared_mutex> lock(structure_mu_);
    Writer w;
    w.PutBytes(kMagic, sizeof(kMagic));
    w.Put(kFormatVersion);
    w.Put(params_.dim);
    w.Put(static_cast<uint8_t>(params_.metric));
    w.Put(params_.posting_size_limit);
    w.Put(params_.merge_threshold);
    w.Put(params_.replica_count);
    w.Put(params_.rng_factor);
    w.Put(params_.reassign_range);
    w.Put(params_.default_nprobe);
    w.Put(params_.kmeans_iterations);
    w.Put(params_.kmeans_sample);
    w.Put(params_.split_balance);
    w.Put(params_.seed);

    const int64_t n = Count();
    w.Put(n);
    for (int64_t id = 0; id < n; ++id) {
        w.PutBytes(Vec(id), sizeof(float) * params_.dim);
    }
    for (int64_t id = 0; id < n; ++id) {
        w.Put(VersionOf(id).load());
    }
    w.Put(static_cast<uint8_t>(trained_ ? 1 : 0));
    w.Put(static_cast<uint64_t>(live_postings_));
    for (uint32_t slot = 0; slot < slots_.size(); ++slot) {
        const auto& p = slots_[slot];
        if (!p) {
            continue;
        }
        w.PutBytes(Centroid(slot), sizeof(float) * params_.dim);
        std::lock_guard<std::mutex> plock(p->mu);
        uint64_t live = 0;
        for (const Entry& e : p->entries) {
            live += IsLive(e) ? 1 : 0;
        }
        w.Put(live);
        for (const Entry& e : p->entries) {
            if (IsLive(e)) {
                w.Put(e.id);
                w.Put(e.version);
            }
        }
    }
    auto& buf = w.Buffer();
    const uint64_t checksum = Fnv1a(buf.data(), buf.size());
    w.Put(checksum);
    return std::move(buf);
}

std::unique_ptr<SpfreshIndex>
SpfreshIndex::Deserialize(const uint8_t* data,
                          size_t size,
                          const Params& runtime) {
    if (data == nullptr || size < sizeof(kMagic) + sizeof(uint64_t)) {
        throw SpfreshError("spfresh: index data is too short");
    }
    uint64_t stored;
    std::memcpy(&stored, data + size - sizeof(uint64_t), sizeof(uint64_t));
    if (Fnv1a(data, size - sizeof(uint64_t)) != stored) {
        throw SpfreshError("spfresh: index data checksum mismatch");
    }
    Reader r(data, size - sizeof(uint64_t));
    char magic[sizeof(kMagic)];
    r.GetBytes(magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        throw SpfreshError("spfresh: not an SPFresh index");
    }
    if (r.Get<uint32_t>() != kFormatVersion) {
        throw SpfreshError("spfresh: unsupported index format version");
    }
    Params p = runtime;
    p.dim = r.Get<int64_t>();
    const uint8_t metric = r.Get<uint8_t>();
    if (metric > static_cast<uint8_t>(Metric::COSINE)) {
        throw SpfreshError("spfresh: unknown metric in index data");
    }
    p.metric = static_cast<Metric>(metric);
    p.posting_size_limit = r.Get<uint32_t>();
    p.merge_threshold = r.Get<uint32_t>();
    p.replica_count = r.Get<uint32_t>();
    p.rng_factor = r.Get<float>();
    p.reassign_range = r.Get<uint32_t>();
    p.default_nprobe = r.Get<uint32_t>();
    p.kmeans_iterations = r.Get<uint32_t>();
    p.kmeans_sample = r.Get<uint32_t>();
    p.split_balance = r.Get<float>();
    p.seed = r.Get<uint64_t>();
    try {
        p.Validate();
    } catch (const std::invalid_argument& e) {
        throw SpfreshError(std::string("spfresh: invalid stored params: ") +
                           e.what());
    }

    auto index = std::make_unique<SpfreshIndex>(p);
    const int64_t d = p.dim;
    const int64_t n = r.Get<int64_t>();
    if (n < 0 ||
        static_cast<uint64_t>(n) >
            r.Remaining() / (static_cast<uint64_t>(d) * sizeof(float) + 1)) {
        throw SpfreshError("spfresh: invalid vector count in index data");
    }
    std::unique_lock<std::shared_mutex> lock(index->structure_mu_);
    index->ReserveRowsLocked(n);
    int64_t deleted = 0;
    for (int64_t id = 0; id < n; ++id) {
        float* dst = index->MutableVec(id);
        r.GetBytes(dst, sizeof(float) * d);
        index->inv_norm_chunks_[id / kChunkRows][id % kChunkRows] =
            InverseNorm(dst, d);
    }
    for (int64_t id = 0; id < n; ++id) {
        const uint8_t v = r.Get<uint8_t>();
        index->VersionOf(id).store(v);
        deleted += (v & kDeletedBit) ? 1 : 0;
    }
    index->count_.store(n);
    index->deleted_.store(deleted);
    index->trained_ = r.Get<uint8_t>() != 0;
    const uint64_t postings = r.Get<uint64_t>();
    if (postings > r.Remaining() / (static_cast<uint64_t>(d) * sizeof(float))) {
        throw SpfreshError("spfresh: invalid posting count in index data");
    }
    std::vector<float> centroid(d);
    for (uint64_t i = 0; i < postings; ++i) {
        r.GetBytes(centroid.data(), sizeof(float) * d);
        const uint64_t entries = r.Get<uint64_t>();
        if (entries > r.Remaining() / 5) {
            throw SpfreshError("spfresh: invalid posting size in index data");
        }
        std::vector<Entry> list(entries);
        for (uint64_t j = 0; j < entries; ++j) {
            list[j].id = r.Get<uint32_t>();
            list[j].version = r.Get<uint8_t>();
            if (list[j].id >= n) {
                throw SpfreshError("spfresh: posting references unknown id");
            }
        }
        index->AddPostingLocked(centroid.data(), std::move(list));
    }
    if (r.Remaining() != 0) {
        throw SpfreshError("spfresh: trailing bytes in index data");
    }
    return index;
}

}  // namespace milvus::index::spfresh
