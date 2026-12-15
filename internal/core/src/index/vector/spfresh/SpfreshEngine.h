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

// SPFresh vector index engine.
//
// An in-memory implementation of the index described in "SPFresh: Incremental
// In-Place Update for Billion-Scale Vector Search" (Xu et al., SOSP 2023).
//
// Layout (SPANN): vectors are grouped into small postings. Each posting has a
// centroid; the centroids form the head index. A vector is stored once in the
// vector store and referenced from its nearest posting plus up to
// `replica_count - 1` boundary postings chosen with the RNG rule.
//
// Updates (LIRE): inserts append to the nearest postings. A posting that grows
// past `posting_size_limit` is split in two by balanced 2-means; vectors of
// the split posting and of the `reassign_range` postings around it are then
// checked against the two necessary reassignment conditions and moved when a
// new centroid is closer. Deletes set a tombstone in a one-byte version map
// (7-bit version, 1 delete bit); stale entries are dropped lazily by garbage
// collection, and postings that shrink below `merge_threshold` are merged by
// reinserting their live vectors. Splits, merges and reassignments run on
// background threads (the local rebuilder) or inline when `rebuild_threads`
// is 0.
//
// The engine depends only on the C++ standard library so that it can be unit
// tested on its own. SpfreshIndexNode.cpp adapts it to Knowhere.

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace milvus::index::spfresh {

enum class Metric : uint8_t {
    L2 = 0,      // squared Euclidean distance, smaller is closer
    IP = 1,      // inner product, larger is closer
    COSINE = 2,  // cosine similarity, larger is closer
};

// Parses "L2", "IP" or "COSINE" (case-insensitive).
std::optional<Metric>
ParseMetric(const std::string& name);

const char*
MetricName(Metric metric);

// True when a larger distance value means a closer vector.
inline bool
LargerIsCloser(Metric metric) {
    return metric != Metric::L2;
}

struct Params {
    int64_t dim = 0;
    Metric metric = Metric::L2;

    // A posting longer than this is split.
    uint32_t posting_size_limit = 256;
    // A posting with fewer live vectors than this is merged away.
    uint32_t merge_threshold = 16;
    // Postings a vector is written to: its nearest one plus boundary replicas.
    uint32_t replica_count = 4;
    // RNG rule strictness for replicas. A candidate posting C is skipped when
    // an already chosen posting P satisfies rng_factor * |P - C| < |v - C|.
    float rng_factor = 1.0f;
    // Postings around a split posting whose vectors are checked for
    // reassignment.
    uint32_t reassign_range = 64;
    // Postings probed per query when the caller does not pass nprobe.
    uint32_t default_nprobe = 32;

    // Balanced 2-means settings used for the initial head and for splits.
    uint32_t kmeans_iterations = 12;
    uint32_t kmeans_sample = 4096;
    // Largest allowed share of a split side, in (0.5, 1).
    float split_balance = 0.7f;

    // Threads used by Build/Train. 0 means std::thread::hardware_concurrency.
    uint32_t build_threads = 0;
    // Background local rebuilder threads. 0 runs split, merge and reassign
    // jobs inline in the thread that triggered them.
    uint32_t rebuild_threads = 1;

    uint64_t seed = 42;

    // Throws std::invalid_argument when a value is out of range.
    void
    Validate() const;
};

struct Stats {
    int64_t vectors = 0;          // vectors ever added, including deleted
    int64_t live_vectors = 0;     // vectors not deleted
    int64_t postings = 0;         // live postings
    int64_t posting_entries = 0;  // entries in live postings, stale included
    int64_t max_posting_size = 0;
    int64_t splits = 0;
    int64_t merges = 0;
    int64_t reassigned = 0;         // vectors moved by LIRE reassignment
    int64_t garbage_collected = 0;  // stale entries dropped
    int64_t pending_jobs = 0;
};

// Called with an internal id; returns true when the id must be skipped.
using IdFilter = std::function<bool(int64_t)>;

// One (id, distance) pair of a range search.
struct RangeHit {
    int64_t id;
    float distance;
};

class SpfreshError : public std::runtime_error {
 public:
    using std::runtime_error::runtime_error;
};

class SpfreshIndex {
 public:
    explicit SpfreshIndex(const Params& params);
    ~SpfreshIndex();

    SpfreshIndex(const SpfreshIndex&) = delete;
    SpfreshIndex&
    operator=(const SpfreshIndex&) = delete;

    // Builds the head (posting centroids) from `n` training vectors by
    // recursive balanced 2-means. Postings start empty. Must be called before
    // any vector is added; n may be 0, in which case the head grows from the
    // first inserted vector.
    void
    Train(const float* data, int64_t n);

    // Train + Add + wait for the rebuilder: the usual way to build a sealed
    // index.
    void
    Build(const float* data, int64_t n);

    // Appends `n` vectors and returns the id of the first; ids are dense and
    // start at 0. Thread safe with Search, RangeSearch and other Adds.
    int64_t
    Add(const float* data, int64_t n);

    // Marks a vector deleted. Returns false when it is unknown or already
    // deleted. Thread safe.
    bool
    Delete(int64_t id);

    // Top-k search over the `nprobe` nearest postings (nprobe <= 0 uses the
    // default). Writes k ids and distances; missing results are id -1 with
    // the worst distance for the metric. Thread safe.
    //
    // Filters: when the probed postings hold fewer than k vectors that pass
    // `filter`, the search keeps probing the next nearest postings until k
    // pass or every posting has been read, so results are only short when
    // fewer than k live vectors pass at all. When a sample of ids shows that
    // fewer vectors pass than nprobe postings would hold, the search skips
    // the postings and scores every passing vector directly, which is exact
    // and cheaper than probing.
    void
    Search(const float* query,
           int64_t k,
           int64_t nprobe,
           const IdFilter* filter,
           int64_t* ids,
           float* distances) const;

    // Returns the vectors in the probed postings whose distance lies in the
    // range. For L2: range_filter <= d < radius. For IP and COSINE:
    // radius < d <= range_filter. A missing range_filter means no second
    // bound. Results are sorted closest first. With a filter that few
    // vectors pass, every passing vector is checked directly, as in Search.
    // Thread safe.
    std::vector<RangeHit>
    RangeSearch(const float* query,
                float radius,
                std::optional<float> range_filter,
                int64_t nprobe,
                const IdFilter* filter) const;

    // Copies the raw vector of `id`, as it was added, into `out`.
    void
    GetVector(int64_t id, float* out) const;

    bool
    IsDeleted(int64_t id) const;

    // Garbage-collects every posting and merges the small ones, then waits for
    // the rebuilder. Useful after a large batch of deletes.
    void
    Compact();

    // Blocks until no split, merge or reassign job is queued or running.
    void
    WaitForRebuild();

    std::vector<uint8_t>
    Serialize();

    // Restores an index written by Serialize. Throws SpfreshError on a
    // malformed buffer. Thread settings come from `runtime`, everything else
    // from the buffer.
    static std::unique_ptr<SpfreshIndex>
    Deserialize(const uint8_t* data, size_t size, const Params& runtime);

    int64_t
    Count() const;
    int64_t
    Dim() const {
        return params_.dim;
    }
    const Params&
    GetParams() const {
        return params_;
    }
    // Approximate memory use in bytes.
    int64_t
    MemoryBytes() const;
    Stats
    GetStats() const;

    // Test hook: checks that every live vector is in at least one live posting
    // with its current version and, when `strict_sizes` is set, that no
    // posting is above the size limit. Returns an empty string when the
    // invariants hold, otherwise a description of the first violation.
    std::string
    CheckInvariants(bool strict_sizes) const;

 private:
    struct Entry {
        uint32_t id;
        uint8_t version;
    };

    struct Posting {
        uint64_t uid = 0;
        mutable std::mutex mu;
        std::vector<Entry> entries;
    };

    enum class JobType : uint8_t { kSplitOrGc, kMerge };
    struct Job {
        JobType type;
        uint32_t slot;
        uint64_t uid;
    };

    // ---- storage ----
    static constexpr int64_t kChunkRows = 4096;
    static constexpr uint8_t kDeletedBit = 0x80;
    static constexpr uint8_t kVersionMask = 0x7f;

    const float*
    Vec(int64_t id) const {
        return chunks_[id / kChunkRows].get() + (id % kChunkRows) * params_.dim;
    }
    float*
    MutableVec(int64_t id) {
        return chunks_[id / kChunkRows].get() + (id % kChunkRows) * params_.dim;
    }
    std::atomic<uint8_t>&
    VersionOf(int64_t id) const {
        return version_chunks_[id / kChunkRows][id % kChunkRows];
    }
    float
    InvNormOf(int64_t id) const {
        return inv_norm_chunks_[id / kChunkRows][id % kChunkRows];
    }
    // Grows the chunk tables to hold `rows` vectors. Caller holds the
    // structure lock exclusively.
    void
    ReserveRowsLocked(int64_t rows);

    // ---- distances ----
    // Score of a stored vector against a prepared query: lower is closer.
    float
    ScoreToId(const float* prepared_query, int64_t id) const;
    // Score between two prepared vectors (both already normalized for
    // COSINE): lower is closer.
    float
    Score(const float* a, const float* b) const;
    // Converts an internal score back to the metric's distance value.
    float
    ToDistance(float score) const;
    // Copies `src` into `dst` and normalizes it for COSINE.
    void
    Prepare(const float* src, float* dst) const;
    // Prepared copy of a stored vector.
    void
    PreparedVec(int64_t id, float* dst) const;

    // ---- head index ----
    // Up to `count` nearest live posting slots for a prepared vector, closest
    // first. Caller holds the structure lock (shared or exclusive).
    std::vector<std::pair<float, uint32_t>>
    NearestPostingsLocked(const float* prepared, size_t count) const;
    // Adds a posting with `centroid` (prepared space). Caller holds the
    // structure lock exclusively.
    uint32_t
    AddPostingLocked(const float* centroid, std::vector<Entry> entries);
    void
    RemovePostingLocked(uint32_t slot);
    const float*
    Centroid(uint32_t slot) const {
        return centroids_.data() + static_cast<size_t>(slot) * params_.dim;
    }

    // ---- routing ----
    // Chooses the postings for a prepared vector: the nearest plus RNG
    // replicas. Caller holds the structure lock (shared).
    std::vector<uint32_t>
    ChoosePostingsLocked(const float* prepared) const;
    // Writes `id` with `version` into its postings and queues splits. Caller
    // holds the structure lock (shared). Returns false when the head is
    // empty.
    bool
    RouteLocked(int64_t id, uint8_t version, const float* prepared);
    // Bumps the version of `id` and routes it again. Takes the structure lock
    // in shared mode. Returns false when the vector is deleted or a concurrent
    // update won the race.
    bool
    Reinsert(int64_t id);
    bool
    IsLive(const Entry& e) const;

    // ---- filtered search ----
    // True when a sample of ids suggests that fewer vectors pass `filter`
    // than `nprobe` postings would hold, so scoring the passing vectors
    // directly is cheaper than probing.
    bool
    PreferExactScan(const IdFilter& filter, int64_t nprobe) const;
    // Calls `visit(id)` for every live vector that passes `filter`.
    template <typename Visit>
    void
    ForEachPassing(const IdFilter& filter, Visit&& visit) const;

    // ---- clustering ----
    // Balanced 2-means over prepared vectors of `ids`. Returns the two
    // centroids and the side of each id.
    struct Bisection {
        std::vector<float> c0, c1;
        std::vector<uint8_t> side;
    };
    Bisection
    Bisect(const std::vector<int64_t>& ids,
           const std::function<const float*(size_t)>& vec_at,
           uint64_t seed) const;
    void
    TrainRecursive(std::vector<int64_t> rows,
                   const float* prepared_data,
                   uint64_t seed,
                   std::vector<std::vector<float>>& out_centroids,
                   std::mutex& out_mu,
                   std::atomic<int>& spare_threads) const;

    // ---- local rebuilder ----
    void
    Enqueue(JobType type, uint32_t slot, uint64_t uid) const;
    void
    DrainInline();
    void
    RebuilderLoop();
    void
    RunJob(const Job& job);
    void
    SplitOrGc(uint32_t slot, uint64_t uid);
    void
    Merge(uint32_t slot, uint64_t uid);
    // Runs the LIRE reassignment after posting `old_centroid` split into
    // `new_slots`.
    void
    ReassignAfterSplit(const std::vector<float>& old_centroid,
                       const std::vector<uint32_t>& new_slots,
                       const std::vector<uint64_t>& new_uids,
                       const std::vector<int64_t>& split_members);

    Params params_;

    // Structure lock: shared for search, insert and posting reads; exclusive
    // for head changes (split, merge, new chunks).
    mutable std::shared_mutex structure_mu_;

    // Vector store (chunked so that growth never moves existing rows).
    std::vector<std::unique_ptr<float[]>> chunks_;
    std::vector<std::unique_ptr<float[]>> inv_norm_chunks_;
    mutable std::vector<std::unique_ptr<std::atomic<uint8_t>[]>>
        version_chunks_;
    std::atomic<int64_t> count_{0};
    std::mutex append_mu_;  // serializes id allocation
    std::atomic<int64_t> deleted_{0};

    // Head index.
    std::vector<float> centroids_;
    std::vector<std::shared_ptr<Posting>> slots_;
    std::vector<uint32_t> free_slots_;
    int64_t live_postings_ = 0;
    std::atomic<uint64_t> next_uid_{1};
    bool trained_ = false;

    // Rebuilder.
    mutable std::mutex job_mu_;
    mutable std::condition_variable job_cv_;
    mutable std::condition_variable idle_cv_;
    mutable std::deque<Job> jobs_;
    mutable std::unordered_set<uint64_t> queued_uids_;
    int running_jobs_ = 0;
    bool stopping_ = false;
    std::vector<std::thread> workers_;

    // Counters.
    std::atomic<int64_t> splits_{0};
    std::atomic<int64_t> merges_{0};
    std::atomic<int64_t> reassigned_{0};
    std::atomic<int64_t> garbage_collected_{0};
};

}  // namespace milvus::index::spfresh
