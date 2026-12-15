# MEP: SPFRESH vector index

- **Created:** 2026-12-14
- **Author(s):** @mistborn17
- **Status:** Draft
- **Component:** segcore (index), Knowhere integration, Go SDK
- **Related Issues:** N/A
- **Released:** TBD

This document describes an in-memory implementation of SPFresh (Xu et al.,
"SPFresh: Incremental In-Place Update for Billion-Scale Vector Search",
SOSP 2023) and how it is exposed in Milvus as the `SPFRESH` index type.

## Motivation

Partition-based indexes such as IVF are trained once. As vectors are inserted
and deleted their partitions drift: some lists grow far beyond the rest, others
empty out, and recall or latency degrades until the index is rebuilt from
scratch. SPFresh keeps a SPANN-style partitioned index balanced with small
local updates instead of global rebuilds, using a protocol the paper calls
LIRE (Lightweight Incremental REbalancing).

In Milvus, sealed segments are immutable and are rebuilt by compaction, so the
global rebuild problem mostly shows up in growing data. An index that stays
balanced under inserts and deletes is useful there, and is a step towards a
disk-resident updatable index.

## Why another index

Milvus already has many vector indexes. None of them keeps its partitions
balanced while vectors are added and deleted, which is the gap SPFRESH fills.

| Index | How it handles new and deleted vectors |
| --- | --- |
| `FLAT` | Exact, but every query scans every vector. |
| `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, `IVF_RABITQ`, `SCANN` | Lists are trained once. New vectors go to fixed centroids and lists are never split or merged. |
| `IVF_FLAT_CC` (default growing-segment index) | Trained on the first rows of a growing segment, then later rows are appended to those fixed lists. |
| `HNSW` family | Takes inserts, but deletes are only masked by the bitset, and the graph costs extra memory per vector. |
| `DISKANN`, `AISAQ` | Disk resident, but built once per sealed segment, with no in-place update. |

Today this matters most in growing segments. The growing index is trained on
a prefix of the segment, so when later data does not look like that prefix
(time-ordered ingestion, new topics, a new embedding source), a few lists
absorb most of the new vectors. Queries then scan more and still miss
neighbors. SPFRESH splits a posting as soon as it outgrows
`posting_size_limit`, merges postings that empty out, and moves only the
vectors a split affects, so query cost stays bounded and recall holds
without a rebuild.

A benchmark shows the effect. 100k vectors of dimension 128 arrive in time
order: the first 10% come from 20 of 200 clusters and the rest from all 200.
An IVF index with 128 lists is trained on the first 10%, as the growing index
is, and SPFRESH is trained on the same 10%. Both then take the rest of the
stream.

| Index | Largest list | Recall@10 | Vectors scanned per query | Time per query |
| --- | --- | --- | --- | --- |
| IVF, nprobe 16 | 3752 | 0.572 | 18,681 | 2.19 ms |
| IVF, nprobe 32 | 3752 | 0.773 | 34,693 | 4.43 ms |
| SPFRESH, nprobe 16 | 256 | 0.995 | at most 4,096 | 0.60 ms |

Without drift (the first 10% drawn from all 200 clusters), IVF reaches 0.992
recall at nprobe 16, so the difference above comes from drift. The IVF here is
a plain k-means IVF written for the benchmark, not Knowhere's `IVF_FLAT_CC`,
and the drift is deliberately strong. Measuring the real growing index on
realistic drift is part of the verification plan.

Sealed segments are rebuilt by compaction, so there SPFRESH mainly competes
with IVF and HNSW on the usual recall, memory and latency trade-offs, and it
is not expected to beat them. Its longer-term value is that postings map
directly onto disk blocks: the SPFresh paper keeps postings on SSD and
updates them in place, which would give Milvus an updatable disk index.
`DISKANN` and `AISAQ` cannot do that today.

If neither the growing-segment case nor an updatable disk index is wanted,
this index is not worth adding. Reviewing this proposal before the code is
how to decide that.

## Background: SPANN and LIRE

- Vectors are grouped into postings. Each posting has a centroid, and the
  centroids form the head index.
- A vector is written to its nearest posting and, subject to the RNG rule, to a
  few more nearby postings (boundary replicas), so queries near a partition
  boundary still find it.
- A query probes the `nprobe` postings with the nearest centroids.
- LIRE keeps postings balanced:
  - Split: a posting longer than `posting_size_limit` is split in two by
    balanced 2-means.
  - Merge: a posting with fewer than `merge_threshold` live vectors is removed
    and its vectors are reinserted.
  - Reassign: after a split, only vectors that may now be closer to another
    posting are checked, using the two necessary conditions from the paper:
    (1) a vector of the split posting whose old centroid was at least as close
    as the new ones, and (2) a vector of a neighboring posting that is closer
    to a new centroid than to its own.
- A one-byte version map per vector (7-bit version plus a delete bit) lets
  stale replicas stay in postings and be skipped at search time and cleaned up
  lazily. Reinserting a vector bumps its version, which invalidates all of its
  old entries at once.
- Split, merge and reassign run in a background local rebuilder, so foreground
  inserts only append.

## Design

### Engine

`internal/core/src/index/vector/spfresh/SpfreshEngine.{h,cpp}` is a
self-contained engine that depends only on the C++ standard library.

- Storage: raw vectors in fixed 4096-row chunks, so growth never moves existing
  rows, plus a per-vector inverse norm (for COSINE) and an atomic version byte.
- Head index: a flat array of centroids scanned exhaustively. A graph head index
  is a follow-up (see below).
- Postings: a list of `(id, version)` entries per posting, each with its own
  mutex. A shared mutex over the head structure is taken shared by searches and
  inserts and exclusively only for the short moment a split or merge swaps
  postings.
- Build: recursive balanced 2-means over the training set produces the initial
  head; vectors are then routed in parallel.
- Insert: ids are dense and allocated under a short append lock. Routing picks
  the nearest posting plus RNG replicas from a candidate pool. The nearest
  posting always takes the vector; replicas are only added to postings under
  the size limit. A posting that goes over the limit is queued for a split.
- Delete: sets the delete bit. Search skips the entry, and a posting whose
  entries are mostly stale is queued for garbage collection.
- Split: snapshot under the shared lock, bisect outside any lock, then swap in
  the two new postings under the exclusive lock, carrying over entries appended
  meanwhile. Oversized halves are split again. Then reassignment runs.
- Reassign moves a vector only on a strict improvement. This avoids ping-pong
  between postings with identical centroids (for example duplicate vectors).
- Serialization: a versioned little-endian format (`SPFRESH1`) with the
  parameters, raw vectors, versions and live posting entries, followed by an
  FNV-1a checksum. Loading checks every count, id and the checksum and rejects
  malformed data.

### Filtered search

Milvus passes scalar filters and deletes to vector indexes as a bitset of ids
to skip. A posting index handles that badly when it only reads the `nprobe`
nearest postings: under a strict filter those postings hold few or no passing
vectors, so recall drops and the result list comes back short. SPFresh handles
filters in two ways, chosen per query:

- Keep probing. When the `nprobe` nearest postings yield fewer than `k`
  passing vectors, the search widens to the next nearest postings (doubling
  the probe count) until `k` pass or every posting has been read. Results are
  only short when fewer than `k` live vectors pass in the whole segment. This
  also covers postings emptied by deletes.
- Direct scan. Before probing, the search checks the filter on 1024 evenly
  spaced ids to estimate how many vectors pass. When the estimate is no more
  than the vectors `nprobe` postings would hold (`nprobe` times
  `posting_size_limit`), it skips the postings and scores every passing live
  vector. That is exact and cheaper than reading postings that are mostly
  filtered out. Range search uses the same direct scan.

This mirrors what Knowhere's own indexes do: IVF keeps probing lists until the
top-k is full, and HNSW falls back to brute force when few vectors pass.

On 100k 128-dimension vectors (L2, default parameters, bulk build, random
filter, 200 queries), recall@10 and filled results at nprobe 16 / 64 / 256:

| Vectors kept | Probing only | With filter handling |
| --- | --- | --- |
| 50% | 0.993 / 0.995 / 0.997 | 0.993 / 0.995 / 1.000 |
| 10% | 0.966 / 0.969 / 0.975 | 0.966 / 1.000 / 1.000 |
| 5% | not run | 0.925 / 1.000 / 1.000 |
| 1% | 0.434 / 0.461 / 0.540, 5.7 to 10 of 10 filled | 1.000, 10 of 10 filled |
| 0.1% | 0.053 / 0.068 / 0.131, 0.5 to 2.2 of 10 filled | 1.000, 10 of 10 filled |

With filter handling every query filled all 10 results, and queries took
0.06 to 0.32 ms except for the wider direct scans at 10% and 5% with nprobe 64
or more (0.6 to 0.7 ms) and the 50% case at nprobe 256 (1.9 ms).

### Knowhere adapter

`internal/core/src/index/vector/spfresh/SpfreshIndexNode.cpp` implements
`knowhere::IndexNode` on top of the engine and registers it with Knowhere's
`IndexFactory` as `SPFRESH` for fp32, with fp16 and bf16 served through
Knowhere's data mock wrapper. Milvus core already registers its own index nodes
this way in tests.

Milvus discovers vector index types and their features from that factory
(`vecindexmgr` through `GetIndexFeatures`), and index parameters are validated
by Knowhere's config checker, so no Go-side checker is needed for the type to
be accepted by `CreateIndex`.

- Train builds the head from the training set; Add routes the vectors and waits
  for the rebuilder, so a serialized index has bounded postings.
- Search and RangeSearch convert Knowhere's bitset into an id filter, so the
  filter handling above applies, and honor cancellation through the
  `OpContext`.
- GetVectorByIds returns the raw vectors (`HasRawData` is true).
- Serialize writes one binary named `SPFRESH`. Deserialize and
  DeserializeFromFile both read it fully into memory. The index does not
  declare the `MMAP` feature.

### Go client

`client/index` gains `SPFRESH`, `NewSPFreshIndex(metric)` with optional
`With...` setters, and `NewSPFreshAnnParam(nprobe)`.

## Parameters

| Parameter | Phase | Default | Range | Meaning |
| --- | --- | --- | --- | --- |
| `posting_size_limit` | build | 256 | 8 to 65536 | A longer posting is split. |
| `merge_threshold` | build | 16 | below half the limit | A posting with fewer live vectors is merged. |
| `replica_count` | build | 4 | 1 to 32 | Postings a vector may be written to. |
| `rng_factor` | build | 1.0 | 0.5 to 4.0 | Strictness of replica pruning. |
| `reassign_range` | build | 64 | 0 to 4096 | Neighboring postings checked after a split. |
| `nprobe` | search, range search | 32 | 1 to 65536 | Postings probed per query. |

Supported metrics: `L2`, `IP` and `COSINE`.

## Compatibility

- The change adds a new index type and touches no existing index, so existing
  collections and indexes are unaffected.
- The serialized format carries its own magic and version so it can evolve.
- Indexes built with `SPFRESH` can only be loaded by builds that include this
  change.

## Alternatives considered

- Implementing the index inside Knowhere. That is the long-term home for a
  production index, but keeping the engine in Milvus core lets it be reviewed
  and evaluated here first. Moving it to Knowhere later only moves the
  registration, not the API.
- Wrapping Microsoft's SPFresh code. It is tied to SPTAG's build system and to
  SPDK for its disk path, which Milvus does not ship.

## Implementation plan

The work lands in three pull requests, each reviewable on its own:

1. This design.
2. The engine: `internal/core/src/index/vector/spfresh/SpfreshEngine.{h,cpp}`
   and its unit tests. It depends only on the C++ standard library and is not
   reachable from Milvus yet.
3. The wiring: the Knowhere adapter that registers `SPFRESH`, its tests, and
   the Go client helpers.

## Limitations and follow-ups

- In memory only. SPFresh's SSD posting store, block controller, and crash
  recovery are not implemented.
- The head index is a flat scan over all centroids. For large indexes this
  should become a graph (for example HNSW) over the centroids.
- Queries in one request run one after another inside the node; Milvus still
  searches segments in parallel. Using Knowhere's search thread pool is a
  follow-up.
- Through Knowhere, the index is built once and then only searched, so the
  in-place update path is exercised by the engine tests but not yet by Milvus.
  Using `SPFRESH` as the growing-segment interim index
  (`queryNode.segcore.interimIndex.denseVectorIndexType`) and passing deletes
  to it is the natural next step and needs changes in segcore.
- Versions are 7 bits. After 128 reinsertions of the same vector an old stale
  entry could look live again; search deduplicates results, so this can only
  cost a little work, never return a vector twice.
- The direct scan checks the filter once per id in the segment. Reading
  Knowhere's bitset directly (for example by skipping whole words of filtered
  ids) would make it cheaper on large segments.
- Replicas are added rarely in practice (about 1.05 entries per vector on the
  benchmarks below) because the RNG rule rejects most candidates.

## Verification

- `SpfreshEngineTest.cpp`: 26 gtest cases covering recall against brute force
  for every metric, empty and growing heads, splits and reassignment under
  drift, deletes and merges, filters (including filters that leave the nearest
  postings empty and filters that 0.1% of vectors pass, which must return the
  exact top-k), range search, raw vector retrieval,
  duplicate vectors, serialization round trips and corrupt input, concurrent
  add, search and delete, background and inline rebuild, and replica bounds.
  The suite also passes under AddressSanitizer, UndefinedBehaviorSanitizer and
  ThreadSanitizer.
- `SpfreshIndexNodeTest.cpp`: the index through Knowhere's factory, covering
  registration for fp32, fp16 and bf16, build, exact search, bitset
  filtering, serialize and reload, raw vector retrieval, range search, and
  rejection of bad parameters and corrupt binaries.
- `client/index/spfresh_test.go`: parameter and search parameter output.
- Benchmark on 100k 128-dimension vectors, L2, default parameters, 4 build
  threads:

| Data | Build | Postings | Recall@10 (nprobe) | Query |
| --- | --- | --- | --- | --- |
| 1000 tight clusters, bulk | 1.1 s | 1207 | 1.000 (8) | 0.17 ms |
| 200 wide clusters, bulk | 1.5 s | 1314 | 0.993 (16), 0.996 (256) | 0.17 ms, 0.54 ms |
| 200 wide clusters, 10% trained then inserted in 10k batches | 2.5 s | n/a | 0.995 to 1.000 (8 to 128) | n/a |

- Planned: compare `SPFRESH` with `IVF_FLAT_CC` as the growing-segment index
  on a time-ordered dataset with real drift, on recall, query latency and
  memory, before proposing it as an interim index option.
- Not yet run: the Knowhere adapter and its test have been compiled against
  the pinned Knowhere and milvus-common headers but not linked or run, and
  there are no end-to-end tests through `CreateIndex` and `Search` yet.
