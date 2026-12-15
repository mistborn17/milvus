# MEP: Topic Clustering, a Distributed, Drift-Aware K-Means Hierarchy over a Whole Collection

- **Created:** 2026-12-13
- **Author(s):** @mistborn17
- **Status:** Draft
- **Component:** Coordinator | DataNode | Proxy
- **Related Issues:** [#24966](https://github.com/milvus-io/milvus/issues/24966) (Support Vector clustering); related: [#29202](https://github.com/milvus-io/milvus/issues/29202), [#27881](https://github.com/milvus-io/milvus/issues/27881)
- **Released:** N/A

## Summary

Topic clustering lets a user ask Milvus for the topics in a collection. Milvus
builds a hierarchy of k-means centroids over **every** vector of one field
("k-means within k-means"), with the number of levels and the number of
topics per level set per collection. Milvus keeps the hierarchy current: as
new segments are flushed, it measures how far the new data has drifted from
the topics and rebuilds the hierarchy when drift passes a threshold.

The build is distributed, as suggested in
[#24966](https://github.com/milvus-io/milvus/issues/24966#issuecomment-1596404601)
("has to be a distributed clustering algorithm", and "can utilize local
clustering info to save computation power"): DataNodes summarize each
segment once into a few hundred weighted local centroids, in parallel, and a
build merges those summaries into the topics without reading a vector again.
Rebuilds, drift checks and changes of levels then cost almost nothing.

This MEP describes the whole feature. This pull request adds the design
alone. The clustering engine (`internal/util/topicclustering`) and the
DataCoord and DataNode wiring follow in two pull requests (see
[Delivery Plan](#delivery-plan)).

## Motivation

Users who store embeddings in Milvus often want to know what the collection
contains: the main themes, the subthemes inside each, how large each one is,
and when new themes appear. Today they have to export vectors and run k-means
outside Milvus, then rerun it on a schedule as data changes. The centroids
Milvus already computes do not answer the question:

- **IVF index centroids** are built per segment, so a collection has many
  unrelated centroid sets. They are tuned to partition the space for search
  recall, not to describe the data, and they live inside index files.
- **Clustering compaction centroids** (vector clustering key) are computed per
  partition and per vchannel. Their number is derived from data size
  (`raw size / segment size`, clamped to `minCentroidsNum..maxCentroidsNum`)
  rather than chosen by the user, they are flat, and the feature is behind the
  experimental `common.enableVectorClusteringKey` flag.

Topic clustering is a separate, read-only derived artifact. It does not change
how data is stored, compacted, indexed or searched.

## Public Interfaces

### Collection properties

Set with `AlterCollectionProperties`; no API change is needed.

| Property | Meaning | Example |
|---|---|---|
| `topic_clustering.enabled` | Turns the feature on for the collection. | `true` |
| `topic_clustering.field` | Vector field to cluster. Optional when the collection has one float vector field. | `embedding` |
| `topic_clustering.levels` | Topics per node at each level, top level first. The number of entries is the number of levels (1 to 4). | `32,8` |
| `topic_clustering.drift_ratio` | Rebuild when the mean distance of new vectors to their leaf topic exceeds this multiple of the fit-time mean. Must be greater than 1. Default `1.2`. | `1.3` |

`32,8` builds 32 top-level topics and splits each into up to 8 subtopics. A
level can have fewer topics than asked when the data under a parent does not
support that many. Limits: at most 4 levels, 2 to 4096 topics per level, at
most 2^20 leaf topics.

```mermaid
flowchart TD
    C["Collection<br/>every vector of the field"]
    C --> A["Topic 1"]
    C --> B["Topic 2"]
    C --> D["Topic 3"]
    A --> A1["Topic 1.1"]
    A --> A2["Topic 1.2"]
    B --> B1["Topic 2.1"]
    B --> B2["Topic 2.2"]
    D --> D1["Topic 3.1"]
```

*`levels = 3,2`: three top-level topics, each split into up to two
subtopics. Topic 3 got one subtopic because its data did not support two.
Every topic records its centroid, vector count and mean distance.*

Changing `levels` triggers a rebuild from the existing segment summaries.
Changing `field`, or the metric of the field's index, summarizes every segment
again first. Setting `enabled` to `false` stops all work for the collection;
existing results are garbage-collected.

### Reading the topics

- **With the wiring (delivery step 3):** `GET /_dc/topics?collection_id=<id>` on the proxy HTTP server,
  behind the same privilege as the other DataCoord diagnostic routes. Returns
  the hierarchy as JSON: for each topic its centroid, vector count and mean
  distance, its children, plus the version, build time, baseline distance and
  current drift score.
- **Delivery step 4:** a public `DescribeTopics` RPC in milvus-proto and the SDKs, with
  the same content, and optionally `level` and `max_depth` arguments to return
  a slice of a large tree.

### Configuration (milvus.yaml)

| Key | Default | Meaning |
|---|---|---|
| `dataCoord.topicClustering.enable` | `true` | Cluster-wide switch. |
| `dataCoord.topicClustering.checkInterval` | `300` (s) | How often DataCoord looks for segments to summarize and topics to build. |
| `dataCoord.topicClustering.minDriftSamples` | `10000` | Vectors from new segments scored against the topics before their drift is judged. |
| `dataCoord.topicClustering.minRebuildInterval` | `3600` (s) | Smallest gap between two drift rebuilds of one collection. |
| `dataCoord.topicClustering.maxConcurrentTasks` | `8` | Summarize and build tasks running at once, cluster-wide. |
| `dataCoord.topicClustering.sampleSize` | `65536` | Vectors a segment summary keeps in memory to seed k-means++. |
| `dataCoord.topicClustering.epochs` | `3` | Mini-batch passes over a segment when summarizing it, and Lloyd iterations per level when building. |
| `dataCoord.topicClustering.batchSize` | `4096` | Vectors per mini-batch, and per read batch on the DataNode. |
| `dataCoord.topicClustering.rowsPerPoint` | `1024` | Rows one summary point stands for; a segment keeps 2 to 4096 points. |
| `dataCoord.topicClustering.summarizeTaskRows` | `2000000` | Rows one summarize task reads at most, so a collection's segments spread over DataNodes. |
| `dataCoord.topicClustering.maxBuildPoints` | `262144` | Summary points one build merges at most; `rowsPerPoint` grows for collections that would pass it. |
| `dataCoord.slot.topicClusteringTaskSlotUsage` | `8` | DataNode slots a summarize or build task takes. |

The engine settings live under `dataCoord` because the coordinator sends
them with each task, so every DataNode uses the same values.

### Metrics

- `milvus_datacoord_topic_clustering_builds_total{collection_id, reason}`
  where reason is `initial`, `drift`, `config_change`.
- `milvus_datacoord_topic_clustering_drift_score{collection_id}`.
- `milvus_datanode_topic_clustering_task_duration_seconds{task_type, status}`
  where task_type is `summarize` or `build` and status is `success` or `fail`.

## Design Details

### Overview

```mermaid
flowchart LR
    subgraph DC["DataCoord"]
        I["TopicClusteringInspector<br/>every checkInterval"]
    end
    subgraph DNs["DataNodes, in parallel"]
        S1["summarize task<br/>segments 1..k"]
        S2["summarize task<br/>segments k..m"]
        B["build task<br/>weighted hierarchical k-means"]
    end
    subgraph OS["Object storage"]
        BL[("segment binlogs")]
        SUM[("one summary per segment<br/>mean, count, SSE per point")]
        H[("hierarchy.json")]
    end
    P["Proxy<br/>GET /_dc/topics"]
    I -- plans --> S1
    I -- plans --> S2
    I -- plans --> B
    BL -- read once --> S1
    BL -- read once --> S2
    S1 -- writes --> SUM
    S2 -- writes --> SUM
    S1 -. drift score of new segments .-> I
    SUM -- reads, no vectors --> B
    B -- writes --> H
    H --> P
```

Each segment is read once in its life, by a summarize task that runs next to
other summarize tasks on any DataNode. Everything after that (builds,
rebuilds after drift, a change of levels, drift checks) works on summaries,
which are about `rowsPerPoint` times smaller than the vectors.

### Clustering engine (`internal/util/topicclustering`)

Pure Go, storage agnostic. Vectors are streamed through a `VectorSource`
(`Dim()`, `Scan(ctx, fn)`), which may be scanned several times, so the engine
never holds a segment in memory.

```mermaid
flowchart LR
    subgraph SUMM["Summarize, once per segment"]
        direction TB
        R["segment<br/>n vectors"] --> K["k-means++ seeds<br/>on a sample"]
        K --> MB["mini-batch k-means<br/>epochs passes"]
        MB --> F["final pass<br/>mean, count, SSE per point"]
        F --> PT["summary<br/>p = n / rowsPerPoint points"]
    end
    subgraph BUILD["Build, from all summaries"]
        direction TB
        ALL["points of every segment<br/>weighted by count"] --> L1["weighted k-means<br/>level 1"]
        L1 --> L2["weighted k-means<br/>inside each parent, level 2..L"]
        L2 --> RT["route points to leaves<br/>counts, mean distances, baseline"]
    end
    PT --> ALL
```

*A segment is read once and reduced to `p` weighted points. Builds,
rebuilds and changes of levels then work on the points alone.*

**Summarize (per segment).** `Summarize` reduces one segment to `p` weighted
points, `p = rows / rowsPerPoint` clamped to 2..4096:

1. Seed `p` centroids with k-means++ on a reservoir sample of `sampleSize`
   vectors.
2. Refine them with `epochs` passes of mini-batch k-means (Sculley 2010) over
   every vector of the segment, with a per-centroid learning rate of 1/count.
3. A final pass assigns each vector to its nearest centroid and records, per
   centroid, the exact mean `m`, count `n` and, for L2, the sum of squared
   distances to the mean (SSE). Empty centroids are dropped. A segment with
   no more than `p` vectors keeps each vector as a point of count 1.

These moments make the merge exact for the points as a whole: for L2, the
mean squared distance of a point's vectors to any centroid `c` is
`|m - c|^2 + SSE/n`; for COSINE, `m` is the mean of the normalized vectors and
the mean distance to `c` is `1 - m . c`. Summaries are small binary objects
(a header, then count, SSE and mean per point) with a magic and a version.

**Build (from summaries).** `FitSummaries` builds the hierarchy breadth first
from the points of every segment, weighting each point by its count:

1. For each parent, seed its children with k-means++ weighted by count.
2. Run `epochs` iterations of weighted Lloyd k-means over the parent's
   points (normalized centroids for COSINE). Children that get no point are
   dropped.
3. A final pass routes every point to its leaf and records, for every topic,
   the vector count and the mean distance to its centroid, using the moments
   above, and the overall mean distance of each vector to its leaf topic (the
   drift baseline).

The approximation is that all vectors of one point go to the same topic.
Since a point stands for about `rowsPerPoint` similar vectors of one
segment, this matters only for topics much finer than a point. On planted
nested clusters, a build from summaries reaches the same purity as a build
over the raw vectors (top level > 0.99, leaves > 0.95), and the baseline it
records matches the mean leaf distance measured over the raw vectors.

**Cost.** Summarizing a segment of `n` rows costs about
`n * p * dim * (epochs + 2)` distance operations, once per segment, spread
over every DataNode that has free slots. A build costs
`P * dim * (k_1 + ... + k_L) * epochs` for `P` summary points, with no I/O
beyond the summaries: for 1B vectors and the default `maxBuildPoints`, `P`
is 262,144, under a minute of CPU for `levels = 64,16` at 768 dimensions. Memory: a summarize task holds one batch,
the sample and its points; a build holds `P * dim * 4` bytes of points (805
MB at 768 dimensions, 134 MB at 128) plus the topics.

**Drift.** `ScoreSummary` scores the summary of a new segment against the
current hierarchy, giving its vector count and the sum of distances to the
leaves. `DriftScore` divides the mean by the baseline. A score near 1 means
the topics still describe the data; a new theme or a shift in an existing one
raises it. Scoring uses the summary the segment needs anyway, so a drift
check reads nothing extra.

Metrics: `L2` (squared euclidean) and `COSINE` (spherical k-means: vectors
and centroids normalized). Fields indexed with `IP` are clustered as
`COSINE`, since raw inner product has no well-defined centroid. Only
`FloatVector` is supported at first; `Float16Vector` and `BFloat16Vector` can
be converted to float32 when read. Raw vectors are read from the binlogs, so
the index type of the field does not matter.

The hierarchy is serialized as versioned JSON (`format_version`) and checked
on load (dimensions, depth). `Fit`, the breadth-first mini-batch build over
raw vectors, does the per-segment step of `Summarize` (one level of `p`
centroids) and is the reference the summary build is tested against.

### DataCoord: `TopicClusteringInspector`

A new inspector, started with the other DataCoord inspectors, runs every
`checkInterval`:

1. List collections whose properties enable topic clustering
   (`ParseCollectionProperties`). Invalid properties are rejected when they
   are set (see Proxy validation below), so the inspector only logs and skips.
2. For each collection, plan from its `TopicClusteringInfo` meta:
   - **Summaries.** Every healthy segment without a summary, and not already
     in a running task, is summarized. Segments are packed in ID order into
     tasks of at most `summarizeTaskRows` rows, so a large collection becomes
     many tasks that the scheduler spreads over DataNodes. While a hierarchy
     is current, the new segments it does not cover are also scored in the
     same task. Compaction results whose inputs were all covered are not new
     data: they are summarized but not scored.
   - **Build.** Once every segment has a summary and no task of the
     collection runs, a build merges them when there is no hierarchy yet
     (`initial`), when the settings changed (`config_change`), or when a
     rebuild is pending and `minRebuildInterval` has passed since the last
     build (`drift`).
3. Drift results add up across summarize tasks until `minDriftSamples`
   vectors are scored. Then a score above `drift_ratio` marks the hierarchy
   for rebuild; otherwise the scored segments become covered. The score is
   published as a metric either way.

The life of one collection's topics:

```mermaid
stateDiagram-v2
    [*] --> Summarizing: topic_clustering.enabled
    Summarizing --> Building: every segment has a summary
    Building --> Current: hierarchy and meta saved
    Current --> Scoring: new segments flushed
    Scoring --> Current: drift at or below drift_ratio
    Scoring --> RebuildPending: drift above drift_ratio
    RebuildPending --> Building: minRebuildInterval passed
    Current --> Building: levels changed
    Current --> Summarizing: field or metric changed
    Current --> [*]: disabled or collection dropped
    note left of Scoring
        New segments are summarized and scored in the same task.
        Scores add up until minDriftSamples vectors.
    end note
```

Summaries are stored per summary key (`field/metric/dim`). The levels are
not part of the key, so a change of levels rebuilds from the same summaries.
A new key removes the old summaries once no task of the collection runs.
Summaries of segments that compaction or a drop removed are deleted, except
while a build, which reads them, runs.

At most `maxConcurrentTasks` tasks run across the cluster. A failed task
backs its collection off: the wait starts at `checkInterval`, doubles with
each failure in a row, and stops growing at `minRebuildInterval`.

Tasks go through the existing global task scheduler, so they get DataNode
slot accounting, retries and node failover like analyze and stats tasks. A
task's memory estimate follows its kind: batch, sample and points for a
summarize task, all summary points and topics for a build.

### DataNode: task execution

A new task type with two kinds:

- **Summarize:** for each segment of the task, a `VectorSource` reads the
  clustering field (and the primary key and timestamp, to apply deletes)
  through the compactors' record readers, which cover every storage version,
  with column projection. Rows deleted by the segments' own delta logs are
  skipped; deletes still held in L0 segments count once L0 compaction applies
  them. Rows past the collection TTL are not filtered: compaction removes
  them. The task writes one summary per segment, and returns the vector count
  and distance sum of the segments it was asked to score.
- **Build:** reads the summaries of the given segments, runs `FitSummaries`
  and writes the hierarchy to object storage. It reads no segment.

The DataNode keeps a finished or failed task until DataCoord drops it, or
for 30 minutes without a query, so a DataCoord that restarted does not leave
tasks behind. A task that DataCoord sends again with a new version replaces
the earlier attempt.

One round, end to end:

```mermaid
sequenceDiagram
    participant DC as DataCoord inspector
    participant E as etcd
    participant SCH as Task scheduler
    participant DN as DataNode
    participant OS as Object storage
    DC->>E: read TopicClusteringInfo
    DC->>SCH: summarize tasks, up to summarizeTaskRows each
    SCH->>DN: run on free slots
    DN->>OS: read binlogs of the segments
    DN->>OS: write one summary per segment
    DN-->>DC: vector count and distance sum of scored segments
    DC->>E: save summarized segments and pending drift
    Note over DC: every segment has a summary
    DC->>SCH: build task
    SCH->>DN: run
    DN->>OS: read summaries
    DN->>OS: write hierarchy.json
    DN-->>DC: topics and baseline distance
    DC->>E: new version becomes current, one write
```

### Persistence

- Hierarchies: `{rootPath}/topic_stats/{collectionID}/{fieldID}/{version}/hierarchy.json`.
- Summaries: `{rootPath}/topic_stats/{collectionID}/summaries/{field}/{metric}/{dim}/{segmentID}`.
- Meta (etcd, through the DataCoord catalog): one `Info` per collection
  (settings, version, hierarchy path, covered segment IDs, vector count,
  baseline distance, last drift score and time, rebuild pending, build time
  and reason, topic count, previous and retired paths, summary key and the
  summarized segment IDs, and the drift seen since the last judgement) and
  one `Task` per running summarize or build task, so a DataCoord restart
  picks tasks up again.
- A new version becomes current only after its file is written and its meta
  is saved in one catalog write; readers always see a complete hierarchy.
- GC keeps the current and previous versions and removes the rest, removes
  the summaries of segments that are gone, and removes everything when the
  collection is dropped or the feature disabled.

### Proxy

- Validates `topic_clustering.*` properties in `CreateCollection` and
  `AlterCollectionProperties` (set and delete) with `ValidateCollection` and
  `ValidateChange`: the values parse, and the field exists and is a float
  vector field. An alter that touches no `topic_clustering.*` key is not
  checked.
- Serves the read route (step 3) and RPC (step 4), forwarding to DataCoord.

### Replication (CDC)

The hierarchy is derived from data, like index files, so each cluster builds
its own and the state is kept local to each cluster. The collection
properties that configure it already replicate through `AlterCollection`.
Summaries and builds use fixed seeds, but a secondary can see segments in a
different layout, so its topics may differ slightly from the primary's.

### Failure cases

- Task failure or DataNode loss: the scheduler retries; the previous version
  stays current. A summarize task whose segment was compacted away fails and
  is planned again with the segments of the time.
- Memory does not grow with the collection: a summarize task is bounded by
  `sampleSize`, the batch size and 4096 points, and a build by
  `maxBuildPoints`.
- Very small collections: a level never gets more topics than distinct
  vectors; empty topics are dropped.

## Compatibility, Deprecation, and Migration Plan

- Disabled unless a collection sets `topic_clustering.enabled=true`; no
  effect on existing deployments.
- No change to data, index or segment formats. New meta keys and a new
  object-storage prefix only.
- Older versions ignore the properties. On rollback, the meta keys and
  `topic_stats/` objects are left unused and can be removed.
- The JSON hierarchy carries `format_version` so it can evolve.

## Test Plan

- **Unit (engine):** the engine recovers planted nested clusters (top-level
  purity > 0.99, leaf purity > 0.95 on synthetic data), both from raw vectors
  and from per-segment summaries; the baseline a build from summaries
  records matches the mean leaf distance of the raw vectors; summary moments (mean, count, SSE) are
  exact; supports 1 to 4 levels and short paths, fewer vectors than topics,
  cosine on vectors of very different lengths, small sample budgets, context
  cancellation and bad input; drift scores held-out data near 1 and shifted
  data above the ratio, from raw vectors and from summaries; property
  parsing; serialization round trips and corrupt-input checks for
  hierarchies and summaries.
- **Unit (wiring):** inspector decisions (summaries packed into tasks, drift
  scored with summaries and added up to `minDriftSamples`, initial build,
  rebuild on drift, rate limit, levels change reusing summaries, metric
  change summarizing again, disable), meta save and version switch, GC of
  versions and summaries, DataNode summarize and build tasks with deletes
  and multiple segments.
- **Integration:** create a collection, insert two groups of themes, enable
  topic clustering, wait for the build and check the hierarchy; insert a new
  theme, check that drift triggers a rebuild that contains it.
- **Performance:** summarize throughput per DataNode and build time for 10M x
  768 with `levels = 64,16`; leaf purity against a raw-vector build as
  `rowsPerPoint` grows, to set its default.
- **Failure injection:** kill a DataNode during a summarize task and during a
  build; restart DataCoord with tasks in flight.

## Rejected Alternatives

- **Expose IVF centroids:** per segment, tuned for search, and inside index
  files; they do not describe the collection.
- **Expose clustering compaction centroids:** flat, per partition and
  vchannel, sized by data volume rather than chosen, and behind an
  experimental flag.
- **K-means on a sample outside Milvus:** does not see the whole data, and
  every user has to schedule rebuilds and drift checks themselves.
- **Recursive full k-means per node:** needs the vectors of each node in
  memory or a pass per node; the breadth-first mini-batch design needs one
  pass per level.
- **One build task that scans the whole collection:** the first version of
  this design. It runs on one DataNode, reads every vector `L * (epochs + 2)`
  times for `L` levels, and does it again on every rebuild and change of
  levels. Summaries spread the reading over the cluster, read each segment
  once, and make rebuilds cheap.
- **Reuse IVF index centroids as segment summaries:** they are local
  clustering information that already exists, but only for IVF indexes, with
  no per-list error, and inside index files. A later version can read them
  as summaries where present.
- **Reuse the C++ analyze task (Knowhere k-means):** flat only, and loads its
  training data into memory. The engine can move to C++ later behind the
  same task interface if build time matters.

## Delivery Plan

1. This MEP alone, for review of the design.
2. The clustering engine with tests (`internal/util/topicclustering`):
   raw-vector `Fit`, per-segment `Summarize`, `FitSummaries`, drift scoring
   and the summary format. No behavior change on its own.
3. DataCoord inspector, DataNode summarize and build tasks, meta and GC,
   proxy property validation, the read HTTP route, settings and metrics.
   Integration tests follow.
4. Public `DescribeTopics` RPC and SDK support.

## References

- Discussion of a distributed design in
  [#24966](https://github.com/milvus-io/milvus/issues/24966#issuecomment-1596404601).
- D. Sculley, "Web-Scale K-Means Clustering", WWW 2010.
- D. Arthur and S. Vassilvitskii, "k-means++: The Advantages of Careful
  Seeding", SODA 2007.
- S. Guha, A. Meyerson, N. Mishra, R. Motwani and L. O'Callaghan,
  "Clustering Data Streams: Theory and Practice", IEEE TKDE 2003 (clustering
  weighted local centers).
- Clustering compaction: `internal/datacoord/compaction/task/clustering.go`.
