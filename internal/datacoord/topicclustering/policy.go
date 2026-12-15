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

package topicclustering

import (
	"fmt"
	"sort"
	"time"

	"google.golang.org/protobuf/proto"

	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// Params are the dataCoord.topicClustering settings, read once per round.
type Params struct {
	Enable             bool
	CheckInterval      time.Duration
	MinDriftSamples    int64
	MinRebuildInterval time.Duration
	MaxConcurrentTasks int
	SampleSize         int64
	Epochs             int64
	BatchSize          int64
	TaskSlot           int64
	RowsPerPoint       int64
	SummarizeTaskRows  int64
	MaxBuildPoints     int64
}

// ParamsFromTable reads Params from the param table.
func ParamsFromTable() Params {
	cfg := &paramtable.Get().DataCoordCfg
	return Params{
		Enable:             cfg.TopicClusteringEnable.GetAsBool(),
		CheckInterval:      cfg.TopicClusteringCheckInterval.GetAsDuration(time.Second),
		MinDriftSamples:    cfg.TopicClusteringMinDriftSamples.GetAsInt64(),
		MinRebuildInterval: cfg.TopicClusteringMinRebuildInterval.GetAsDuration(time.Second),
		MaxConcurrentTasks: cfg.TopicClusteringMaxConcurrentTasks.GetAsInt(),
		SampleSize:         cfg.TopicClusteringSampleSize.GetAsInt64(),
		Epochs:             cfg.TopicClusteringEpochs.GetAsInt64(),
		BatchSize:          cfg.TopicClusteringBatchSize.GetAsInt64(),
		TaskSlot:           cfg.TopicClusteringTaskSlotUsage.GetAsInt64(),
		RowsPerPoint:       cfg.TopicClusteringRowsPerPoint.GetAsInt64(),
		SummarizeTaskRows:  cfg.TopicClusteringSummarizeTaskRows.GetAsInt64(),
		MaxBuildPoints:     cfg.TopicClusteringMaxBuildPoints.GetAsInt64(),
	}
}

// Target is a collection that has topic clustering turned on, with the
// settings its hierarchy must be built with.
type Target struct {
	Collection CollectionView
	Settings   *topicclusteringpb.Settings
	DriftRatio float64
}

// ResolveTarget reads the topic clustering properties of a collection.
// It returns nil and no error when topic clustering is off.
func ResolveTarget(coll CollectionView, indexMetric func(fieldID int64) string) (*Target, error) {
	cfg, err := engine.ParseCollectionProperties(coll.Properties)
	if err != nil {
		return nil, err
	}
	if !cfg.Enabled {
		return nil, nil
	}
	field, dim, err := engine.ResolveField(coll.Schema, cfg.FieldName)
	if err != nil {
		return nil, err
	}
	metric, err := engine.MetricFor(indexMetric(field.GetFieldID()))
	if err != nil {
		return nil, err
	}
	levels := make([]int32, len(cfg.Branching))
	for i, k := range cfg.Branching {
		levels[i] = int32(k)
	}
	return &Target{
		Collection: coll,
		Settings: &topicclusteringpb.Settings{
			FieldId: field.GetFieldID(),
			Metric:  string(metric),
			Levels:  levels,
			Dim:     int64(dim),
		},
		DriftRatio: cfg.DriftRatio,
	}, nil
}

// Coverage splits the segments of a collection into those the current
// hierarchy already accounts for and the new ones. A segment is accounted
// for when it was built or checked, or when every segment it was compacted
// from was: compaction moves rows without adding any.
//
// covered is returned sorted and holds only segments in segments, so the
// set kept in meta does not grow with dropped segments.
func Coverage(coveredIDs []int64, segments []SegmentView) (covered []int64, uncovered []SegmentView) {
	set := make(map[int64]struct{}, len(coveredIDs))
	for _, id := range coveredIDs {
		set[id] = struct{}{}
	}
	isCovered := func(s SegmentView) bool {
		if _, ok := set[s.ID]; ok {
			return true
		}
		if len(s.CompactionFrom) == 0 {
			return false
		}
		for _, from := range s.CompactionFrom {
			if _, ok := set[from]; !ok {
				return false
			}
		}
		return true
	}
	for _, s := range segments {
		if isCovered(s) {
			covered = append(covered, s.ID)
		} else {
			uncovered = append(uncovered, s)
		}
	}
	sort.Slice(covered, func(i, j int) bool { return covered[i] < covered[j] })
	return covered, uncovered
}

// Decision is one task the inspector should schedule.
type Decision struct {
	Type       topicclusteringpb.TaskType
	Reason     topicclusteringpb.BuildReason
	SegmentIDs []int64
	Rows       int64
	// Summarize: the segments to score for drift, and the points to keep
	// per segment.
	ScoreSegmentIDs []int64
	SummaryPoints   map[int64]int64
	// Build: summary points the build merges.
	TotalPoints int64
}

// Failure is the backoff state of a collection whose last task failed.
type Failure struct {
	Count int
	At    time.Time
}

// Backoff returns how long to wait after count failures in a row: the
// check interval doubled for each failure, capped at the rebuild interval.
func (p Params) Backoff(count int) time.Duration {
	if count <= 0 {
		return 0
	}
	wait := p.CheckInterval
	for i := 1; i < count && wait < p.MinRebuildInterval; i++ {
		wait *= 2
	}
	if p.MinRebuildInterval > 0 && wait > p.MinRebuildInterval {
		wait = p.MinRebuildInterval
	}
	return wait
}

func segmentIDsAndRows(segments []SegmentView) ([]int64, int64) {
	ids := make([]int64, 0, len(segments))
	var rows int64
	for _, s := range segments {
		ids = append(ids, s.ID)
		rows += s.NumRows
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	return ids, rows
}

// SummaryKey names what a summary depends on: the field, the metric and the
// dimension. The levels do not matter, so a change of levels reuses every
// summary.
func SummaryKey(s *topicclusteringpb.Settings) string {
	return fmt.Sprintf("%d/%s/%d", s.GetFieldId(), s.GetMetric(), s.GetDim())
}

// SummaryPoints returns the points to keep for a segment of rows rows in a
// collection of total rows: one per RowsPerPoint rows, more rows per point
// when the collection would otherwise pass MaxBuildPoints, and between 2
// and the engine's limit.
func (p Params) SummaryPoints(rows, total int64) int64 {
	per := max(p.RowsPerPoint, 1)
	if p.MaxBuildPoints > 0 {
		per = max(per, ceilDiv(total, p.MaxBuildPoints))
	}
	return min(max(ceilDiv(rows, per), 2), engine.MaxBranching)
}

func ceilDiv(a, b int64) int64 {
	return (a + b - 1) / b
}

// Decide returns the tasks one collection needs now. active holds the
// collection's tasks that are still running.
//
// Every healthy segment is summarized once, in tasks of at most
// SummarizeTaskRows rows that the scheduler spreads over DataNodes. While a
// hierarchy is current, segments it does not cover are also scored against
// it, which is the drift check. A build waits until every segment has a
// summary and no task of the collection runs, then merges the summaries.
func Decide(now time.Time, p Params, target *Target, info *topicclusteringpb.Info, segments []SegmentView, failure Failure, active []*topicclusteringpb.Task) []Decision {
	if failure.Count > 0 && now.Before(failure.At.Add(p.Backoff(failure.Count))) {
		return nil
	}
	inflight := make(map[int64]bool)
	for _, t := range active {
		if t.GetType() == topicclusteringpb.TaskType_TaskTypeBuild {
			return nil
		}
		for _, id := range t.GetSegmentIds() {
			inflight[id] = true
		}
	}
	key := SummaryKey(target.Settings)
	summarized := make(map[int64]bool)
	if info.GetSummaryKey() == key {
		for _, id := range info.GetSummarizedSegmentIds() {
			summarized[id] = true
		}
	}
	_, total := segmentIDsAndRows(segments)
	hasHierarchy := info.GetHierarchyPath() != ""
	current := hasHierarchy && proto.Equal(info.GetSettings(), target.Settings)

	var pending []SegmentView
	for _, s := range segments {
		if !summarized[s.ID] && !inflight[s.ID] {
			pending = append(pending, s)
		}
	}
	if len(pending) > 0 {
		score := make(map[int64]bool)
		if current && !info.GetRebuildPending() {
			_, uncovered := Coverage(info.GetCoveredSegmentIds(), pending)
			for _, s := range uncovered {
				score[s.ID] = true
			}
		}
		return summarizeDecisions(p, pending, total, score)
	}
	if len(inflight) > 0 || total == 0 {
		return nil
	}

	var reason topicclusteringpb.BuildReason
	switch {
	case !hasHierarchy:
		reason = topicclusteringpb.BuildReason_BuildReasonInitial
	case !current:
		reason = topicclusteringpb.BuildReason_BuildReasonConfigChange
	case info.GetRebuildPending():
		if now.Before(time.UnixMilli(info.GetBuildTime()).Add(p.MinRebuildInterval)) {
			return nil
		}
		reason = topicclusteringpb.BuildReason_BuildReasonDrift
	default:
		return nil
	}
	ids, rows := segmentIDsAndRows(segments)
	var points int64
	for _, s := range segments {
		points += p.SummaryPoints(s.NumRows, total)
	}
	return []Decision{{Type: topicclusteringpb.TaskType_TaskTypeBuild, Reason: reason, SegmentIDs: ids, Rows: rows, TotalPoints: points}}
}

// summarizeDecisions packs the segments, in ID order, into tasks of at most
// SummarizeTaskRows rows. A segment larger than that gets a task alone.
func summarizeDecisions(p Params, segments []SegmentView, total int64, score map[int64]bool) []Decision {
	sort.Slice(segments, func(i, j int) bool { return segments[i].ID < segments[j].ID })
	var out []Decision
	var cur *Decision
	for _, s := range segments {
		if cur == nil || (p.SummarizeTaskRows > 0 && cur.Rows+s.NumRows > p.SummarizeTaskRows) {
			out = append(out, Decision{Type: topicclusteringpb.TaskType_TaskTypeSummarize, SummaryPoints: make(map[int64]int64)})
			cur = &out[len(out)-1]
		}
		cur.SegmentIDs = append(cur.SegmentIDs, s.ID)
		cur.Rows += s.NumRows
		cur.SummaryPoints[s.ID] = p.SummaryPoints(s.NumRows, total)
		if score[s.ID] {
			cur.ScoreSegmentIDs = append(cur.ScoreSegmentIDs, s.ID)
		}
	}
	return out
}

// RawBytes estimates the vector bytes a task holds in memory on the
// DataNode. A summarize task holds one batch, the k-means++ sample and the
// points of the segment it is on; a build holds every summary point and the
// topics.
func RawBytes(p Params, t *topicclusteringpb.Task) int64 {
	s := t.GetSettings()
	vec := s.GetDim() * 4
	if t.GetType() == topicclusteringpb.TaskType_TaskTypeBuild {
		var centroids int64
		level := int64(1)
		for _, k := range s.GetLevels() {
			level *= int64(k)
			centroids += level
		}
		return (t.GetTotalSummaryPoints() + centroids) * vec
	}
	var points int64
	for _, n := range t.GetSummaryPoints() {
		points = max(points, n)
	}
	return (p.BatchSize + p.SampleSize + points) * vec
}
