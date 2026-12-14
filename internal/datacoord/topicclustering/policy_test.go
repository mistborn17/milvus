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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

func testParams() Params {
	return Params{
		Enable:             true,
		CheckInterval:      time.Minute,
		MinDriftSamples:    100,
		MinRebuildInterval: time.Hour,
		MaxConcurrentTasks: 2,
		SampleSize:         1000,
		Epochs:             2,
		BatchSize:          100,
		TaskSlot:           4,
		RowsPerPoint:       16,
		SummarizeTaskRows:  200,
	}
}

func testTarget(t *testing.T, levels string) *Target {
	target, err := ResolveTarget(CollectionView{ID: 1, Schema: testSchema(), Properties: enabledProps(levels)},
		func(int64) string { return "" })
	require.NoError(t, err)
	require.NotNil(t, target)
	return target
}

func TestResolveTarget(t *testing.T) {
	none := func(int64) string { return "" }
	target, err := ResolveTarget(CollectionView{ID: 1, Schema: testSchema()}, none)
	require.NoError(t, err)
	assert.Nil(t, target)

	target, err = ResolveTarget(CollectionView{ID: 1, Schema: testSchema(), Properties: map[string]string{
		engine.PropEnabled: "true", engine.PropLevels: "8, 4", engine.PropDriftRatio: "1.5",
	}}, func(fieldID int64) string {
		assert.Equal(t, int64(101), fieldID)
		return "ip"
	})
	require.NoError(t, err)
	assert.Equal(t, int64(101), target.Settings.GetFieldId())
	assert.Equal(t, "IP", target.Settings.GetMetric())
	assert.Equal(t, []int32{8, 4}, target.Settings.GetLevels())
	assert.Equal(t, int64(4), target.Settings.GetDim())
	assert.Equal(t, 1.5, target.DriftRatio)

	_, err = ResolveTarget(CollectionView{ID: 1, Schema: testSchema(), Properties: enabledProps("1")}, none)
	assert.Error(t, err)
	_, err = ResolveTarget(CollectionView{ID: 1, Schema: testSchema(), Properties: enabledProps("4")}, func(int64) string { return "HAMMING" })
	assert.Error(t, err)
}

func TestCoverage(t *testing.T) {
	covered, uncovered := Coverage([]int64{1, 2, 3, 9}, []SegmentView{
		rows(1, 10),
		rows(4, 10, 2, 3), // compacted from covered segments
		rows(5, 10, 3, 7), // one input was never covered
		rows(6, 10),       // new
	})
	assert.Equal(t, []int64{1, 4}, covered)
	require.Len(t, uncovered, 2)
	assert.Equal(t, int64(5), uncovered[0].ID)
	assert.Equal(t, int64(6), uncovered[1].ID)
}

func TestBackoff(t *testing.T) {
	p := testParams()
	assert.Equal(t, time.Duration(0), p.Backoff(0))
	assert.Equal(t, time.Minute, p.Backoff(1))
	assert.Equal(t, 2*time.Minute, p.Backoff(2))
	assert.Equal(t, 32*time.Minute, p.Backoff(6))
	assert.Equal(t, time.Hour, p.Backoff(7))
	assert.Equal(t, time.Hour, p.Backoff(100))
}

func TestSummaryPoints(t *testing.T) {
	p := testParams()
	assert.Equal(t, int64(5), p.SummaryPoints(80, 1000), "one point per 16 rows")
	assert.Equal(t, int64(2), p.SummaryPoints(1, 1000), "at least two")
	assert.Equal(t, int64(engine.MaxBranching), p.SummaryPoints(1<<40, 1<<40), "at most the engine's limit")
	p.MaxBuildPoints = 10
	assert.Equal(t, int64(3), p.SummaryPoints(250, 1000), "more rows per point to stay under the build limit")
	p.RowsPerPoint = 0
	p.MaxBuildPoints = 0
	assert.Equal(t, int64(7), p.SummaryPoints(7, 1000))
	assert.Equal(t, "101/COSINE/4", SummaryKey(&topicclusteringpb.Settings{FieldId: 101, Metric: "COSINE", Dim: 4, Levels: []int32{3}}))
}

func TestDecide(t *testing.T) {
	p := testParams()
	now := time.UnixMilli(10_000_000_000)
	target := testTarget(t, "4,2")
	key := SummaryKey(target.Settings)
	segs := []SegmentView{rows(2, 70), rows(1, 50), rows(3, 100)}

	assert.Empty(t, Decide(now, p, target, nil, nil, Failure{}, nil), "no segments, nothing to do")

	// Every segment is summarized first, in tasks of at most 200 rows.
	d := Decide(now, p, target, nil, segs, Failure{}, nil)
	require.Len(t, d, 2)
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeSummarize, d[0].Type)
	assert.Equal(t, []int64{1, 2}, d[0].SegmentIDs)
	assert.Equal(t, int64(120), d[0].Rows)
	assert.Equal(t, map[int64]int64{1: 4, 2: 5}, d[0].SummaryPoints)
	assert.Empty(t, d[0].ScoreSegmentIDs, "no hierarchy to score against")
	assert.Equal(t, []int64{3}, d[1].SegmentIDs)

	assert.Empty(t, Decide(now, p, target, nil, segs, Failure{Count: 1, At: now.Add(-30 * time.Second)}, nil), "backing off after a failure")
	assert.Len(t, Decide(now, p, target, nil, segs, Failure{Count: 1, At: now.Add(-2 * time.Minute)}, nil), 2, "backoff over")

	// Segments in flight are not planned twice, and the build waits for them.
	running := []*topicclusteringpb.Task{{Type: topicclusteringpb.TaskType_TaskTypeSummarize, SegmentIds: []int64{1, 2}}}
	d = Decide(now, p, target, nil, segs, Failure{}, running)
	require.Len(t, d, 1)
	assert.Equal(t, []int64{3}, d[0].SegmentIDs)
	summarized := &topicclusteringpb.Info{SummaryKey: key, SummarizedSegmentIds: []int64{3}}
	assert.Empty(t, Decide(now, p, target, summarized, segs, Failure{}, running))
	assert.Empty(t, Decide(now, p, target, summarized, segs, Failure{},
		[]*topicclusteringpb.Task{{Type: topicclusteringpb.TaskType_TaskTypeBuild}}), "nothing runs beside a build")

	// Summaries made for another field, metric or dimension do not count.
	assert.Len(t, Decide(now, p, target, &topicclusteringpb.Info{SummaryKey: "9/IP/8", SummarizedSegmentIds: []int64{1, 2, 3}}, segs, Failure{}, nil), 2)

	// Once every segment has a summary, the first build merges them.
	summarized.SummarizedSegmentIds = []int64{1, 2, 3}
	d = Decide(now, p, target, summarized, segs, Failure{}, nil)
	require.Len(t, d, 1)
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeBuild, d[0].Type)
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonInitial, d[0].Reason)
	assert.Equal(t, []int64{1, 2, 3}, d[0].SegmentIDs)
	assert.Equal(t, int64(220), d[0].Rows)
	assert.Equal(t, int64(4+5+7), d[0].TotalPoints)

	built := &topicclusteringpb.Info{
		CollectionId: 1, Settings: target.Settings, HierarchyPath: "files/h", CoveredSegmentIds: []int64{1, 2, 3},
		BuildTime: now.Add(-10 * time.Minute).UnixMilli(), SummaryKey: key, SummarizedSegmentIds: []int64{1, 2, 3},
	}
	assert.Empty(t, Decide(now, p, target, built, segs, Failure{}, nil), "nothing new")

	// A change of levels keeps the summaries and rebuilds at once.
	d = Decide(now, p, testTarget(t, "4,3"), built, segs, Failure{}, nil)
	require.Len(t, d, 1)
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonConfigChange, d[0].Reason)

	// New segments are summarized and scored against the hierarchy; a
	// compacted one is summarized only.
	more := append(append([]SegmentView(nil), segs...), rows(4, 60), rows(5, 30, 1, 2))
	d = Decide(now, p, target, built, more, Failure{}, nil)
	require.Len(t, d, 1)
	assert.Equal(t, []int64{4, 5}, d[0].SegmentIDs)
	assert.Equal(t, []int64{4}, d[0].ScoreSegmentIDs)

	// While a rebuild is pending, new segments are not scored, and the
	// rebuild waits for minRebuildInterval.
	pending := cloneInfo(built)
	pending.RebuildPending = true
	d = Decide(now, p, target, pending, more, Failure{}, nil)
	require.Len(t, d, 1)
	assert.Empty(t, d[0].ScoreSegmentIDs)
	pending.SummarizedSegmentIds = []int64{1, 2, 3, 4, 5}
	assert.Empty(t, Decide(now, p, target, pending, more, Failure{}, nil), "rebuilt too recently")
	pending.BuildTime = now.Add(-2 * time.Hour).UnixMilli()
	d = Decide(now, p, target, pending, more, Failure{}, nil)
	require.Len(t, d, 1)
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonDrift, d[0].Reason)
	assert.Equal(t, []int64{1, 2, 3, 4, 5}, d[0].SegmentIDs)

	// Without a task size, one task takes every segment.
	p.SummarizeTaskRows = 0
	assert.Len(t, Decide(now, p, target, nil, segs, Failure{}, nil), 1)
}

func TestRawBytes(t *testing.T) {
	p := testParams()
	s := &topicclusteringpb.Settings{Dim: 4, Levels: []int32{4, 2}}
	build := RawBytes(p, &topicclusteringpb.Task{Type: topicclusteringpb.TaskType_TaskTypeBuild, Settings: s, TotalSummaryPoints: 100})
	summarize := RawBytes(p, &topicclusteringpb.Task{Type: topicclusteringpb.TaskType_TaskTypeSummarize, Settings: s,
		SummaryPoints: map[int64]int64{1: 5, 2: 9}})
	// centroids: 4 + 8 = 12
	assert.Equal(t, int64((100+12)*16), build)
	assert.Equal(t, int64((100+1000+9)*16), summarize)
}
