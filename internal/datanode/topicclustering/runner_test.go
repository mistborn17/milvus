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
	"context"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

// blobs returns n rows around each center, with a little noise.
func blobs(seed int64, n int, centers ...[]float32) []row {
	rng := rand.New(rand.NewSource(seed))
	var out []row
	for i := 0; i < n; i++ {
		for _, c := range centers {
			v := make([]float32, len(c))
			for d := range c {
				v[d] = c[d] + float32(rng.NormFloat64()*0.05)
			}
			out = append(out, row{pk: int64(len(out) + 1), ts: 1, vec: v})
		}
	}
	return out
}

const testSummaryDir = "files/topic_stats/10/summaries/101/L2/2/"

func request(typ topicclusteringpb.TaskType) *topicclusteringpb.Request {
	return &topicclusteringpb.Request{
		TaskId:        1,
		CollectionId:  10,
		Type:          typ,
		Settings:      &topicclusteringpb.Settings{FieldId: testVec, Metric: "L2", Levels: []int32{2, 2}, Dim: 2},
		Schema:        testSchema(),
		HierarchyPath: "files/topic_stats/10/101/1/hierarchy.json",
		SummaryDir:    testSummaryDir,
		SampleSize:    500,
		Epochs:        2,
		BatchSize:     64,
		Seed:          10,
	}
}

func summarizeReq(points int64, score []int64, segs ...int64) *topicclusteringpb.Request {
	r := request(topicclusteringpb.TaskType_TaskTypeSummarize)
	r.SummaryPoints = make(map[int64]int64)
	for _, id := range segs {
		r.SummaryPoints[id] = points
	}
	r.ScoreSegmentIds = score
	return r
}

func buildReq(segs ...int64) *topicclusteringpb.Request {
	r := request(topicclusteringpb.TaskType_TaskTypeBuild)
	r.SegmentIds = segs
	return r
}

func TestRunSummarizeBuildAndDrift(t *testing.T) {
	ctx := context.Background()
	store := newMemStorage()
	centers := [][]float32{{0, 0}, {0, 1}, {10, 10}, {10, 11}}
	seg1 := segment(1, record(2, false, blobs(1, 50, centers...)...))
	seg2 := segment(2, record(2, false, blobs(2, 50, centers...)...))

	// Two segments are summarized, each into its own object.
	res, err := Run(ctx, summarizeReq(16, nil, 1, 2), Inputs{Segments: []Segment{seg1, seg2}, Storage: store})
	require.NoError(t, err)
	assert.Equal(t, int64(400), res.GetNumSummarized())
	assert.Zero(t, res.GetNumVectors(), "nothing to score without a hierarchy")
	for _, id := range []int64{1, 2} {
		s, err := engine.UnmarshalSummary(store.files[SummaryPath(testSummaryDir, id)])
		require.NoError(t, err)
		assert.Equal(t, int64(200), s.NumVectors())
		assert.LessOrEqual(t, len(s.Points), 16)
	}

	// The build merges the summaries; it opens no segment.
	res, err = Run(ctx, buildReq(1, 2), Inputs{Storage: store})
	require.NoError(t, err)
	assert.Equal(t, int64(400), res.GetNumVectors())
	assert.Equal(t, int64(6), res.GetNumTopics(), "2 top topics with 2 children each")
	assert.Positive(t, res.GetBaselineDistance())
	assert.Positive(t, res.GetNumSummarized())
	h, err := engine.Unmarshal(store.files[request(0).GetHierarchyPath()])
	require.NoError(t, err)
	assert.Equal(t, 2, h.Dim)
	assert.Len(t, h.Roots, 2)

	// Rows like the ones the hierarchy was built on do not drift.
	same := segment(3, record(2, false, blobs(3, 50, centers[0], centers[2])...))
	res, err = Run(ctx, summarizeReq(8, []int64{3}, 3), Inputs{Segments: []Segment{same}, Storage: store})
	require.NoError(t, err)
	assert.Equal(t, int64(100), res.GetNumVectors())
	assert.Equal(t, int64(100), res.GetNumSummarized())
	assert.Less(t, res.GetDriftScore(), 2.0)
	assert.InDelta(t, res.GetDriftScore()*h.BaselineDistance*100, res.GetDistanceSum(), 1e-6)

	// Rows far from every topic do. A segment that is not scored adds to
	// the summaries only.
	far := segment(4, record(2, false, blobs(4, 50, []float32{50, -50})...))
	other := segment(5, record(2, false, blobs(5, 10, centers[0])...))
	res, err = Run(ctx, summarizeReq(8, []int64{4}, 4, 5), Inputs{Segments: []Segment{far, other}, Storage: store})
	require.NoError(t, err)
	assert.Equal(t, int64(50), res.GetNumVectors())
	assert.Equal(t, int64(60), res.GetNumSummarized())
	assert.Greater(t, res.GetDriftScore(), 10.0)
}

func TestRunErrors(t *testing.T) {
	ctx := context.Background()
	store := newMemStorage()
	in := Inputs{Segments: []Segment{segment(1, record(2, false, blobs(1, 20, []float32{0, 0}, []float32{5, 5})...))}, Storage: store}

	invalid := map[string]func(*topicclusteringpb.Request){
		"type":      func(r *topicclusteringpb.Request) { r.Type = topicclusteringpb.TaskType_TaskTypeNone },
		"dim":       func(r *topicclusteringpb.Request) { r.Settings.Dim = 0 },
		"field":     func(r *topicclusteringpb.Request) { r.Settings.FieldId = 0 },
		"levels":    func(r *topicclusteringpb.Request) { r.Settings.Levels = nil },
		"dir":       func(r *topicclusteringpb.Request) { r.SummaryDir = "" },
		"pk":        func(r *topicclusteringpb.Request) { r.Schema = nil },
		"metric":    func(r *topicclusteringpb.Request) { r.Settings.Metric = "HAMMING" },
		"no score":  func(r *topicclusteringpb.Request) { r.ScoreSegmentIds = []int64{1}; r.HierarchyPath = "" },
		"too many":  func(r *topicclusteringpb.Request) { r.SummaryPoints[1] = 1 << 20 },
		"cancelled": func(r *topicclusteringpb.Request) { r.BatchSize = -1; r.Settings.Dim = 3 },
	}
	for name, mutate := range invalid {
		t.Run(name, func(t *testing.T) {
			req := summarizeReq(4, nil, 1)
			mutate(req)
			_, err := Run(ctx, req, in)
			assert.Error(t, err)
		})
	}
	for name, mutate := range map[string]func(*topicclusteringpb.Request){
		"path":     func(r *topicclusteringpb.Request) { r.HierarchyPath = "" },
		"branches": func(r *topicclusteringpb.Request) { r.Settings.Levels = []int32{1} },
	} {
		t.Run(name, func(t *testing.T) {
			_, err := Run(ctx, summarizeReq(4, nil, 1), in)
			require.NoError(t, err)
			req := buildReq(1)
			mutate(req)
			_, err = Run(ctx, req, Inputs{Storage: store})
			assert.Error(t, err)
		})
	}

	// A segment that cannot be read, or whose summary cannot be written.
	broken := Inputs{Storage: store, Segments: []Segment{{ID: 9, Open: func(context.Context) (RecordReader, error) { return nil, errBoom }}}}
	_, err := Run(ctx, summarizeReq(4, nil, 9), broken)
	assert.ErrorIs(t, err, errBoom)
	store.writeErr = errBoom
	_, err = Run(ctx, summarizeReq(4, nil, 1), in)
	assert.ErrorIs(t, err, errBoom)
	store.writeErr = nil

	// Scoring without a hierarchy, with a broken one, with another dim.
	_, err = Run(ctx, summarizeReq(4, []int64{1}, 1), in)
	assert.Error(t, err)
	store.files[request(0).GetHierarchyPath()] = []byte("{")
	_, err = Run(ctx, summarizeReq(4, []int64{1}, 1), in)
	assert.Error(t, err)

	// A build with a missing, corrupt or mismatched summary, with no rows,
	// or that cannot write its hierarchy.
	_, err = Run(ctx, buildReq(42), Inputs{Storage: store})
	assert.Error(t, err)
	store.files[SummaryPath(testSummaryDir, 43)] = []byte("bad")
	_, err = Run(ctx, buildReq(43), Inputs{Storage: store})
	assert.Error(t, err)
	store.files[SummaryPath(testSummaryDir, 44)] = (&engine.Summary{Dim: 3, Metric: engine.MetricL2}).Marshal()
	_, err = Run(ctx, buildReq(44), Inputs{Storage: store})
	assert.Error(t, err)
	store.files[SummaryPath(testSummaryDir, 45)] = (&engine.Summary{Dim: 2, Metric: engine.MetricL2}).Marshal()
	_, err = Run(ctx, buildReq(45), Inputs{Storage: store})
	assert.Error(t, err)
	store.writeErr = errBoom
	_, err = Run(ctx, buildReq(1), Inputs{Storage: store})
	assert.ErrorIs(t, err, errBoom)
	store.writeErr = nil

	// A NaN centroid cannot be written as JSON.
	store.files[SummaryPath(testSummaryDir, 46)] = (&engine.Summary{Dim: 2, Metric: engine.MetricL2, Points: []engine.SummaryPoint{
		{Mean: []float32{float32(math.NaN()), 0}, Count: 1}, {Mean: []float32{1, 1}, Count: 1},
	}}).Marshal()
	_, err = Run(ctx, buildReq(46), Inputs{Storage: store})
	assert.Error(t, err)

	// A hierarchy of another dimension cannot score this field.
	_, err = Run(ctx, buildReq(1), Inputs{Storage: store})
	require.NoError(t, err)
	other := summarizeReq(4, []int64{1}, 1)
	other.Settings.Dim = 3
	_, err = Run(ctx, other, in)
	assert.Error(t, err)

	// A hierarchy built with another metric cannot score this field.
	cosine := summarizeReq(4, nil, 1)
	cosine.Settings.Metric = "COSINE"
	_, err = Run(ctx, cosine, in)
	require.NoError(t, err)
	cbuild := buildReq(1)
	cbuild.Settings.Metric = "COSINE"
	_, err = Run(ctx, cbuild, Inputs{Storage: store})
	require.NoError(t, err)
	_, err = Run(ctx, summarizeReq(4, []int64{1}, 1), in)
	assert.Error(t, err)
}
