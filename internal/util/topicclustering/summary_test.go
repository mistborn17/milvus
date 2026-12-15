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
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// splitSegments deals the vectors into n segments, shuffled, so every
// segment holds a mix of topics as real segments do.
func splitSegments(rng *rand.Rand, vecs [][]float32, n int) [][][]float32 {
	idx := rng.Perm(len(vecs))
	segs := make([][][]float32, n)
	for i, j := range idx {
		segs[i%n] = append(segs[i%n], vecs[j])
	}
	return segs
}

func summarizeAll(t *testing.T, dim int, segs [][][]float32, cfg SummaryConfig) []*Summary {
	t.Helper()
	var out []*Summary
	for i, seg := range segs {
		cfg.Seed = int64(i)
		s, err := Summarize(context.Background(), &sliceSource{dim: dim, vecs: seg, batch: 97}, cfg)
		require.NoError(t, err)
		assert.Equal(t, int64(len(seg)), s.NumVectors())
		out = append(out, s)
	}
	return out
}

func TestFitSummariesRecoversNestedTopics(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	vecs, labels, _, _ := nestedData(rng, 16, 4, 3, 300, 100, 15, 1)
	segs := splitSegments(rng, vecs, 6)
	sums := summarizeAll(t, 16, segs, SummaryConfig{Points: 64})

	h, err := FitSummaries(context.Background(), sums, Config{Branching: []int{4, 3}, Seed: 7})
	require.NoError(t, err)
	assert.Equal(t, int64(len(vecs)), h.NumVectors)
	require.Len(t, h.Roots, 4)
	for _, r := range h.Roots {
		var childTotal int64
		for _, c := range r.Children {
			childTotal += c.Count
		}
		assert.Equal(t, r.Count, childTotal)
	}

	predTop := make([]string, len(vecs))
	trueTop := make([]string, len(vecs))
	predLeaf := make([]string, len(vecs))
	trueLeaf := make([]string, len(vecs))
	var sum float64
	for i, v := range vecs {
		p, err := h.Path(v)
		require.NoError(t, err)
		require.Len(t, p, 2)
		predTop[i], trueTop[i] = key(p[0]), key(labels[i][0])
		predLeaf[i], trueLeaf[i] = key(p...), key(labels[i][0], labels[i][1])
		d, err := h.LeafDistance(v)
		require.NoError(t, err)
		sum += d
	}
	assert.Greater(t, purity(predTop, trueTop), 0.99)
	assert.Greater(t, purity(predLeaf, trueLeaf), 0.95)

	// The baseline from the summaries matches the one measured on the raw
	// vectors, because local clusters do not straddle topics here.
	assert.InDelta(t, sum/float64(len(vecs)), h.BaselineDistance, 1e-3*h.BaselineDistance)

	// Scoring the summaries of the same data gives a drift score of 1.
	var n int64
	var dsum float64
	for _, s := range sums {
		sn, ss, err := h.ScoreSummary(s)
		require.NoError(t, err)
		n += sn
		dsum += ss
	}
	assert.Equal(t, int64(len(vecs)), n)
	assert.InDelta(t, 1.0, h.DriftScore(n, dsum, 1.2), 1e-3)
}

func TestSummariesSeeDrift(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	vecs, _, _, _ := nestedData(rng, 8, 3, 2, 200, 50, 8, 1)
	sums := summarizeAll(t, 8, splitSegments(rng, vecs, 3), SummaryConfig{Points: 32})
	h, err := FitSummaries(context.Background(), sums, Config{Branching: []int{3, 2}, Seed: 1})
	require.NoError(t, err)

	// A new theme far from the others.
	shifted, _, _, _ := nestedData(rng, 8, 1, 1, 300, 50, 1, 1)
	for _, v := range shifted {
		for d := range v {
			v[d] += 500
		}
	}
	s, err := Summarize(context.Background(), &sliceSource{dim: 8, vecs: shifted, batch: 64}, SummaryConfig{Points: 16})
	require.NoError(t, err)
	n, sum, err := h.ScoreSummary(s)
	require.NoError(t, err)
	assert.Greater(t, h.DriftScore(n, sum, 1.2), 1.2)
}

func TestFitSummariesCosine(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	vecs, labels, _, _ := nestedData(rng, 12, 3, 2, 200, 10, 2, 0.2)
	for _, v := range vecs {
		// Vary the length; cosine must not care.
		scale := float32(0.1 + rng.Float64()*10)
		for d := range v {
			v[d] *= scale
		}
	}
	sums := summarizeAll(t, 12, splitSegments(rng, vecs, 4), SummaryConfig{Points: 40, Metric: MetricCosine})
	h, err := FitSummaries(context.Background(), sums, Config{Branching: []int{3, 2}, Metric: MetricCosine, Seed: 2})
	require.NoError(t, err)
	pred := make([]string, len(vecs))
	truth := make([]string, len(vecs))
	var sum float64
	for i, v := range vecs {
		p, err := h.Path(v)
		require.NoError(t, err)
		pred[i], truth[i] = key(p[0]), key(labels[i][0])
		d, err := h.LeafDistance(v)
		require.NoError(t, err)
		sum += d
	}
	assert.Greater(t, purity(pred, truth), 0.99)
	assert.InDelta(t, sum/float64(len(vecs)), h.BaselineDistance, 1e-3)
	for _, r := range h.Roots {
		var norm float64
		for _, x := range r.Centroid {
			norm += float64(x) * float64(x)
		}
		assert.InDelta(t, 1.0, math.Sqrt(norm), 1e-4)
	}
}

func TestSummarizeSmallSegmentKeepsVectors(t *testing.T) {
	vecs := [][]float32{{1, 2}, {3, 4}, {5, 6}}
	s, err := Summarize(context.Background(), &sliceSource{dim: 2, vecs: vecs, batch: 2}, SummaryConfig{Points: 8})
	require.NoError(t, err)
	require.Len(t, s.Points, 3)
	for i, p := range s.Points {
		assert.Equal(t, vecs[i], p.Mean)
		assert.Equal(t, int64(1), p.Count)
		assert.Zero(t, p.SSE)
	}
}

func TestSummarizeExactMoments(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	vecs, _, _, _ := nestedData(rng, 4, 2, 1, 100, 100, 1, 2)
	s, err := Summarize(context.Background(), &sliceSource{dim: 4, vecs: vecs, batch: 33}, SummaryConfig{Points: 2, Seed: 1})
	require.NoError(t, err)
	require.Len(t, s.Points, 2)
	// Recompute each point's count and SSE from the vectors nearest to it.
	nodes := []*Node{{Centroid: s.Points[0].Mean}, {Centroid: s.Points[1].Mean}}
	var sse [2]float64
	var n [2]int64
	for _, v := range vecs {
		i := nearest(nodes, v, MetricL2)
		sse[i] += distance(s.Points[i].Mean, v, MetricL2)
		n[i]++
	}
	for i, p := range s.Points {
		assert.Equal(t, n[i], p.Count)
		assert.InDelta(t, sse[i], p.SSE, 1e-3*sse[i])
	}
}

func TestSummaryMarshal(t *testing.T) {
	s := &Summary{Dim: 3, Metric: MetricCosine, Points: []SummaryPoint{
		{Mean: []float32{1, 2, 3}, Count: 5, SSE: 0},
		{Mean: []float32{-1, 0.5, 9}, Count: 1, SSE: 2.5},
	}}
	data := s.Marshal()
	got, err := UnmarshalSummary(data)
	require.NoError(t, err)
	assert.Equal(t, s, got)

	empty := &Summary{Dim: 2, Metric: MetricL2}
	got, err = UnmarshalSummary(empty.Marshal())
	require.NoError(t, err)
	assert.Empty(t, got.Points)

	for name, bad := range map[string][]byte{
		"short":     data[:5],
		"magic":     append([]byte("XXXX"), data[4:]...),
		"truncated": data[:len(data)-1],
		"extra":     append(append([]byte(nil), data...), 0),
		"zero dim":  func() []byte { b := append([]byte(nil), data...); b[4], b[5], b[6], b[7] = 0, 0, 0, 0; return b }(),
		"metric":    func() []byte { b := append([]byte(nil), data...); b[9] = 'X'; return b }(),
		"no count":  data[:9+len(MetricCosine)],
		"negative": func() []byte {
			b := append([]byte(nil), data...)
			off := 9 + len(MetricCosine) + 8
			for i := 0; i < 8; i++ {
				b[off+i] = 0xff
			}
			return b
		}(),
	} {
		_, err := UnmarshalSummary(bad)
		assert.Error(t, err, name)
	}
}

type failingSource struct {
	dim     int
	vecs    [][]float32
	failAt  int
	scans   int
	failErr error
}

func (s *failingSource) Dim() int { return s.dim }

func (s *failingSource) Scan(ctx context.Context, fn func([][]float32) error) error {
	s.scans++
	if s.scans == s.failAt {
		return s.failErr
	}
	return fn(s.vecs)
}

func TestSummarizeErrors(t *testing.T) {
	ctx := context.Background()
	vecs := [][]float32{{1, 0}, {0, 1}, {1, 1}, {2, 2}, {3, 1}}
	_, err := Summarize(ctx, &sliceSource{dim: 2, vecs: vecs, batch: 2}, SummaryConfig{Points: 1})
	assert.Error(t, err)
	_, err = Summarize(ctx, &sliceSource{dim: 2, vecs: vecs, batch: 2}, SummaryConfig{Points: 2, Metric: "HAMMING"})
	assert.Error(t, err)
	_, err = Summarize(ctx, &sliceSource{dim: 0, vecs: vecs, batch: 2}, SummaryConfig{Points: 2})
	assert.Error(t, err)
	_, err = Summarize(ctx, &sliceSource{dim: 3, vecs: vecs, batch: 2}, SummaryConfig{Points: 2})
	assert.Error(t, err, "wrong dimension")

	boom := errors.New("boom")
	// Fail the first pass, a pass inside Fit, and the last pass.
	for _, at := range []int{1, 2, 2 + 1 + DefaultEpochs + 1} {
		_, err = Summarize(ctx, &failingSource{dim: 2, vecs: vecs, failAt: at, failErr: boom}, SummaryConfig{Points: 2})
		assert.ErrorIs(t, err, boom, "fail at pass %d", at)
	}
	// A wrong dimension seen only on the last pass.
	src := &switchSource{dim: 2, first: vecs, later: [][]float32{{1, 2, 3}}, switchAt: 2 + 1 + DefaultEpochs + 1}
	_, err = Summarize(ctx, src, SummaryConfig{Points: 2})
	assert.Error(t, err)

	cctx, cancel := context.WithCancel(ctx)
	cancel()
	_, err = Summarize(cctx, &sliceSource{dim: 2, vecs: vecs, batch: 2}, SummaryConfig{Points: 2})
	assert.ErrorIs(t, err, context.Canceled)
}

// switchSource serves `first` until pass switchAt, then `later`.
type switchSource struct {
	dim      int
	first    [][]float32
	later    [][]float32
	switchAt int
	scans    int
}

func (s *switchSource) Dim() int { return s.dim }

func (s *switchSource) Scan(ctx context.Context, fn func([][]float32) error) error {
	s.scans++
	if s.scans >= s.switchAt {
		if err := ctx.Err(); err != nil {
			return err
		}
		return fn(s.later)
	}
	return fn(s.first)
}

func TestFitSummariesErrors(t *testing.T) {
	ctx := context.Background()
	good := &Summary{Dim: 2, Metric: MetricL2, Points: []SummaryPoint{{Mean: []float32{0, 0}, Count: 3}, {Mean: []float32{5, 5}, Count: 2}}}
	_, err := FitSummaries(ctx, []*Summary{good}, Config{})
	assert.Error(t, err, "no levels")
	_, err = FitSummaries(ctx, []*Summary{nil, {Dim: 2, Metric: MetricL2}}, Config{Branching: []int{2}})
	assert.Error(t, err, "no vectors")
	_, err = FitSummaries(ctx, []*Summary{good, {Dim: 3, Metric: MetricL2}}, Config{Branching: []int{2}})
	assert.Error(t, err, "dimensions differ")
	_, err = FitSummaries(ctx, []*Summary{good}, Config{Branching: []int{2}, Metric: MetricCosine})
	assert.Error(t, err, "metric differs")
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	_, err = FitSummaries(cctx, []*Summary{good}, Config{Branching: []int{2}})
	assert.ErrorIs(t, err, context.Canceled)

	// IP summaries fit a COSINE hierarchy: both use normalized vectors.
	ip := &Summary{Dim: 2, Metric: MetricIP, Points: []SummaryPoint{{Mean: []float32{1, 0}, Count: 1}, {Mean: []float32{0, 1}, Count: 1}}}
	h, err := FitSummaries(ctx, []*Summary{ip}, Config{Branching: []int{2}, Metric: MetricCosine})
	require.NoError(t, err)
	assert.Len(t, h.Roots, 2)

	_, _, err = h.ScoreSummary(good)
	assert.Error(t, err, "dimension or metric differs")
	_, _, err = h.ScoreSummary(&Summary{Dim: 3, Metric: MetricCosine})
	assert.Error(t, err)
}

func TestFitSummariesDuplicatePoints(t *testing.T) {
	// More topics asked than distinct points: seeding stops early.
	same := &Summary{Dim: 2, Metric: MetricL2, Points: []SummaryPoint{
		{Mean: []float32{1, 1}, Count: 4},
		{Mean: []float32{1, 1}, Count: 2},
		{Mean: []float32{1, 1}, Count: 0},
	}}
	h, err := FitSummaries(context.Background(), []*Summary{same}, Config{Branching: []int{3, 2}})
	require.NoError(t, err)
	require.Len(t, h.Roots, 1)
	assert.Equal(t, int64(6), h.Roots[0].Count)
	assert.Zero(t, h.BaselineDistance)
	assert.Equal(t, 1.0, h.DriftScore(6, 0, 1.2))
	assert.Equal(t, 2.2, h.DriftScore(1, 1, 1.2))
	assert.Zero(t, h.DriftScore(0, 0, 1.2))

	n, sum, err := h.ScoreSummary(same)
	require.NoError(t, err)
	assert.Equal(t, int64(6), n)
	assert.Zero(t, sum)
}

func TestWeightedPick(t *testing.T) {
	assert.Equal(t, -1, weightedPick([]float64{0, 0}, 0.5))
	assert.Equal(t, 1, weightedPick([]float64{0, 1, 0, 3}, 0))
	assert.Equal(t, 3, weightedPick([]float64{0, 1, 0, 3}, 0.5))
	// u = 1 is outside [0, 1) and stands for rounding at the end.
	assert.Equal(t, 3, weightedPick([]float64{0, 1, 0, 3, 0}, 1))
}

func TestLloydDropsEmptyCentroids(t *testing.T) {
	f := &fitter{cfg: Config{Metric: MetricCosine, Epochs: 2}, dim: 2}
	points := []*SummaryPoint{{Mean: []float32{1, 0}, Count: 2}, {Mean: []float32{0.9, 0.1}, Count: 1}}
	// The second centroid is far from every point and gets none.
	children, groups := f.lloyd(points, [][]float32{{1, 0}, {-1, 0}})
	require.Len(t, children, 1)
	assert.Len(t, groups[0], 2)
}

// cancelSource cancels the context when pass cancelAt starts.
type cancelSource struct {
	sliceSource
	cancelAt int
	cancel   context.CancelFunc
}

func (s *cancelSource) Scan(ctx context.Context, fn func([][]float32) error) error {
	if s.scans+1 == s.cancelAt {
		s.cancel()
	}
	return s.sliceSource.Scan(ctx, fn)
}

func TestSummarizeCanceledOnLastPass(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	vecs := [][]float32{{1, 0}, {0, 1}, {1, 1}, {2, 2}, {3, 1}}
	src := &cancelSource{sliceSource: sliceSource{dim: 2, vecs: vecs, batch: 2}, cancelAt: 2 + 1 + DefaultEpochs + 1, cancel: cancel}
	_, err := Summarize(ctx, src, SummaryConfig{Points: 2})
	assert.ErrorIs(t, err, context.Canceled)
}
