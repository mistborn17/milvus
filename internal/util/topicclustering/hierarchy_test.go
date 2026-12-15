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
)

// sliceSource serves vectors from memory in fixed-size batches and counts
// how many full passes were made.
type sliceSource struct {
	dim     int
	vecs    [][]float32
	batch   int
	scans   int
	scanned int
}

func (s *sliceSource) Dim() int { return s.dim }

func (s *sliceSource) Scan(ctx context.Context, fn func([][]float32) error) error {
	s.scans++
	for i := 0; i < len(s.vecs); i += s.batch {
		end := i + s.batch
		if end > len(s.vecs) {
			end = len(s.vecs)
		}
		s.scanned += end - i
		if err := fn(s.vecs[i:end]); err != nil {
			return err
		}
	}
	return nil
}

// nestedData draws points around `top` well separated centers, each with
// `sub` subcenters, and returns the points with their true (top, sub) labels.
func nestedData(rng *rand.Rand, dim, top, sub, perSub int, topScale, subScale, noise float64) ([][]float32, [][2]int, [][]float32, [][][]float32) {
	tops := make([][]float32, top)
	subs := make([][][]float32, top)
	var vecs [][]float32
	var labels [][2]int
	for t := 0; t < top; t++ {
		tops[t] = make([]float32, dim)
		for d := range tops[t] {
			tops[t][d] = float32(rng.NormFloat64() * topScale)
		}
		subs[t] = make([][]float32, sub)
		for s := 0; s < sub; s++ {
			subs[t][s] = make([]float32, dim)
			for d := range subs[t][s] {
				subs[t][s][d] = tops[t][d] + float32(rng.NormFloat64()*subScale)
			}
			for i := 0; i < perSub; i++ {
				v := make([]float32, dim)
				for d := range v {
					v[d] = subs[t][s][d] + float32(rng.NormFloat64()*noise)
				}
				vecs = append(vecs, v)
				labels = append(labels, [2]int{t, s})
			}
		}
	}
	rng.Shuffle(len(vecs), func(i, j int) {
		vecs[i], vecs[j] = vecs[j], vecs[i]
		labels[i], labels[j] = labels[j], labels[i]
	})
	return vecs, labels, tops, subs
}

// purity is the share of points whose predicted group holds mostly their own
// true group, i.e. how cleanly the predicted groups match the true ones.
func purity(pred []string, truth []string) float64 {
	byPred := map[string]map[string]int{}
	for i, p := range pred {
		if byPred[p] == nil {
			byPred[p] = map[string]int{}
		}
		byPred[p][truth[i]]++
	}
	correct := 0
	for _, m := range byPred {
		best := 0
		for _, c := range m {
			if c > best {
				best = c
			}
		}
		correct += best
	}
	return float64(correct) / float64(len(pred))
}

func key(xs ...int) string {
	b := make([]byte, 0, 8)
	for _, x := range xs {
		b = append(b, byte('a'+x), '/')
	}
	return string(b)
}

func TestFitRecoversNestedTopics(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	vecs, labels, _, _ := nestedData(rng, 16, 4, 3, 300, 100, 15, 1)
	src := &sliceSource{dim: 16, vecs: vecs, batch: 257}

	h, err := Fit(context.Background(), src, Config{Branching: []int{4, 3}, Seed: 7, BatchSize: 512})
	require.NoError(t, err)

	assert.Equal(t, int64(len(vecs)), h.NumVectors)
	require.Len(t, h.Roots, 4)
	var total int64
	for _, r := range h.Roots {
		total += r.Count
		require.NotEmpty(t, r.Children)
		var childTotal int64
		for _, c := range r.Children {
			childTotal += c.Count
			assert.Empty(t, c.Children)
		}
		assert.Equal(t, r.Count, childTotal, "children must split their parent's vectors")
	}
	assert.Equal(t, int64(len(vecs)), total)

	predTop := make([]string, len(vecs))
	trueTop := make([]string, len(vecs))
	predLeaf := make([]string, len(vecs))
	trueLeaf := make([]string, len(vecs))
	for i, v := range vecs {
		p, err := h.Path(v)
		require.NoError(t, err)
		require.Len(t, p, 2)
		predTop[i], trueTop[i] = key(p[0]), key(labels[i][0])
		predLeaf[i], trueLeaf[i] = key(p...), key(labels[i][0], labels[i][1])
	}
	assert.Greater(t, purity(predTop, trueTop), 0.99)
	assert.Greater(t, purity(predLeaf, trueLeaf), 0.95)

	// Every vector was read on every pass: per level 1 sampling pass and
	// Epochs refinement passes, plus one final pass.
	wantScans := 2*(1+DefaultEpochs) + 1
	assert.Equal(t, wantScans, src.scans)
	assert.Equal(t, wantScans*len(vecs), src.scanned)

	assert.Greater(t, h.BaselineDistance, 0.0)
}

func TestFitThreeLevelsAndShortPaths(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	vecs, _, _, _ := nestedData(rng, 8, 2, 2, 50, 100, 10, 1)
	src := &sliceSource{dim: 8, vecs: vecs, batch: 64}

	h, err := Fit(context.Background(), src, Config{Branching: []int{2, 2, 2}, Seed: 3})
	require.NoError(t, err)
	require.Len(t, h.Roots, 2)
	for _, v := range vecs[:20] {
		p, err := h.Path(v)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(p), 3)
		assert.GreaterOrEqual(t, len(p), 1)
	}
}

func TestFitFewerVectorsThanTopics(t *testing.T) {
	vecs := [][]float32{{0, 0}, {0, 0}, {10, 10}}
	h, err := Fit(context.Background(), &sliceSource{dim: 2, vecs: vecs, batch: 2}, Config{Branching: []int{8}, Seed: 1})
	require.NoError(t, err)
	// Duplicates collapse, so only two distinct topics survive.
	assert.Len(t, h.Roots, 2)
	assert.Equal(t, 0.0, h.BaselineDistance)
}

func TestFitCosine(t *testing.T) {
	// Two directions with very different lengths: cosine must group by
	// direction only.
	rng := rand.New(rand.NewSource(4))
	var vecs [][]float32
	var truth []string
	for i := 0; i < 400; i++ {
		scale := float32(1 + rng.Float64()*100)
		noise := func() float32 { return float32(rng.NormFloat64() * 0.02) }
		if i%2 == 0 {
			vecs = append(vecs, []float32{scale * (1 + noise()), scale * noise(), scale * noise()})
			truth = append(truth, "x")
		} else {
			vecs = append(vecs, []float32{scale * noise(), scale * (1 + noise()), scale * noise()})
			truth = append(truth, "y")
		}
	}
	h, err := Fit(context.Background(), &sliceSource{dim: 3, vecs: vecs, batch: 50}, Config{Branching: []int{2}, Metric: MetricCosine, Seed: 5})
	require.NoError(t, err)
	pred := make([]string, len(vecs))
	for i, v := range vecs {
		p, err := h.Path(v)
		require.NoError(t, err)
		pred[i] = key(p...)
	}
	assert.Greater(t, purity(pred, truth), 0.99)
	for _, r := range h.Roots {
		var norm float64
		for _, x := range r.Centroid {
			norm += float64(x) * float64(x)
		}
		assert.InDelta(t, 1, math.Sqrt(norm), 1e-4)
	}
}

func TestFitErrors(t *testing.T) {
	ctx := context.Background()
	_, err := Fit(ctx, &sliceSource{dim: 2, batch: 1}, Config{Branching: []int{2}})
	assert.Error(t, err, "no vectors")

	_, err = Fit(ctx, &sliceSource{dim: 2, vecs: [][]float32{{1, 2, 3}}, batch: 1}, Config{Branching: []int{2}})
	assert.Error(t, err, "wrong dimension")

	_, err = Fit(ctx, &sliceSource{dim: 2, vecs: [][]float32{{1, 2}}, batch: 1}, Config{})
	assert.Error(t, err, "no levels")

	cctx, cancel := context.WithCancel(ctx)
	cancel()
	_, err = Fit(cctx, &sliceSource{dim: 2, vecs: [][]float32{{1, 2}, {3, 4}}, batch: 1}, Config{Branching: []int{2}})
	assert.ErrorIs(t, err, context.Canceled)
}

func TestConfigValidate(t *testing.T) {
	c := Config{Branching: []int{4, 2}}
	require.NoError(t, c.Validate())
	assert.Equal(t, MetricL2, c.Metric)
	assert.Equal(t, DefaultBatchSize, c.BatchSize)

	assert.Error(t, (&Config{Branching: []int{1}}).Validate())
	assert.Error(t, (&Config{Branching: []int{2, 2, 2, 2, 2}}).Validate())
	assert.Error(t, (&Config{Branching: []int{4096, 4096}}).Validate())
	assert.Error(t, (&Config{Branching: []int{2}, Metric: "HAMMING"}).Validate())
}

func TestParseCollectionProperties(t *testing.T) {
	cfg, err := ParseCollectionProperties(map[string]string{})
	require.NoError(t, err)
	assert.False(t, cfg.Enabled)

	cfg, err = ParseCollectionProperties(map[string]string{PropEnabled: "false", PropLevels: "junk"})
	require.NoError(t, err)
	assert.False(t, cfg.Enabled)

	cfg, err = ParseCollectionProperties(map[string]string{
		PropEnabled: "true", PropLevels: " 32, 8 ", PropField: "emb", PropDriftRatio: "1.5",
	})
	require.NoError(t, err)
	assert.True(t, cfg.Enabled)
	assert.Equal(t, []int{32, 8}, cfg.Branching)
	assert.Equal(t, "emb", cfg.FieldName)
	assert.Equal(t, 1.5, cfg.DriftRatio)

	cfg, err = ParseCollectionProperties(map[string]string{PropEnabled: "true", PropLevels: "16"})
	require.NoError(t, err)
	assert.Equal(t, DefaultDriftRatio, cfg.DriftRatio)

	for _, props := range []map[string]string{
		{PropEnabled: "yes please"},
		{PropEnabled: "true"},
		{PropEnabled: "true", PropLevels: "8,x"},
		{PropEnabled: "true", PropLevels: "8,1"},
		{PropEnabled: "true", PropLevels: "8", PropDriftRatio: "0.9"},
	} {
		_, err := ParseCollectionProperties(props)
		assert.Error(t, err, "%v", props)
	}
}

func TestDriftMonitor(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	all, _, _, _ := nestedData(rng, 8, 3, 2, 250, 100, 15, 1)
	vecs, same := all[:1200], all[1200:]
	h, err := Fit(context.Background(), &sliceSource{dim: 8, vecs: vecs, batch: 100}, Config{Branching: []int{3, 2}, Seed: 1})
	require.NoError(t, err)

	// Held-out data from the same distribution scores close to 1.
	m, err := NewDriftMonitor(h, 1.5, 100)
	require.NoError(t, err)
	assert.Equal(t, 0.0, m.Score())
	require.NoError(t, m.Observe(same))
	assert.InDelta(t, 1, m.Score(), 0.3)
	assert.False(t, m.ShouldRebuild())

	// A new topic far from every centroid drives the score up.
	shifted := make([][]float32, 200)
	for i := range shifted {
		shifted[i] = make([]float32, 8)
		for d := range shifted[i] {
			shifted[i][d] = 500 + float32(rng.NormFloat64())
		}
	}
	m2, err := NewDriftMonitor(h, 1.5, 100)
	require.NoError(t, err)
	require.NoError(t, m2.Observe(shifted[:50]))
	assert.False(t, m2.ShouldRebuild(), "not enough samples yet")
	require.NoError(t, m2.Observe(shifted[50:]))
	assert.Equal(t, int64(200), m2.Observed())
	assert.Greater(t, m2.Score(), 1.5)
	assert.True(t, m2.ShouldRebuild())

	assert.Error(t, m2.Observe([][]float32{{1}}))
	_, err = NewDriftMonitor(h, 1, 1)
	assert.Error(t, err)
	_, err = NewDriftMonitor(nil, 2, 1)
	assert.Error(t, err)
}

func TestMarshalRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(8))
	vecs, _, _, _ := nestedData(rng, 4, 2, 2, 40, 50, 5, 1)
	h, err := Fit(context.Background(), &sliceSource{dim: 4, vecs: vecs, batch: 32}, Config{Branching: []int{2, 2}, Seed: 2})
	require.NoError(t, err)

	data, err := h.Marshal()
	require.NoError(t, err)
	got, err := Unmarshal(data)
	require.NoError(t, err)
	assert.Equal(t, h, got)

	_, err = Unmarshal([]byte("{"))
	assert.Error(t, err)
	_, err = Unmarshal([]byte(`{"format_version":9}`))
	assert.Error(t, err)
	_, err = Unmarshal([]byte(`{"format_version":1,"dim":2,"branching":[2],"roots":[{"centroid":[1]}]}`))
	assert.Error(t, err)
	_, err = Unmarshal([]byte(`{"format_version":1,"dim":1,"branching":[2],"roots":[{"centroid":[1],"children":[{"centroid":[1]}]}]}`))
	assert.Error(t, err)
}

func TestFitSmallSampleBudget(t *testing.T) {
	rng := rand.New(rand.NewSource(9))
	vecs, labels, _, _ := nestedData(rng, 8, 4, 3, 100, 100, 15, 1)
	// The budget is far below what the levels need, so every parent keeps
	// MinSamplesPerTopic per child instead.
	h, err := Fit(context.Background(), &sliceSource{dim: 8, vecs: vecs, batch: 100}, Config{Branching: []int{4, 3}, SampleSize: 10, Seed: 4})
	require.NoError(t, err)
	pred := make([]string, len(vecs))
	truth := make([]string, len(vecs))
	for i, v := range vecs {
		p, err := h.Path(v)
		require.NoError(t, err)
		pred[i], truth[i] = key(p[0]), key(labels[i][0])
	}
	assert.Greater(t, purity(pred, truth), 0.99)
}

func BenchmarkFit(b *testing.B) {
	rng := rand.New(rand.NewSource(10))
	vecs, _, _, _ := nestedData(rng, 128, 32, 8, 400, 100, 15, 1)
	src := &sliceSource{dim: 128, vecs: vecs, batch: 4096}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := Fit(context.Background(), src, Config{Branching: []int{32, 8}, Seed: int64(i)}); err != nil {
			b.Fatal(err)
		}
	}
}
