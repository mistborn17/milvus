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
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The tests in this file reach the paths of Fit that well-behaved data does
// not: errors in each pass, and data that changes between passes, which a
// collection being written to can do.

// scriptedSource serves scans[i] on scan i (the last one after that), and
// can fail or cancel on a given scan.
type scriptedSource struct {
	dim      int
	scans    [][][]float32
	n        int
	failAt   int
	cancelAt int
	cancel   context.CancelFunc
}

func (s *scriptedSource) Dim() int { return s.dim }

func (s *scriptedSource) Scan(ctx context.Context, fn func([][]float32) error) error {
	s.n++
	if s.n == s.failAt {
		return errors.New("read failed")
	}
	if s.n == s.cancelAt {
		s.cancel()
	}
	data := s.scans[min(s.n, len(s.scans))-1]
	for i := 0; i < len(data); i += 10 {
		if err := fn(data[i:min(i+10, len(data))]); err != nil {
			return err
		}
	}
	return nil
}

func blob(rng *rand.Rand, n int, x, y float32) [][]float32 {
	out := make([][]float32, n)
	for i := range out {
		out[i] = []float32{x + float32(rng.NormFloat64()), y + float32(rng.NormFloat64())}
	}
	return out
}

func TestFitPassFailures(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	data := append(blob(rng, 40, 0, 0), blob(rng, 40, 20, 20)...)
	cfg := Config{Branching: []int{2}, Epochs: 1, BatchSize: 8, Seed: 1}
	// One level with one epoch scans three times: sample, mini-batch, final.
	for scan := 1; scan <= 3; scan++ {
		_, err := Fit(context.Background(), &scriptedSource{dim: 2, scans: [][][]float32{data}, failAt: scan}, cfg)
		assert.Error(t, err, "read failure on scan %d", scan)

		ctx, cancel := context.WithCancel(context.Background())
		_, err = Fit(ctx, &scriptedSource{dim: 2, scans: [][][]float32{data}, cancelAt: scan, cancel: cancel}, cfg)
		assert.ErrorIs(t, err, context.Canceled, "canceled on scan %d", scan)

		bad := make([][][]float32, scan)
		for i := range bad {
			bad[i] = data
		}
		bad[scan-1] = [][]float32{{1, 2, 3}}
		_, err = Fit(context.Background(), &scriptedSource{dim: 2, scans: bad}, cfg)
		assert.Error(t, err, "wrong dimension on scan %d", scan)
	}

	_, err := Fit(context.Background(), &scriptedSource{dim: 0, scans: [][][]float32{data}}, cfg)
	assert.Error(t, err, "no dimension")
}

func TestFitDataChangesBetweenPasses(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	a := blob(rng, 60, 0, 0)
	b := blob(rng, 60, 50, 50)
	both := append(append([][]float32(nil), a...), b...)
	// Three levels with one epoch: sample and mini-batch per level, then the
	// final pass. B is missing from the level 2 sample, so B gets no
	// children; later passes still route B's vectors to it, and the final
	// pass sees only A, so B is dropped.
	src := &scriptedSource{dim: 2, scans: [][][]float32{both, both, a, both, both, both, a}}
	h, err := Fit(context.Background(), src, Config{Branching: []int{2, 2, 2}, Epochs: 1, BatchSize: 16, Seed: 3})
	require.NoError(t, err)
	assert.Equal(t, 7, src.n)
	require.Len(t, h.Roots, 1, "B has no vector in the final pass")
	assert.Equal(t, int64(len(a)), h.NumVectors)
	assert.Equal(t, int64(len(a)), h.Roots[0].Count)
}

func TestFitCosineZeroVector(t *testing.T) {
	src := &sliceSource{dim: 2, vecs: [][]float32{{0, 0}, {1, 0}, {0, 1}, {1, 0.1}, {0.1, 1}}, batch: 2}
	h, err := Fit(context.Background(), src, Config{Branching: []int{2}, Metric: MetricCosine, Seed: 1})
	require.NoError(t, err)
	assert.Equal(t, int64(5), h.NumVectors)
}

func TestPathWrongDimension(t *testing.T) {
	h := &Hierarchy{Dim: 2, Roots: []*Node{{Centroid: []float32{0, 0}}}}
	_, err := h.Path([]float32{1})
	assert.Error(t, err)
}

func TestDriftMonitorZeroBaseline(t *testing.T) {
	h := &Hierarchy{Dim: 1, Metric: MetricL2, Roots: []*Node{{Centroid: []float32{0}}}}
	m, err := NewDriftMonitor(h, 1.5, 0)
	require.NoError(t, err)
	require.NoError(t, m.Observe([][]float32{{0}}))
	assert.Equal(t, 1.0, m.Score(), "nothing moved")
	require.NoError(t, m.Observe([][]float32{{1}}))
	assert.Equal(t, 2.5, m.Score(), "any distance from a zero baseline is drift")
	assert.True(t, m.ShouldRebuild())
}
