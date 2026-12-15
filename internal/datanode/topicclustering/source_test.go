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
	"testing"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/common"
)

func collect(t *testing.T, src *segmentSource) [][]float32 {
	var out [][]float32
	var sizes []int
	err := src.Scan(context.Background(), func(b [][]float32) error {
		sizes = append(sizes, len(b))
		out = append(out, b...)
		return nil
	})
	require.NoError(t, err)
	for _, n := range sizes {
		assert.LessOrEqual(t, n, max(src.batchSize, 1))
	}
	return out
}

func TestSegmentSource(t *testing.T) {
	recA := record(2, false,
		row{int64(1), 10, []float32{1, 2}},
		row{int64(2), 10, nil}, // null vector
		row{int64(3), 10, []float32{3, 4}},
	)
	recB := record(2, true,
		row{int64(4), 20, []float32{5, 6}},
		row{int64(5), 20, []float32{7, 8}},
	)
	recC := record(2, false, row{"x", 30, []float32{9, 10}}, row{"y", 30, []float32{11, 12}})

	segB := segment(2, recB)
	segB.Keep = func(pk any, ts uint64) bool { return pk.(int64) != 5 && ts == 20 }
	segC := segment(3, recC)
	segC.Keep = func(pk any, ts uint64) bool { return pk.(string) == "y" }
	src := &segmentSource{dim: 2, fieldID: testVec, pkFieldID: testPK, batchSize: 2, segments: []Segment{segment(1, recA), segB, segC}}
	assert.Equal(t, 2, src.Dim())
	got := collect(t, src)
	assert.Equal(t, [][]float32{{1, 2}, {3, 4}, {5, 6}, {11, 12}}, got)

	// A second pass reads the same rows: every Scan opens the segments again.
	assert.Equal(t, got, collect(t, src))

	// Batches do not share memory: a kept vector stays as it was.
	first := [][]float32{}
	require.NoError(t, src.Scan(context.Background(), func(b [][]float32) error {
		first = append(first, b...)
		return nil
	}))
	assert.Equal(t, got, first)

	// A batch size of zero is one vector per batch.
	src.batchSize = 0
	assert.Len(t, collect(t, src), 4)

	// Nothing to read.
	empty := &segmentSource{dim: 2, fieldID: testVec, pkFieldID: testPK, batchSize: 8}
	assert.Empty(t, collect(t, empty))
}

func TestSegmentSourceErrors(t *testing.T) {
	ctx := context.Background()
	noop := func([][]float32) error { return nil }
	good := record(2, false, row{int64(1), 1, []float32{1, 2}})
	keepAll := func(any, uint64) bool { return true }

	cases := map[string]Segment{
		"open":             {ID: 1, Open: func(context.Context) (RecordReader, error) { return nil, errBoom }},
		"next":             {ID: 1, Open: func(context.Context) (RecordReader, error) { return &fakeReader{err: errBoom}, nil }},
		"no vector column": segment(1, &fakeRecord{n: 1, cols: map[int64]arrow.Array{}}),
		"no pk column": func() Segment {
			s := segment(1, &fakeRecord{n: 1, cols: map[int64]arrow.Array{testVec: good.cols[testVec]}})
			s.Keep = keepAll
			return s
		}(),
		"pk type": func() Segment {
			s := segment(1, &fakeRecord{n: 1, cols: map[int64]arrow.Array{testVec: good.cols[testVec], testPK: good.cols[testVec], common.TimeStampField: good.cols[common.TimeStampField]}})
			s.Keep = keepAll
			return s
		}(),
		"ts type": func() Segment {
			s := segment(1, &fakeRecord{n: 1, cols: map[int64]arrow.Array{testVec: good.cols[testVec], testPK: good.cols[testPK], common.TimeStampField: good.cols[testVec]}})
			s.Keep = keepAll
			return s
		}(),
		"vector type":  segment(1, &fakeRecord{n: 1, cols: map[int64]arrow.Array{testVec: good.cols[testPK]}}),
		"vector width": segment(1, record(3, false, row{int64(1), 1, []float32{1, 2, 3}})),
	}
	for name, seg := range cases {
		t.Run(name, func(t *testing.T) {
			src := &segmentSource{dim: 2, fieldID: testVec, pkFieldID: testPK, batchSize: 4, segments: []Segment{seg}}
			assert.Error(t, src.Scan(ctx, noop))
		})
	}

	// The callback's error stops the scan, mid-way and at the end.
	src := &segmentSource{dim: 2, fieldID: testVec, pkFieldID: testPK, batchSize: 1, segments: []Segment{segment(1, good)}}
	assert.ErrorIs(t, src.Scan(ctx, func([][]float32) error { return errBoom }), errBoom)
	src.batchSize = 4
	assert.ErrorIs(t, src.Scan(ctx, func([][]float32) error { return errBoom }), errBoom)

	// A cancelled context stops the scan.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	assert.ErrorIs(t, src.Scan(cctx, noop), context.Canceled)

	// The reader is closed after a pass.
	closed := false
	src.segments = []Segment{{ID: 1, Open: func(context.Context) (RecordReader, error) {
		return &fakeReader{recs: []Record{good}, closed: &closed}, nil
	}}}
	require.NoError(t, src.Scan(ctx, noop))
	assert.True(t, closed)
}
