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
	"io"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/apache/arrow/go/v17/arrow/array"

	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Record is a batch of rows read from a segment, by field ID.
type Record interface {
	Column(fieldID int64) arrow.Array
	Len() int
}

// RecordReader is one pass over the rows of a segment. Next returns io.EOF
// at the end. A record is valid until the next call of Next or Close.
type RecordReader interface {
	Next() (Record, error)
	Close() error
}

// Segment is one input segment of a task.
type Segment struct {
	ID int64
	// Open starts a pass over the segment's rows. Each Scan opens it again.
	Open func(ctx context.Context) (RecordReader, error)
	// Keep reports whether a row is live: not deleted and not expired. Nil
	// keeps every row.
	Keep func(pk any, ts uint64) bool
}

// segmentSource feeds the float vectors of the live rows of segments to the
// clustering engine, in batches of batchSize.
type segmentSource struct {
	dim       int
	fieldID   int64
	pkFieldID int64
	batchSize int
	segments  []Segment
}

func (s *segmentSource) Dim() int { return s.dim }

// Scan reads every segment once. Rows whose vector is null are skipped.
func (s *segmentSource) Scan(ctx context.Context, fn func(batch [][]float32) error) error {
	batchSize := max(s.batchSize, 1)
	buf := newBatch(batchSize, s.dim)
	flush := func() error {
		if buf.len() == 0 {
			return nil
		}
		err := fn(buf.vectors())
		// The engine may keep vectors of a batch, so every batch gets new memory.
		buf = newBatch(batchSize, s.dim)
		return err
	}
	for _, seg := range s.segments {
		if err := s.scanSegment(ctx, seg, func(v []byte) error {
			buf.add(v)
			if buf.len() == batchSize {
				return flush()
			}
			return nil
		}); err != nil {
			return err
		}
	}
	return flush()
}

func (s *segmentSource) scanSegment(ctx context.Context, seg Segment, add func(v []byte) error) error {
	reader, err := seg.Open(ctx)
	if err != nil {
		return err
	}
	defer reader.Close()
	width := s.dim * arrow.Float32SizeBytes
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		rec, err := reader.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		vectors := rec.Column(s.fieldID)
		if vectors == nil {
			return merr.WrapErrServiceInternalMsg("segment %d has no column for vector field %d", seg.ID, s.fieldID)
		}
		var pks, tss arrow.Array
		if seg.Keep != nil {
			pks, tss = rec.Column(s.pkFieldID), rec.Column(common.TimeStampField)
			if pks == nil || tss == nil {
				return merr.WrapErrServiceInternalMsg("segment %d has no primary key or timestamp column", seg.ID)
			}
		}
		for i := 0; i < rec.Len(); i++ {
			if vectors.IsNull(i) {
				continue
			}
			if seg.Keep != nil {
				pk, err := primaryKey(pks, i)
				if err != nil {
					return err
				}
				ts, ok := tss.(*array.Int64)
				if !ok {
					return merr.WrapErrServiceInternalMsg("unexpected timestamp column type %s", tss.DataType())
				}
				if !seg.Keep(pk, uint64(ts.Value(i))) {
					continue
				}
			}
			v, err := vectorBytes(vectors, i)
			if err != nil {
				return err
			}
			if len(v) != width {
				return merr.WrapErrServiceInternalMsg("segment %d: vector of %d bytes, want %d for dim %d", seg.ID, len(v), width, s.dim)
			}
			if err := add(v); err != nil {
				return err
			}
		}
	}
}

func primaryKey(a arrow.Array, i int) (any, error) {
	switch arr := a.(type) {
	case *array.Int64:
		return arr.Value(i), nil
	case *array.String:
		return arr.Value(i), nil
	default:
		return nil, merr.WrapErrServiceInternalMsg("unexpected primary key column type %s", a.DataType())
	}
}

func vectorBytes(a arrow.Array, i int) ([]byte, error) {
	switch arr := a.(type) {
	case *array.FixedSizeBinary:
		return arr.Value(i), nil
	case *array.Binary:
		return arr.Value(i), nil
	default:
		return nil, merr.WrapErrServiceInternalMsg("unexpected float vector column type %s", a.DataType())
	}
}

// batch copies vectors out of arrow buffers, which are only valid until
// the reader moves on, into one block of memory.
type batch struct {
	dim  int
	data []float32
	n    int
}

func newBatch(size, dim int) *batch {
	return &batch{dim: dim, data: make([]float32, size*dim)}
}

func (b *batch) add(v []byte) {
	copy(b.data[b.n*b.dim:(b.n+1)*b.dim], arrow.Float32Traits.CastFromBytes(v))
	b.n++
}

func (b *batch) len() int { return b.n }

func (b *batch) vectors() [][]float32 {
	out := make([][]float32, b.n)
	for i := range out {
		out[i] = b.data[i*b.dim : (i+1)*b.dim : (i+1)*b.dim]
	}
	return out
}
