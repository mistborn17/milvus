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
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"sync"
	"testing"

	"github.com/apache/arrow/go/v17/arrow"
	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/apache/arrow/go/v17/arrow/memory"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestMain(m *testing.M) {
	paramtable.Init()
	os.Exit(m.Run())
}

const (
	testPK  = int64(100)
	testVec = int64(101)
)

// row is one test row; a nil vector is a null.
type row struct {
	pk  any
	ts  int64
	vec []float32
}

type fakeRecord struct {
	cols map[int64]arrow.Array
	n    int
}

func (r *fakeRecord) Column(id int64) arrow.Array { return r.cols[id] }
func (r *fakeRecord) Len() int                    { return r.n }

func vecBytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

// record builds one record. binaryVec stores vectors as variable-length
// binary, the way some readers return nullable vectors.
func record(dim int, binaryVec bool, rows ...row) *fakeRecord {
	mem := memory.NewGoAllocator()
	var vb array.Builder
	if binaryVec {
		vb = array.NewBinaryBuilder(mem, arrow.BinaryTypes.Binary)
	} else {
		vb = array.NewFixedSizeBinaryBuilder(mem, &arrow.FixedSizeBinaryType{ByteWidth: dim * 4})
	}
	ib := array.NewInt64Builder(mem)
	sb := array.NewStringBuilder(mem)
	tb := array.NewInt64Builder(mem)
	stringPK := false
	for _, r := range rows {
		switch pk := r.pk.(type) {
		case int64:
			ib.Append(pk)
		case string:
			stringPK = true
			sb.Append(pk)
		}
		tb.Append(r.ts)
		if r.vec == nil {
			vb.AppendNull()
			continue
		}
		switch b := vb.(type) {
		case *array.BinaryBuilder:
			b.Append(vecBytes(r.vec))
		case *array.FixedSizeBinaryBuilder:
			b.Append(vecBytes(r.vec))
		}
	}
	pks := ib.NewArray()
	if stringPK {
		pks = sb.NewArray()
	}
	return &fakeRecord{n: len(rows), cols: map[int64]arrow.Array{
		testPK:                pks,
		testVec:               vb.NewArray(),
		common.TimeStampField: tb.NewArray(),
	}}
}

type fakeReader struct {
	recs   []Record
	err    error
	closed *bool
}

func (r *fakeReader) Next() (Record, error) {
	if len(r.recs) == 0 {
		if r.err != nil {
			return nil, r.err
		}
		return nil, io.EOF
	}
	rec := r.recs[0]
	r.recs = r.recs[1:]
	return rec, nil
}

func (r *fakeReader) Close() error {
	if r.closed != nil {
		*r.closed = true
	}
	return nil
}

func segment(id int64, recs ...Record) Segment {
	return Segment{ID: id, Open: func(context.Context) (RecordReader, error) {
		return &fakeReader{recs: append([]Record(nil), recs...)}, nil
	}}
}

type memStorage struct {
	mu       sync.Mutex
	files    map[string][]byte
	writeErr error
}

func newMemStorage() *memStorage { return &memStorage{files: make(map[string][]byte)} }

func (s *memStorage) Read(_ context.Context, p string) ([]byte, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	d, ok := s.files[p]
	if !ok {
		return nil, merr.WrapErrIoKeyNotFound(p)
	}
	return d, nil
}

func (s *memStorage) Write(_ context.Context, p string, d []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.writeErr != nil {
		return s.writeErr
	}
	s.files[p] = d
	return nil
}

func testSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: testPK, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: testVec, Name: "emb", DataType: schemapb.DataType_FloatVector},
	}}
}

var errBoom = errors.New("boom")
