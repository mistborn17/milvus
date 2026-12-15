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
	"fmt"
	"os"
	"sort"
	"strings"
	"sync"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	globalTask "github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/internal/metastore"
	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

func TestMain(m *testing.M) {
	paramtable.Init()
	os.Exit(m.Run())
}

// fakeCatalog keeps records in memory and can fail every write.
type fakeCatalog struct {
	mu      sync.Mutex
	records map[string]any
	fail    error
	writes  int
}

func newFakeCatalog() *fakeCatalog { return &fakeCatalog{records: make(map[string]any)} }

func catalogKey(t *metastore.ModelType, coord []string) string {
	return t.Root + "/" + strings.Join(coord, "/")
}

func (c *fakeCatalog) Update(ctx context.Context, actions ...metastore.UpdateAction) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.fail != nil {
		return c.fail
	}
	c.writes++
	for _, a := range actions {
		t, ok := metastore.ModelTypeOf(a.Entry)
		if !ok {
			return fmt.Errorf("unregistered entry %T", a.Entry)
		}
		key := catalogKey(t, t.Coordinate(a.Entry))
		if a.Type == metastore.ActionDelete {
			delete(c.records, key)
			continue
		}
		data, err := t.Marshal(a.Entry)
		if err != nil {
			return err
		}
		v, err := t.Unmarshal(data)
		if err != nil {
			return err
		}
		c.records[key] = v
	}
	return nil
}

func (c *fakeCatalog) List(ctx context.Context, t *metastore.ModelType, coordinate []string, opts metastore.ListOptions) (metastore.ListResult, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var keys []string
	for k := range c.records {
		if strings.HasPrefix(k, t.Root+"/") {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	res := metastore.ListResult{}
	for _, k := range keys {
		res.Values = append(res.Values, c.records[k])
	}
	return res, nil
}

// fakeEnv is a coordinator with collections, segments and object storage
// in memory.
type fakeEnv struct {
	mu          sync.Mutex
	collections map[int64]CollectionView
	segments    map[int64][]SegmentView
	metrics     map[int64]string
	files       map[string][]byte
	binlogsErr  error
	pluginErr   error
	removeErr   error
	removeFail  map[string]bool
	removed     []string
}

func newFakeEnv() *fakeEnv {
	return &fakeEnv{
		collections: make(map[int64]CollectionView),
		segments:    make(map[int64][]SegmentView),
		metrics:     make(map[int64]string),
		files:       make(map[string][]byte),
	}
}

func testSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "emb", DataType: schemapb.DataType_FloatVector, TypeParams: []*commonpb.KeyValuePair{{Key: "dim", Value: "4"}}},
	}}
}

func (e *fakeEnv) addCollection(id int64, props map[string]string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.collections[id] = CollectionView{ID: id, Schema: testSchema(), Properties: props}
}

func (e *fakeEnv) setSegments(collID int64, segs ...SegmentView) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.segments[collID] = segs
}

func (e *fakeEnv) Collections() []CollectionView {
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []CollectionView
	for _, c := range e.collections {
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

func (e *fakeEnv) Collection(id int64) (CollectionView, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()
	c, ok := e.collections[id]
	return c, ok
}

func (e *fakeEnv) Segments(collID int64) []SegmentView {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]SegmentView(nil), e.segments[collID]...)
}

func (e *fakeEnv) IndexMetric(collID, fieldID int64) string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.metrics[collID]
}

func (e *fakeEnv) SegmentBinlogs(ctx context.Context, collID int64, ids []int64) ([]*datapb.CompactionSegmentBinlogs, error) {
	if e.binlogsErr != nil {
		return nil, e.binlogsErr
	}
	out := make([]*datapb.CompactionSegmentBinlogs, 0, len(ids))
	for _, id := range ids {
		out = append(out, &datapb.CompactionSegmentBinlogs{SegmentID: id, CollectionID: collID})
	}
	return out, nil
}

func (e *fakeEnv) StorageConfig() *indexpb.StorageConfig {
	return &indexpb.StorageConfig{RootPath: "files"}
}
func (e *fakeEnv) StorageRoot() string { return "files" }

func (e *fakeEnv) PluginContext(int64, *schemapb.CollectionSchema) ([]*commonpb.KeyValuePair, error) {
	return nil, e.pluginErr
}

func (e *fakeEnv) Price(raw int64) taskcommon.Resource {
	return taskcommon.Resource{CPU: 1, Memory: max(raw, 1)}
}

func (e *fakeEnv) Read(ctx context.Context, p string) ([]byte, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	data, ok := e.files[p]
	if !ok {
		return nil, merr.WrapErrIoKeyNotFound(p)
	}
	return data, nil
}

func (e *fakeEnv) Remove(ctx context.Context, p string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.removeErr != nil {
		return e.removeErr
	}
	if e.removeFail[p] {
		return fmt.Errorf("cannot remove %s", p)
	}
	delete(e.files, p)
	e.removed = append(e.removed, p)
	return nil
}

func (e *fakeEnv) RemoveWithPrefix(ctx context.Context, prefix string) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.removeErr != nil {
		return e.removeErr
	}
	for p := range e.files {
		if strings.HasPrefix(p, prefix) {
			delete(e.files, p)
		}
	}
	e.removed = append(e.removed, prefix)
	return nil
}

// fakeScheduler records what the inspector hands it.
type fakeScheduler struct {
	mu       sync.Mutex
	enqueued []globalTask.Task
	aborted  []int64
}

func (s *fakeScheduler) Enqueue(t globalTask.Task) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.enqueued = append(s.enqueued, t)
}

func (s *fakeScheduler) RemoveTask(int64) {}

func (s *fakeScheduler) AbortAndRemoveTask(id int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.aborted = append(s.aborted, id)
}

func (s *fakeScheduler) Finalize(id int64, cleanup func())       { cleanup() }
func (s *fakeScheduler) GetPendingTaskCount(taskcommon.Type) int { return 0 }
func (s *fakeScheduler) Start()                                  {}
func (s *fakeScheduler) Stop()                                   {}
func (s *fakeScheduler) last() *clusteringTask {
	return s.enqueued[len(s.enqueued)-1].(*clusteringTask)
}
func (s *fakeScheduler) count() int { return len(s.enqueued) }

var _ globalTask.GlobalScheduler = (*fakeScheduler)(nil)

type fakeAlloc struct {
	next int64
	err  error
}

func (a *fakeAlloc) AllocID(context.Context) (int64, error) {
	if a.err != nil {
		return 0, a.err
	}
	a.next++
	return a.next, nil
}

func enabledProps(levels string) map[string]string {
	return map[string]string{engine.PropEnabled: "true", engine.PropLevels: levels}
}

func rows(id int64, n int64, from ...int64) SegmentView {
	return SegmentView{ID: id, NumRows: n, CompactionFrom: from}
}

func ids(segs ...int64) []int64 { return segs }

func pathFor(collID, fieldID, taskID int64) string {
	return HierarchyPath("files", collID, fieldID, taskID)
}
