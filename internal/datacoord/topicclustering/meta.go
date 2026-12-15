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
	"sort"
	"sync"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Catalog is the part of the DataCoord catalog the meta writes to.
type Catalog interface {
	Update(ctx context.Context, actions ...metastore.UpdateAction) error
	List(ctx context.Context, t *metastore.ModelType, coordinate []string, opts metastore.ListOptions) (metastore.ListResult, error)
}

// Meta holds the topic clustering tasks and the current hierarchy of each
// collection. Every change is written to the catalog before it is applied
// in memory, and every read returns a copy.
type Meta struct {
	mu      sync.RWMutex
	catalog Catalog
	tasks   map[int64]*topicclusteringpb.Task
	infos   map[int64]*topicclusteringpb.Info
}

// NewMeta loads the tasks and hierarchies from the catalog.
func NewMeta(ctx context.Context, catalog Catalog) (*Meta, error) {
	m := &Meta{
		catalog: catalog,
		tasks:   make(map[int64]*topicclusteringpb.Task),
		infos:   make(map[int64]*topicclusteringpb.Info),
	}
	tasks, err := catalog.List(ctx, metastore.TopicClusteringTaskType, nil, metastore.ListOptions{})
	if err != nil {
		return nil, err
	}
	for _, v := range tasks.Values {
		t := v.(*topicclusteringpb.Task)
		m.tasks[t.GetTaskId()] = t
	}
	infos, err := catalog.List(ctx, metastore.TopicClusteringInfoType, nil, metastore.ListOptions{})
	if err != nil {
		return nil, err
	}
	for _, v := range infos.Values {
		info := v.(*topicclusteringpb.Info)
		m.infos[info.GetCollectionId()] = info
	}
	return m, nil
}

func cloneTask(t *topicclusteringpb.Task) *topicclusteringpb.Task {
	if t == nil {
		return nil
	}
	return proto.Clone(t).(*topicclusteringpb.Task)
}

func cloneInfo(i *topicclusteringpb.Info) *topicclusteringpb.Info {
	if i == nil {
		return nil
	}
	return proto.Clone(i).(*topicclusteringpb.Info)
}

// IsActive reports whether a task still has work to do.
func IsActive(t *topicclusteringpb.Task) bool {
	switch t.GetState() {
	case indexpb.JobState_JobStateInit, indexpb.JobState_JobStateInProgress, indexpb.JobState_JobStateRetry:
		return true
	}
	return false
}

// GetTask returns a copy of a task, or nil.
func (m *Meta) GetTask(taskID int64) *topicclusteringpb.Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return cloneTask(m.tasks[taskID])
}

// Tasks returns a copy of every task, ordered by task ID.
func (m *Meta) Tasks() []*topicclusteringpb.Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]*topicclusteringpb.Task, 0, len(m.tasks))
	for _, t := range m.tasks {
		out = append(out, cloneTask(t))
	}
	sort.Slice(out, func(i, j int) bool { return out[i].GetTaskId() < out[j].GetTaskId() })
	return out
}

// ActiveTasks returns the active tasks of a collection, by task ID. A
// collection runs either one build or any number of summarize tasks.
func (m *Meta) ActiveTasks(collectionID int64) []*topicclusteringpb.Task {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var out []*topicclusteringpb.Task
	for _, t := range m.tasks {
		if t.GetCollectionId() == collectionID && IsActive(t) {
			out = append(out, cloneTask(t))
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].GetTaskId() < out[j].GetTaskId() })
	return out
}

// CountActive returns the number of active tasks.
func (m *Meta) CountActive() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	n := 0
	for _, t := range m.tasks {
		if IsActive(t) {
			n++
		}
	}
	return n
}

// GetInfo returns a copy of the current hierarchy of a collection, or nil.
func (m *Meta) GetInfo(collectionID int64) *topicclusteringpb.Info {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return cloneInfo(m.infos[collectionID])
}

// Infos returns a copy of every hierarchy, ordered by collection ID.
func (m *Meta) Infos() []*topicclusteringpb.Info {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]*topicclusteringpb.Info, 0, len(m.infos))
	for _, i := range m.infos {
		out = append(out, cloneInfo(i))
	}
	sort.Slice(out, func(i, j int) bool { return out[i].GetCollectionId() < out[j].GetCollectionId() })
	return out
}

// AddTask saves a new task.
func (m *Meta) AddTask(ctx context.Context, t *topicclusteringpb.Task) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if _, ok := m.tasks[t.GetTaskId()]; ok {
		return merr.WrapErrServiceInternalMsg("topic clustering task %d already exists", t.GetTaskId())
	}
	t = cloneTask(t)
	if err := m.catalog.Update(ctx, metastore.SaveTopicClusteringTask(t)); err != nil {
		return err
	}
	m.tasks[t.GetTaskId()] = t
	return nil
}

// UpdateTask applies fn to a copy of a task and saves it. fn returns false
// to leave the task unchanged.
func (m *Meta) UpdateTask(ctx context.Context, taskID int64, fn func(*topicclusteringpb.Task) bool) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	old, ok := m.tasks[taskID]
	if !ok {
		return merr.WrapErrServiceInternalMsg("topic clustering task %d not found", taskID)
	}
	t := cloneTask(old)
	if !fn(t) {
		return nil
	}
	if err := m.catalog.Update(ctx, metastore.SaveTopicClusteringTask(t)); err != nil {
		return err
	}
	m.tasks[taskID] = t
	return nil
}

// FinishTask records the end of a task in one catalog write: the task is
// removed and, when update returns a hierarchy, it replaces the current one
// of the task's collection. update gets a copy of the current hierarchy
// (nil when there is none) and returns the new one, or nil to keep it.
//
// A task that is no longer in the meta (the collection was cleaned up
// while it ran) changes nothing.
func (m *Meta) FinishTask(ctx context.Context, taskID int64, update func(current *topicclusteringpb.Info) *topicclusteringpb.Info) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	t, ok := m.tasks[taskID]
	if !ok {
		return nil
	}
	next := update(cloneInfo(m.infos[t.GetCollectionId()]))
	actions := []metastore.UpdateAction{metastore.DropTopicClusteringTask(taskID)}
	if next != nil {
		next.CollectionId = t.GetCollectionId()
		actions = append(actions, metastore.SaveTopicClusteringInfo(next))
	}
	if err := m.catalog.Update(ctx, actions...); err != nil {
		return err
	}
	delete(m.tasks, taskID)
	if next != nil {
		m.infos[next.GetCollectionId()] = next
	}
	return nil
}

// UpdateInfo applies fn to a copy of the current hierarchy of a collection
// and saves it. fn returns false to leave it unchanged.
func (m *Meta) UpdateInfo(ctx context.Context, collectionID int64, fn func(*topicclusteringpb.Info) bool) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	old, ok := m.infos[collectionID]
	if !ok {
		return nil
	}
	info := cloneInfo(old)
	if !fn(info) {
		return nil
	}
	if err := m.catalog.Update(ctx, metastore.SaveTopicClusteringInfo(info)); err != nil {
		return err
	}
	m.infos[collectionID] = info
	return nil
}

// DropCollection removes the hierarchy and every task of a collection in
// one catalog write.
func (m *Meta) DropCollection(ctx context.Context, collectionID int64) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	var actions []metastore.UpdateAction
	var taskIDs []int64
	for id, t := range m.tasks {
		if t.GetCollectionId() == collectionID {
			actions = append(actions, metastore.DropTopicClusteringTask(id))
			taskIDs = append(taskIDs, id)
		}
	}
	_, hasInfo := m.infos[collectionID]
	if hasInfo {
		actions = append(actions, metastore.DropTopicClusteringInfo(collectionID))
	}
	if len(actions) == 0 {
		return nil
	}
	if err := m.catalog.Update(ctx, actions...); err != nil {
		return err
	}
	for _, id := range taskIDs {
		delete(m.tasks, id)
	}
	delete(m.infos, collectionID)
	return nil
}

// Collections returns the IDs of the collections that have a hierarchy or
// a task.
func (m *Meta) Collections() []int64 {
	m.mu.RLock()
	defer m.mu.RUnlock()
	seen := make(map[int64]struct{})
	for id := range m.infos {
		seen[id] = struct{}{}
	}
	for _, t := range m.tasks {
		seen[t.GetCollectionId()] = struct{}{}
	}
	out := make([]int64, 0, len(seen))
	for id := range seen {
		out = append(out, id)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}
