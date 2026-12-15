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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/metastore"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

type failingList struct{ *fakeCatalog }

func (failingList) List(context.Context, *metastore.ModelType, []string, metastore.ListOptions) (metastore.ListResult, error) {
	return metastore.ListResult{}, errors.New("list failed")
}

func TestMeta(t *testing.T) {
	ctx := context.Background()
	_, err := NewMeta(ctx, failingList{newFakeCatalog()})
	assert.Error(t, err)

	catalog := newFakeCatalog()
	m, err := NewMeta(ctx, catalog)
	require.NoError(t, err)

	task := &topicclusteringpb.Task{TaskId: 1, CollectionId: 10, State: indexpb.JobState_JobStateInit}
	require.NoError(t, m.AddTask(ctx, task))
	assert.Error(t, m.AddTask(ctx, task), "duplicate")
	require.NoError(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: 2, CollectionId: 20, State: indexpb.JobState_JobStateFailed}))
	assert.Equal(t, 1, m.CountActive())
	assert.Empty(t, m.ActiveTasks(20))
	require.NoError(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: 3, CollectionId: 10, State: indexpb.JobState_JobStateInProgress}))
	active := m.ActiveTasks(10)
	require.Len(t, active, 2)
	assert.Equal(t, []int64{1, 3}, []int64{active[0].GetTaskId(), active[1].GetTaskId()})
	require.NoError(t, m.FinishTask(ctx, 3, func(*topicclusteringpb.Info) *topicclusteringpb.Info { return nil }))
	assert.Equal(t, []int64{10, 20}, m.Collections())

	// Reads are copies.
	m.GetTask(1).State = indexpb.JobState_JobStateFinished
	assert.Equal(t, indexpb.JobState_JobStateInit, m.GetTask(1).GetState())

	// A failed write changes nothing.
	catalog.fail = errors.New("down")
	assert.Error(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: 3}))
	assert.Nil(t, m.GetTask(3))
	assert.Error(t, m.UpdateTask(ctx, 1, func(t *topicclusteringpb.Task) bool { t.NodeId = 5; return true }))
	assert.Zero(t, m.GetTask(1).GetNodeId())
	assert.Error(t, m.FinishTask(ctx, 1, func(*topicclusteringpb.Info) *topicclusteringpb.Info { return &topicclusteringpb.Info{Version: 1} }))
	assert.NotNil(t, m.GetTask(1))
	assert.Nil(t, m.GetInfo(10))
	assert.Error(t, m.DropCollection(ctx, 10))
	catalog.fail = nil

	writes := catalog.writes
	require.NoError(t, m.UpdateTask(ctx, 1, func(*topicclusteringpb.Task) bool { return false }))
	assert.Equal(t, writes, catalog.writes, "no change, no write")
	assert.Error(t, m.UpdateTask(ctx, 99, func(*topicclusteringpb.Task) bool { return true }))
	require.NoError(t, m.FinishTask(ctx, 99, nil), "an unknown task is ignored")

	require.NoError(t, m.FinishTask(ctx, 1, func(cur *topicclusteringpb.Info) *topicclusteringpb.Info {
		assert.Nil(t, cur)
		return &topicclusteringpb.Info{Version: 1, HierarchyPath: "p1"}
	}))
	assert.Nil(t, m.GetTask(1))
	assert.Equal(t, int64(10), m.GetInfo(10).GetCollectionId())
	require.NoError(t, m.UpdateInfo(ctx, 10, func(i *topicclusteringpb.Info) bool { i.LastDriftScore = 2; return true }))
	require.NoError(t, m.UpdateInfo(ctx, 11, func(i *topicclusteringpb.Info) bool { return true }), "no hierarchy, nothing to update")
	assert.Len(t, m.Infos(), 1)
	assert.Len(t, m.Tasks(), 1)

	// Reload from the catalog.
	again, err := NewMeta(ctx, catalog)
	require.NoError(t, err)
	assert.Equal(t, 2.0, again.GetInfo(10).GetLastDriftScore())
	assert.NotNil(t, again.GetTask(2))

	require.NoError(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: 4, CollectionId: 10, State: indexpb.JobState_JobStateInit}))
	require.NoError(t, m.DropCollection(ctx, 10))
	assert.Nil(t, m.GetInfo(10))
	assert.Nil(t, m.GetTask(4))
	require.NoError(t, m.DropCollection(ctx, 10), "nothing left to drop")
	assert.Equal(t, []int64{20}, m.Collections())
}
