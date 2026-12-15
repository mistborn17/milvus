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

package datanode

import (
	"context"
	"testing"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datanode/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/workerpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func newTopicClusteringTestNode(t *testing.T, run topicclustering.RunFunc) *DataNode {
	node := newPKIndexTestNode(t, failStore{})
	exec := topicclustering.NewExecutor(node.ctx, run)
	exec.Start()
	node.topicClustering = exec
	t.Cleanup(exec.Close)
	return node
}

func topicClusteringProps(taskID int64) map[string]string {
	p := taskcommon.NewProperties(nil)
	p.AppendClusterID("by-dev")
	p.AppendTaskID(taskID)
	p.AppendType(taskcommon.TopicClustering)
	p.AppendTaskSlot(4)
	p.AppendTaskResource(taskcommon.Resource{CPU: 2, Memory: 64 << 20})
	return p
}

func topicClusteringCreate(t *testing.T, node *DataNode, req *topicclusteringpb.Request) *commonpb.Status {
	payload, err := proto.Marshal(req)
	require.NoError(t, err)
	status, err := node.CreateTask(context.Background(), &workerpb.CreateTaskRequest{
		Properties: topicClusteringProps(req.GetTaskId()),
		Payload:    payload,
	})
	require.NoError(t, err)
	return status
}

func topicClusteringQuery(t *testing.T, node *DataNode, taskID int64) (taskcommon.State, string, *topicclusteringpb.Result, *commonpb.Status) {
	resp, err := node.QueryTask(context.Background(), &workerpb.QueryTaskRequest{Properties: topicClusteringProps(taskID)})
	require.NoError(t, err)
	if !merr.Ok(resp.GetStatus()) {
		return taskcommon.None, "", nil, resp.GetStatus()
	}
	props := taskcommon.NewProperties(resp.GetProperties())
	state, err := props.GetTaskState()
	require.NoError(t, err)
	result := &topicclusteringpb.Result{}
	require.NoError(t, proto.Unmarshal(resp.GetPayload(), result))
	return state, props.GetTaskReason(), result, resp.GetStatus()
}

func TestTopicClusteringTasks(t *testing.T) {
	release := make(chan struct{})
	node := newTopicClusteringTestNode(t, func(ctx context.Context, req *topicclusteringpb.Request) (*topicclusteringpb.TaskResult, error) {
		<-release
		if req.GetTaskId() == 2 {
			return nil, errors.New("no vectors")
		}
		return &topicclusteringpb.TaskResult{NumVectors: 10, NumTopics: 3}, nil
	})
	ctx := context.Background()

	idle, err := node.QuerySlot(ctx, &datapb.QuerySlotRequest{})
	require.NoError(t, err)
	require.True(t, merr.Ok(topicClusteringCreate(t, node, &topicclusteringpb.Request{TaskId: 1, Version: 1})))
	require.True(t, merr.Ok(topicClusteringCreate(t, node, &topicclusteringpb.Request{TaskId: 2, Version: 1})))
	busy, err := node.QuerySlot(ctx, &datapb.QuerySlotRequest{})
	require.NoError(t, err)
	assert.Equal(t, idle.GetAvailableSlots()-8, busy.GetAvailableSlots())
	assert.Equal(t, idle.GetAvailableCpu()-4, busy.GetAvailableCpu())
	assert.False(t, busy.GetIdle())

	state, _, _, status := topicClusteringQuery(t, node, 1)
	assert.True(t, merr.Ok(status))
	assert.Equal(t, taskcommon.InProgress, state)

	close(release)
	assert.Eventually(t, func() bool {
		s1, _, _, _ := topicClusteringQuery(t, node, 1)
		s2, _, _, _ := topicClusteringQuery(t, node, 2)
		return s1 == taskcommon.Finished && s2 == taskcommon.Failed
	}, 10*time.Second, 10*time.Millisecond)
	_, _, result, _ := topicClusteringQuery(t, node, 1)
	assert.Equal(t, int64(3), result.GetResult().GetNumTopics())
	_, reason, _, _ := topicClusteringQuery(t, node, 2)
	assert.Equal(t, "no vectors", reason)

	// An unknown task is None, so the coordinator dispatches it again.
	state, _, _, status = topicClusteringQuery(t, node, 3)
	assert.True(t, merr.Ok(status))
	assert.Equal(t, taskcommon.None, state)

	dropStatus, err := node.DropTask(ctx, &workerpb.DropTaskRequest{Properties: topicClusteringProps(1)})
	require.NoError(t, err)
	assert.True(t, merr.Ok(dropStatus))
	state, _, _, _ = topicClusteringQuery(t, node, 1)
	assert.Equal(t, taskcommon.None, state)
}

func TestTopicClusteringCorruptPayload(t *testing.T) {
	node := newTopicClusteringTestNode(t, nil)
	status, err := node.CreateTask(context.Background(), &workerpb.CreateTaskRequest{
		Properties: topicClusteringProps(1),
		Payload:    []byte{0xff, 0xff},
	})
	require.NoError(t, err)
	assert.False(t, merr.Ok(status))
	// A task without an ID is refused.
	assert.False(t, merr.Ok(topicClusteringCreate(t, node, &topicclusteringpb.Request{})))
}

func TestTopicClusteringNotInitialized(t *testing.T) {
	node := newTopicClusteringTestNode(t, nil)
	node.topicClustering = nil
	assert.Zero(t, node.topicClusteringSlots())
	assert.Equal(t, taskcommon.Resource{}, node.topicClusteringResource())
	assert.False(t, merr.Ok(topicClusteringCreate(t, node, &topicclusteringpb.Request{TaskId: 1})))
	_, _, _, status := topicClusteringQuery(t, node, 1)
	assert.False(t, merr.Ok(status))
	dropStatus, err := node.DropTask(context.Background(), &workerpb.DropTaskRequest{Properties: topicClusteringProps(1)})
	require.NoError(t, err)
	assert.False(t, merr.Ok(dropStatus))
	node.closeTopicClustering()
}

func TestRunTopicClusteringRequestErrors(t *testing.T) {
	node := newTopicClusteringTestNode(t, nil)
	ctx := context.Background()
	_, err := node.runTopicClustering(ctx, &topicclusteringpb.Request{TaskId: 1})
	assert.Error(t, err, "no storage config")
	_, err = node.runTopicClustering(ctx, &topicclusteringpb.Request{TaskId: 1, StorageConfig: &indexpb.StorageConfig{StorageType: "local"}})
	assert.Error(t, err, "no primary key")
}

func TestTopicClusteringReadSchema(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: common.RowIDField, Name: "RowID", DataType: schemapb.DataType_Int64},
			{FieldID: common.TimeStampField, Name: "Timestamp", DataType: schemapb.DataType_Int64},
			{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "emb", DataType: schemapb.DataType_FloatVector},
			{FieldID: 102, Name: "other", DataType: schemapb.DataType_FloatVector},
			{FieldID: 103, Name: "text", DataType: schemapb.DataType_VarChar},
		},
		StructArrayFields: []*schemapb.StructArrayFieldSchema{{FieldID: 200, Name: "s"}},
	}
	read := topicClusteringReadSchema(schema, 100, 101)
	ids := make([]int64, 0, len(read.GetFields()))
	for _, f := range read.GetFields() {
		ids = append(ids, f.GetFieldID())
	}
	assert.Equal(t, []int64{common.RowIDField, common.TimeStampField, 100, 101}, ids)
	assert.Empty(t, read.GetStructArrayFields())
	assert.Len(t, schema.GetFields(), 6, "the input schema is not changed")
}
