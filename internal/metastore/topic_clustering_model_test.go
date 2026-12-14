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

package metastore

import (
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

func TestTopicClusteringModelTypes(t *testing.T) {
	task := &topicclusteringpb.Task{TaskId: 42, CollectionId: 7, SegmentIds: []int64{1, 2}}
	got, ok := ModelTypeOf(task)
	require.True(t, ok)
	require.Same(t, TopicClusteringTaskType, got)
	require.Equal(t, []string{"42"}, got.Coordinate(task))
	data, err := got.Marshal(task)
	require.NoError(t, err)
	decoded, err := got.Unmarshal(data)
	require.NoError(t, err)
	require.True(t, proto.Equal(task, decoded.(*topicclusteringpb.Task)))
	_, err = got.Unmarshal([]byte{0xff})
	require.Error(t, err)

	info := &topicclusteringpb.Info{CollectionId: 7, Version: 42, HierarchyPath: "p"}
	got, ok = ModelTypeOf(info)
	require.True(t, ok)
	require.Same(t, TopicClusteringInfoType, got)
	require.Equal(t, []string{"7"}, got.Coordinate(info))
	data, err = got.Marshal(info)
	require.NoError(t, err)
	decoded, err = got.Unmarshal(data)
	require.NoError(t, err)
	require.True(t, proto.Equal(info, decoded.(*topicclusteringpb.Info)))
	_, err = got.Unmarshal([]byte{0xff})
	require.Error(t, err)

	require.Equal(t, ActionUpdate, SaveTopicClusteringTask(task).Type)
	require.Equal(t, ActionDelete, DropTopicClusteringTask(42).Type)
	require.Equal(t, int64(42), DropTopicClusteringTask(42).Entry.(*topicclusteringpb.Task).GetTaskId())
	require.Equal(t, ActionUpdate, SaveTopicClusteringInfo(info).Type)
	require.Equal(t, int64(7), DropTopicClusteringInfo(7).Entry.(*topicclusteringpb.Info).GetCollectionId())
}
