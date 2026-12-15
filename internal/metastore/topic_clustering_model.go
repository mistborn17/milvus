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
	"reflect"
	"strconv"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

// TopicClusteringTaskType is the model type of topic clustering build and
// drift tasks, values of *topicclusteringpb.Task at
// datacoord-meta/topic-clustering-task/{taskID}.
var TopicClusteringTaskType = RegisterModelType(ModelType{
	Root:   "datacoord-meta/topic-clustering-task",
	Depth:  1,
	GoType: reflect.TypeOf((*topicclusteringpb.Task)(nil)),
	Coordinate: func(v any) []string {
		return []string{strconv.FormatInt(v.(*topicclusteringpb.Task).GetTaskId(), 10)}
	},
	Marshal: func(v any) ([]byte, error) {
		return proto.Marshal(v.(*topicclusteringpb.Task))
	},
	Unmarshal: func(value []byte) (any, error) {
		task := &topicclusteringpb.Task{}
		if err := proto.Unmarshal(value, task); err != nil {
			return nil, err
		}
		return task, nil
	},
})

// TopicClusteringInfoType is the model type of the current topic hierarchy
// of a collection, values of *topicclusteringpb.Info at
// datacoord-meta/topic-clustering-info/{collectionID}.
var TopicClusteringInfoType = RegisterModelType(ModelType{
	Root:   "datacoord-meta/topic-clustering-info",
	Depth:  1,
	GoType: reflect.TypeOf((*topicclusteringpb.Info)(nil)),
	Coordinate: func(v any) []string {
		return []string{strconv.FormatInt(v.(*topicclusteringpb.Info).GetCollectionId(), 10)}
	},
	Marshal: func(v any) ([]byte, error) {
		return proto.Marshal(v.(*topicclusteringpb.Info))
	},
	Unmarshal: func(value []byte) (any, error) {
		info := &topicclusteringpb.Info{}
		if err := proto.Unmarshal(value, info); err != nil {
			return nil, err
		}
		return info, nil
	},
})

// SaveTopicClusteringTask returns an UpdateAction that persists task,
// creating or replacing its record.
func SaveTopicClusteringTask(task *topicclusteringpb.Task) UpdateAction {
	return UpdateAction{Type: ActionUpdate, Entry: task}
}

// DropTopicClusteringTask returns an UpdateAction that removes a task.
func DropTopicClusteringTask(taskID int64) UpdateAction {
	return UpdateAction{Type: ActionDelete, Entry: &topicclusteringpb.Task{TaskId: taskID}}
}

// SaveTopicClusteringInfo returns an UpdateAction that persists the current
// hierarchy of a collection, creating or replacing its record.
func SaveTopicClusteringInfo(info *topicclusteringpb.Info) UpdateAction {
	return UpdateAction{Type: ActionUpdate, Entry: info}
}

// DropTopicClusteringInfo returns an UpdateAction that removes the record of
// a collection's hierarchy.
func DropTopicClusteringInfo(collectionID int64) UpdateAction {
	return UpdateAction{Type: ActionDelete, Entry: &topicclusteringpb.Info{CollectionId: collectionID}}
}
