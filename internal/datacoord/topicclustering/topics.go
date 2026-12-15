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
	"encoding/json"
	"strings"
	"time"

	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// TaskView describes a task a collection is waiting on.
type TaskView struct {
	TaskID   int64  `json:"task_id"`
	Type     string `json:"type"`
	State    string `json:"state"`
	Reason   string `json:"reason,omitempty"`
	Segments int    `json:"segments"`
}

// TopicsView is the answer of the /_dc/topics route.
type TopicsView struct {
	CollectionID       int64             `json:"collection_id"`
	FieldID            int64             `json:"field_id"`
	Metric             string            `json:"metric"`
	Levels             []int32           `json:"levels"`
	Version            int64             `json:"version"`
	BuildTime          string            `json:"build_time"`
	BuildReason        string            `json:"build_reason"`
	NumVectors         int64             `json:"num_vectors"`
	NumTopics          int64             `json:"num_topics"`
	BaselineDistance   float64           `json:"baseline_distance"`
	LastDriftScore     float64           `json:"last_drift_score"`
	LastDriftTime      string            `json:"last_drift_time,omitempty"`
	RebuildPending     bool              `json:"rebuild_pending"`
	SummarizedSegments int64             `json:"summarized_segments"`
	PendingTasks       []*TaskView       `json:"pending_tasks,omitempty"`
	Hierarchy          *engine.Hierarchy `json:"hierarchy"`
}

func formatMillis(ms int64) string {
	if ms == 0 {
		return ""
	}
	return time.UnixMilli(ms).UTC().Format(time.RFC3339)
}

func taskViews(tasks []*topicclusteringpb.Task) []*TaskView {
	out := make([]*TaskView, 0, len(tasks))
	for _, t := range tasks {
		out = append(out, &TaskView{
			TaskID:   t.GetTaskId(),
			Type:     strings.ToLower(strings.TrimPrefix(t.GetType().String(), "TaskType")),
			State:    strings.TrimPrefix(t.GetState().String(), "JobState"),
			Reason:   t.GetFailReason(),
			Segments: len(t.GetSegmentIds()),
		})
	}
	return out
}

// DescribeJSON returns the current topic hierarchy of a collection with its
// build and drift state, as JSON.
func (i *Inspector) DescribeJSON(ctx context.Context, collectionID int64) (string, error) {
	if collectionID <= 0 {
		return "", merr.WrapErrParameterInvalidMsg("collection_id is required")
	}
	info := i.meta.GetInfo(collectionID)
	active := i.meta.ActiveTasks(collectionID)
	if info.GetHierarchyPath() == "" {
		if len(active) > 0 {
			data, err := json.Marshal(map[string]any{"collection_id": collectionID, "pending_tasks": taskViews(active)})
			return string(data), err
		}
		return "", merr.WrapErrParameterInvalidMsg("collection %d has no topic hierarchy: topic clustering is off, or the first build has not run yet", collectionID)
	}
	data, err := i.env.Read(ctx, info.GetHierarchyPath())
	if err != nil {
		return "", err
	}
	h, err := engine.Unmarshal(data)
	if err != nil {
		return "", err
	}
	view := TopicsView{
		CollectionID:       collectionID,
		FieldID:            info.GetSettings().GetFieldId(),
		Metric:             info.GetSettings().GetMetric(),
		Levels:             info.GetSettings().GetLevels(),
		Version:            info.GetVersion(),
		BuildTime:          formatMillis(info.GetBuildTime()),
		BuildReason:        reasonLabel(info.GetBuildReason()),
		NumVectors:         info.GetNumVectors(),
		NumTopics:          info.GetNumTopics(),
		BaselineDistance:   info.GetBaselineDistance(),
		LastDriftScore:     info.GetLastDriftScore(),
		LastDriftTime:      formatMillis(info.GetLastDriftTime()),
		RebuildPending:     info.GetRebuildPending(),
		SummarizedSegments: int64(len(info.GetSummarizedSegmentIds())),
		PendingTasks:       taskViews(active),
		Hierarchy:          h,
	}
	out, err := json.Marshal(view)
	if err != nil {
		return "", err
	}
	return string(out), nil
}
