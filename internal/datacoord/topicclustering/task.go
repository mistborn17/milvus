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
	"time"

	"github.com/milvus-io/milvus/internal/datacoord/session"
	globalTask "github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// clusteringTask runs one build or drift check through the global task
// scheduler. The scheduler serializes the calls on one task.
type clusteringTask struct {
	*topicclusteringpb.Task
	times *taskcommon.Times
	insp  *Inspector
}

var _ globalTask.Task = (*clusteringTask)(nil)

func newClusteringTask(t *topicclusteringpb.Task, insp *Inspector) *clusteringTask {
	return &clusteringTask{Task: cloneTask(t), times: taskcommon.NewTimes(), insp: insp}
}

func (t *clusteringTask) GetTaskID() int64               { return t.GetTaskId() }
func (t *clusteringTask) GetTaskType() taskcommon.Type   { return taskcommon.TopicClustering }
func (t *clusteringTask) GetTaskState() taskcommon.State { return t.GetState() }
func (t *clusteringTask) GetTaskVersion() int64          { return t.GetVersion() }

func (t *clusteringTask) GetTaskSlot() int64 {
	return max(t.insp.params().TaskSlot, 1)
}

func (t *clusteringTask) GetTaskResource() taskcommon.Resource {
	return t.insp.env.Price(RawBytes(t.insp.params(), t.Task))
}

func (t *clusteringTask) SetTaskTime(timeType taskcommon.TimeType, tm time.Time) {
	t.times.SetTaskTime(timeType, tm)
}

func (t *clusteringTask) GetTaskTime(timeType taskcommon.TimeType) time.Time {
	return timeType.GetTaskTime(t.times)
}

func (t *clusteringTask) log() *mlog.Logger {
	return mlog.With(mlog.FieldTaskID(t.GetTaskId()), mlog.FieldCollectionID(t.GetCollectionId()),
		mlog.String("type", t.GetType().String()), mlog.Int64("nodeID", t.GetNodeId()))
}

// setState saves a new state. On a write failure the task keeps its old
// state, so the scheduler tries again.
func (t *clusteringTask) setState(state indexpb.JobState, reason string) bool {
	err := t.insp.meta.UpdateTask(context.TODO(), t.GetTaskId(), func(task *topicclusteringpb.Task) bool {
		task.State = state
		task.FailReason = reason
		return true
	})
	if err != nil {
		t.log().Warn(context.TODO(), "failed to save the state of a topic clustering task", mlog.Err(err))
		return false
	}
	t.State = state
	t.FailReason = reason
	return true
}

// finish records a terminal result. When the meta write fails the task
// keeps its state and is queried again.
func (t *clusteringTask) finish(state indexpb.JobState, reason string, result *topicclusteringpb.TaskResult) {
	if err := t.insp.finishTask(context.TODO(), t.Task, state, reason, result); err != nil {
		t.log().Warn(context.TODO(), "failed to record the end of a topic clustering task", mlog.Err(err))
		return
	}
	t.State = state
	t.FailReason = reason
}

func (t *clusteringTask) CreateTaskOnWorker(nodeID int64, cluster session.Cluster, resource taskcommon.Resource) {
	ctx := context.TODO()
	if t.insp.meta.GetTask(t.GetTaskId()) == nil {
		t.log().Info(ctx, "topic clustering task is no longer in meta, drop it")
		t.State = indexpb.JobState_JobStateNone
		return
	}
	coll, ok := t.insp.env.Collection(t.GetCollectionId())
	if !ok {
		t.finish(indexpb.JobState_JobStateFailed, "collection is dropped", nil)
		return
	}
	// A build reads only summaries; a summarize task reads the segments.
	var segments []*datapb.CompactionSegmentBinlogs
	if t.GetType() == topicclusteringpb.TaskType_TaskTypeSummarize {
		var err error
		segments, err = t.insp.env.SegmentBinlogs(ctx, t.GetCollectionId(), t.GetSegmentIds())
		if err != nil {
			// A segment was compacted or dropped since the task was planned.
			// The next round plans again with the segments of the time.
			t.finish(indexpb.JobState_JobStateFailed, err.Error(), nil)
			return
		}
	}
	pluginContext, err := t.insp.env.PluginContext(t.GetCollectionId(), coll.Schema)
	if err != nil {
		t.log().Warn(ctx, "failed to prepare the plugin context of a topic clustering task", mlog.Err(err))
		return
	}
	version := t.GetVersion() + 1
	if err := t.insp.meta.UpdateTask(ctx, t.GetTaskId(), func(task *topicclusteringpb.Task) bool {
		task.Version = version
		task.NodeId = nodeID
		return true
	}); err != nil {
		t.log().Warn(ctx, "failed to save the version of a topic clustering task", mlog.Err(err))
		return
	}
	t.Version = version
	t.NodeId = nodeID

	p := t.insp.params()
	req := &topicclusteringpb.Request{
		ClusterId:       paramtable.Get().CommonCfg.ClusterPrefix.GetValue(),
		TaskId:          t.GetTaskId(),
		Version:         version,
		CollectionId:    t.GetCollectionId(),
		Type:            t.GetType(),
		Settings:        t.GetSettings(),
		Segments:        segments,
		Schema:          coll.Schema,
		StorageConfig:   t.insp.env.StorageConfig(),
		HierarchyPath:   t.GetHierarchyPath(),
		SampleSize:      p.SampleSize,
		Epochs:          p.Epochs,
		BatchSize:       p.BatchSize,
		Seed:            t.GetCollectionId(),
		TaskSlot:        t.GetTaskSlot(),
		PluginContext:   pluginContext,
		ScoreSegmentIds: t.GetScoreSegmentIds(),
		SummaryPoints:   t.GetSummaryPoints(),
		SummaryDir:      t.GetSummaryDir(),
		SegmentIds:      t.GetSegmentIds(),
	}
	if err := cluster.CreateTopicClustering(nodeID, req, resource); err != nil {
		t.log().Warn(ctx, "failed to assign a topic clustering task", mlog.Err(err))
		_ = t.tryDropTaskOnWorker(cluster)
		return
	}
	if !t.setState(indexpb.JobState_JobStateInProgress, "") {
		return
	}
	t.log().Info(ctx, "topic clustering task assigned", mlog.Int64("version", version), mlog.Int("segments", len(segments)))
}

func (t *clusteringTask) QueryTaskOnWorker(cluster session.Cluster) {
	ctx := context.TODO()
	if t.insp.meta.GetTask(t.GetTaskId()) == nil {
		_ = t.tryDropTaskOnWorker(cluster)
		t.State = indexpb.JobState_JobStateNone
		return
	}
	result, state, reason, err := cluster.QueryTopicClustering(t.GetNodeId(), t.GetTaskId())
	if err != nil {
		t.log().Warn(ctx, "failed to query a topic clustering task", mlog.Err(err))
		t.dropAndReset(cluster, err.Error())
		return
	}
	switch state {
	case taskcommon.Finished:
		t.log().Info(ctx, "topic clustering task finished",
			mlog.Int64("vectors", result.GetResult().GetNumVectors()),
			mlog.Int64("summarized", result.GetResult().GetNumSummarized()),
			mlog.Float64("driftScore", result.GetResult().GetDriftScore()))
		t.finish(indexpb.JobState_JobStateFinished, "", result.GetResult())
	case taskcommon.Failed:
		if reason == "" {
			reason = result.GetFailReason()
		}
		t.log().Warn(ctx, "topic clustering task failed", mlog.String("reason", reason))
		t.finish(indexpb.JobState_JobStateFailed, reason, nil)
	case taskcommon.None, taskcommon.Retry:
		t.dropAndReset(cluster, reason)
	}
}

func (t *clusteringTask) dropAndReset(cluster session.Cluster, reason string) {
	if err := t.tryDropTaskOnWorker(cluster); err != nil {
		return
	}
	t.setState(indexpb.JobState_JobStateInit, reason)
}

func (t *clusteringTask) tryDropTaskOnWorker(cluster session.Cluster) error {
	if err := cluster.DropTopicClustering(t.GetNodeId(), t.GetTaskId()); err != nil {
		t.log().Warn(context.TODO(), "failed to drop a topic clustering task on its worker", mlog.Err(err))
		return err
	}
	return nil
}

func (t *clusteringTask) DropTaskOnWorker(cluster session.Cluster) {
	_ = t.tryDropTaskOnWorker(cluster)
}
