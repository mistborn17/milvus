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
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/datacoord/session"
	"github.com/milvus-io/milvus/internal/metastore"
	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

// The tests in this file cover the failure paths: writes to the meta store
// or object storage that fail, and races the main tests do not reach.

func TestParamsFromTable(t *testing.T) {
	cfg := &paramtable.Get().DataCoordCfg
	p := ParamsFromTable()
	assert.Equal(t, cfg.TopicClusteringEnable.GetAsBool(), p.Enable)
	assert.Equal(t, cfg.TopicClusteringCheckInterval.GetAsDuration(time.Second), p.CheckInterval)
	assert.Equal(t, cfg.TopicClusteringMinDriftSamples.GetAsInt64(), p.MinDriftSamples)
	assert.Equal(t, cfg.TopicClusteringMinRebuildInterval.GetAsDuration(time.Second), p.MinRebuildInterval)
	assert.Equal(t, cfg.TopicClusteringMaxConcurrentTasks.GetAsInt(), p.MaxConcurrentTasks)
	assert.Equal(t, cfg.TopicClusteringSampleSize.GetAsInt64(), p.SampleSize)
	assert.Equal(t, cfg.TopicClusteringEpochs.GetAsInt64(), p.Epochs)
	assert.Equal(t, cfg.TopicClusteringBatchSize.GetAsInt64(), p.BatchSize)
	assert.Equal(t, cfg.TopicClusteringTaskSlotUsage.GetAsInt64(), p.TaskSlot)
	assert.Equal(t, cfg.TopicClusteringRowsPerPoint.GetAsInt64(), p.RowsPerPoint)
	assert.Equal(t, cfg.TopicClusteringSummarizeTaskRows.GetAsInt64(), p.SummarizeTaskRows)
	assert.Equal(t, cfg.TopicClusteringMaxBuildPoints.GetAsInt64(), p.MaxBuildPoints)
	assert.Positive(t, p.CheckInterval)
	assert.Positive(t, p.TaskSlot)
}

func TestInspectorLoopDefaultInterval(t *testing.T) {
	h := newHarness(t)
	h.params.CheckInterval = 0
	h.insp.Start()
	h.insp.Stop()
}

// buildOnce summarizes segment 10 of collection 1 and runs the first build.
func buildOnce(h *harness) *clusteringTask {
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	h.finish(h.next(ctx), &topicclusteringpb.TaskResult{NumSummarized: 5})
	build := h.next(ctx)
	require.Equal(h.t, topicclusteringpb.TaskType_TaskTypeBuild, build.GetType())
	h.finish(build, &topicclusteringpb.TaskResult{NumVectors: 80, BaselineDistance: 0.5})
	h.writeHierarchy(build.GetHierarchyPath())
	return build
}

func TestInspectorCleanupUnsupportedMetric(t *testing.T) {
	h := newHarness(t)
	buildOnce(h)
	// An index metric topic clustering cannot use is invalid settings: the
	// hierarchy stays.
	h.env.metrics[1] = "HAMMING"
	h.insp.Check(context.Background())
	assert.NotNil(t, h.meta.GetInfo(1))
}

func TestInspectorDropCollectionMetaFailure(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	h.env.addCollection(1, nil)
	h.catalog.fail = errors.New("etcd down")
	h.insp.Check(ctx)
	assert.NotNil(t, h.meta.GetInfo(1), "meta stays when its removal fails")
	h.catalog.fail = nil
	h.insp.Check(ctx)
	assert.Nil(t, h.meta.GetInfo(1))
}

func TestInspectorRetireOldVersions(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	retired := []string{"files/old/a", "files/old/b"}
	require.NoError(t, h.meta.UpdateInfo(ctx, 1, func(i *topicclusteringpb.Info) bool {
		i.RetiredPaths = retired
		return true
	}))
	retired = h.meta.GetInfo(1).GetRetiredPaths()

	// Storage refuses every removal: nothing changes.
	h.env.removeErr = errors.New("storage down")
	h.insp.retireOldVersions(ctx)
	assert.Equal(t, retired, h.meta.GetInfo(1).GetRetiredPaths())
	h.env.removeErr = nil

	// One file goes, the meta write fails: the path stays listed.
	h.env.removeFail = map[string]bool{retired[1]: true}
	h.catalog.fail = errors.New("etcd down")
	h.insp.retireOldVersions(ctx)
	assert.Equal(t, retired, h.meta.GetInfo(1).GetRetiredPaths())
	h.catalog.fail = nil

	// The meta write works: only the file that would not go stays listed.
	h.insp.retireOldVersions(ctx)
	assert.Equal(t, []string{retired[1]}, h.meta.GetInfo(1).GetRetiredPaths())
}

func TestInspectorScheduleFailures(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	// Segment 10 was compacted into 12; 13 is new.
	h.env.setSegments(1, rows(12, 80, 10), rows(13, 100))

	h.alloc.err = errors.New("no ids")
	h.insp.Check(ctx)
	assert.Empty(t, h.meta.ActiveTasks(1))
	assert.Equal(t, []int64{12}, h.meta.GetInfo(1).GetCoveredSegmentIds(), "coverage moves to the compacted segment")
	h.alloc.err = nil

	h.env.setSegments(1, rows(14, 80, 12), rows(13, 100))
	h.catalog.fail = errors.New("etcd down")
	h.insp.Check(ctx)
	assert.Empty(t, h.meta.ActiveTasks(1))
	assert.Equal(t, []int64{12}, h.meta.GetInfo(1).GetCoveredSegmentIds(), "a failed write keeps the old coverage")
	h.catalog.fail = nil

	task := h.next(ctx)
	assert.Equal(t, []int64{13, 14}, task.GetSegmentIds())
	assert.Equal(t, []int64{13}, task.GetScoreSegmentIds())
	assert.Equal(t, []int64{14}, h.meta.GetInfo(1).GetCoveredSegmentIds())
}

func TestPruneCoverageStaleInfo(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	stale := h.meta.GetInfo(1)
	stale.Version = 1 // another build replaced it since it was read
	h.insp.pruneCoverage(ctx, stale, []SegmentView{rows(12, 80, 10)})
	assert.Equal(t, []int64{10}, h.meta.GetInfo(1).GetCoveredSegmentIds())
}

func TestFinishDriftWithInvalidSettings(t *testing.T) {
	h := newHarness(t)
	buildOnce(h)
	h.env.setSegments(1, rows(10, 80), rows(11, 200))
	check := h.next(context.Background())
	require.Equal(t, []int64{11}, check.GetScoreSegmentIds())
	// The default ratio applies when the settings no longer resolve.
	h.env.metrics[1] = "HAMMING"
	h.finish(check, &topicclusteringpb.TaskResult{NumVectors: 200, DistanceSum: 200 * 0.5 * (defaultDriftRatio + 0.1)})
	assert.True(t, h.meta.GetInfo(1).GetRebuildPending())
}

func TestFinishUnknownTaskType(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	task := &topicclusteringpb.Task{TaskId: 5, CollectionId: 1, State: indexpb.JobState_JobStateInProgress}
	require.NoError(t, h.meta.AddTask(ctx, task))
	require.NoError(t, h.insp.finishTask(ctx, task, indexpb.JobState_JobStateFinished, "", nil))
	assert.Nil(t, h.meta.GetTask(5))
	assert.Nil(t, h.meta.GetInfo(1))
}

func TestFinishSummarizeKeys(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	settings := testTarget(t, "2").Settings
	summarize := func(id int64, segs ...int64) {
		task := &topicclusteringpb.Task{TaskId: id, CollectionId: 1, Type: topicclusteringpb.TaskType_TaskTypeSummarize,
			Settings: settings, SegmentIds: segs, State: indexpb.JobState_JobStateInProgress}
		require.NoError(t, h.meta.AddTask(ctx, task))
		require.NoError(t, h.insp.finishTask(ctx, task, indexpb.JobState_JobStateFinished, "", &topicclusteringpb.TaskResult{}))
	}

	// A hierarchy saved before summaries existed takes the task's key.
	require.NoError(t, h.meta.AddTask(ctx, &topicclusteringpb.Task{TaskId: 1, CollectionId: 1}))
	require.NoError(t, h.meta.FinishTask(ctx, 1, func(*topicclusteringpb.Info) *topicclusteringpb.Info {
		return &topicclusteringpb.Info{HierarchyPath: "files/h"}
	}))
	summarize(2, 11, 10)
	assert.Equal(t, l2Key, h.meta.GetInfo(1).GetSummaryKey())
	assert.Equal(t, []int64{10, 11}, h.meta.GetInfo(1).GetSummarizedSegmentIds())

	// A task made for summaries that were reset since changes nothing.
	require.NoError(t, h.meta.UpdateInfo(ctx, 1, func(i *topicclusteringpb.Info) bool {
		i.SummaryKey = "101/IP/4"
		i.SummarizedSegmentIds = nil
		return true
	}))
	summarize(3, 12)
	assert.Empty(t, h.meta.GetInfo(1).GetSummarizedSegmentIds())
}

func TestDriftScore(t *testing.T) {
	assert.Equal(t, 1.0, driftScore(10, 0, 0, 1.2), "nothing to compare, nothing moved")
	assert.Equal(t, 2.2, driftScore(10, 5, 0, 1.2), "any distance from a zero baseline drifts")
	assert.Equal(t, 2.0, driftScore(10, 5, 0.25, 1.2))
}

func TestTaskCreateFailures(t *testing.T) {
	h := newHarness(t)
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	h.insp.Check(context.Background())
	task := h.sched.last()
	cluster := session.NewMockCluster(t)

	// The plugin context cannot be prepared: the task waits.
	h.env.pluginErr = errors.New("no key")
	task.CreateTaskOnWorker(7, cluster, task.GetTaskResource())
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	h.env.pluginErr = nil

	// The new version cannot be saved: the task waits.
	h.catalog.fail = errors.New("etcd down")
	task.CreateTaskOnWorker(7, cluster, task.GetTaskResource())
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	assert.Zero(t, task.GetVersion())
	h.catalog.fail = nil

	// The worker took it, but the state cannot be saved: the task stays
	// Init and is assigned again.
	cluster.EXPECT().CreateTopicClustering(int64(7), mock.Anything, mock.Anything).
		RunAndReturn(func(int64, *topicclusteringpb.Request, taskcommon.Resource) error {
			h.catalog.fail = errors.New("etcd down")
			return nil
		}).Once()
	task.CreateTaskOnWorker(7, cluster, task.GetTaskResource())
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	h.catalog.fail = nil
}

func TestTaskResetDropFailure(t *testing.T) {
	h := newHarness(t)
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	h.insp.Check(context.Background())
	task := h.sched.last()
	cluster := session.NewMockCluster(t)
	cluster.EXPECT().CreateTopicClustering(int64(7), mock.Anything, mock.Anything).Return(nil).Once()
	task.CreateTaskOnWorker(7, cluster, task.GetTaskResource())
	require.Equal(t, taskcommon.InProgress, task.GetTaskState())

	// The worker lost the task and cannot drop it yet: keep asking.
	cluster.EXPECT().QueryTopicClustering(int64(7), task.GetTaskID()).Return(nil, taskcommon.None, "", nil).Once()
	cluster.EXPECT().DropTopicClustering(int64(7), task.GetTaskID()).Return(errors.New("node gone")).Once()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.InProgress, task.GetTaskState())
}

func TestDescribeJSONFailures(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	h.finish(h.next(ctx), &topicclusteringpb.TaskResult{NumSummarized: 5})
	build := h.next(ctx)
	h.finish(build, &topicclusteringpb.TaskResult{NumVectors: 80, BaselineDistance: math.NaN()})

	// The file is not there.
	_, err := h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err)

	// The file is not a hierarchy.
	h.env.files[build.GetHierarchyPath()] = []byte("{")
	_, err = h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err)

	// A value JSON cannot hold.
	h.writeHierarchy(build.GetHierarchyPath())
	_, err = h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err)
}

type failingInfoList struct{ *fakeCatalog }

func (c failingInfoList) List(ctx context.Context, t *metastore.ModelType, coord []string, opts metastore.ListOptions) (metastore.ListResult, error) {
	if t == metastore.TopicClusteringInfoType {
		return metastore.ListResult{}, errors.New("list failed")
	}
	return c.fakeCatalog.List(ctx, t, coord, opts)
}

func TestMetaFailures(t *testing.T) {
	ctx := context.Background()
	_, err := NewMeta(ctx, failingInfoList{newFakeCatalog()})
	assert.Error(t, err)

	catalog := newFakeCatalog()
	m, err := NewMeta(ctx, catalog)
	require.NoError(t, err)
	for _, id := range []int64{2, 1} {
		require.NoError(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: id, CollectionId: id}))
		require.NoError(t, m.FinishTask(ctx, id, func(*topicclusteringpb.Info) *topicclusteringpb.Info {
			return &topicclusteringpb.Info{Version: id}
		}))
		require.NoError(t, m.AddTask(ctx, &topicclusteringpb.Task{TaskId: id + 10, CollectionId: id}))
	}
	assert.Equal(t, int64(11), m.Tasks()[0].GetTaskId())
	assert.Equal(t, int64(1), m.Infos()[0].GetCollectionId())

	writes := catalog.writes
	require.NoError(t, m.UpdateInfo(ctx, 1, func(*topicclusteringpb.Info) bool { return false }))
	assert.Equal(t, writes, catalog.writes, "no change, no write")

	catalog.fail = errors.New("down")
	assert.Error(t, m.UpdateInfo(ctx, 1, func(i *topicclusteringpb.Info) bool { i.NumTopics = 3; return true }))
	assert.Zero(t, m.GetInfo(1).GetNumTopics())
	catalog.fail = nil
}

func TestPolicyEdges(t *testing.T) {
	coll := CollectionView{ID: 1, Schema: testSchema(), Properties: enabledProps("2")}
	_, err := ResolveTarget(coll, func(int64) string { return "HAMMING" })
	assert.Error(t, err)
	missing := CollectionView{ID: 1, Schema: testSchema(), Properties: map[string]string{
		engine.PropEnabled: "true", engine.PropLevels: "2", engine.PropField: "nope",
	}}
	_, err = ResolveTarget(missing, func(int64) string { return "" })
	assert.Error(t, err)

	// A rebuild is due, but every segment is empty.
	target := testTarget(t, "2")
	now := time.UnixMilli(10_000_000_000)
	info := &topicclusteringpb.Info{
		Settings: target.Settings, HierarchyPath: "files/h", RebuildPending: true, BuildTime: now.Add(-2 * time.Hour).UnixMilli(),
		SummaryKey: SummaryKey(target.Settings), SummarizedSegmentIds: []int64{10},
	}
	assert.Empty(t, Decide(now, testParams(), target, info, []SegmentView{rows(10, 0)}, Failure{}, nil))
}

func TestUtil(t *testing.T) {
	assert.False(t, equalInt64s([]int64{1, 2}, []int64{1, 3}))
	assert.Equal(t, []string{"a", "b"}, appendUnique([]string{"a", "b"}, "a"))
}
