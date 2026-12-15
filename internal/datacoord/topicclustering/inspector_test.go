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
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/internal/datacoord/session"
	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
)

type harness struct {
	t       *testing.T
	env     *fakeEnv
	catalog *fakeCatalog
	meta    *Meta
	sched   *fakeScheduler
	alloc   *fakeAlloc
	params  Params
	now     time.Time
	insp    *Inspector
}

func newHarness(t *testing.T) *harness {
	h := &harness{
		t:       t,
		env:     newFakeEnv(),
		catalog: newFakeCatalog(),
		sched:   &fakeScheduler{},
		alloc:   &fakeAlloc{next: 1000},
		params:  testParams(),
		now:     time.UnixMilli(10_000_000_000),
	}
	var err error
	h.meta, err = NewMeta(context.Background(), h.catalog)
	require.NoError(t, err)
	h.insp = NewInspector(context.Background(), h.env, h.meta, h.alloc, h.sched, func() Params { return h.params })
	h.insp.now = func() time.Time { return h.now }
	return h
}

// run drives a scheduled task to its end on a mock worker: the task is
// assigned, then the worker reports state with result.
func (h *harness) run(task *clusteringTask, state taskcommon.State, result *topicclusteringpb.TaskResult) *topicclusteringpb.Request {
	cluster := session.NewMockCluster(h.t)
	var req *topicclusteringpb.Request
	cluster.EXPECT().CreateTopicClustering(int64(7), mock.Anything, mock.Anything).
		RunAndReturn(func(nodeID int64, in *topicclusteringpb.Request, r taskcommon.Resource) error {
			req = in
			assert.Positive(h.t, r.Memory)
			return nil
		}).Once()
	task.CreateTaskOnWorker(7, cluster, task.GetTaskResource())
	require.Equal(h.t, taskcommon.InProgress, task.GetTaskState())

	cluster.EXPECT().QueryTopicClustering(int64(7), task.GetTaskID()).
		Return(&topicclusteringpb.Result{TaskId: task.GetTaskID(), State: state, Result: result}, state, "", nil).Once()
	task.QueryTaskOnWorker(cluster)
	require.Equal(h.t, state, task.GetTaskState())
	if state == taskcommon.Finished && task.GetType() == topicclusteringpb.TaskType_TaskTypeSummarize {
		// Stand in for the DataNode writing one summary per segment.
		for _, id := range task.GetSegmentIds() {
			h.env.files[SummaryPath(task.GetSummaryDir(), id)] = []byte("summary")
		}
	}
	return req
}

// finish runs a task to a successful end.
func (h *harness) finish(task *clusteringTask, result *topicclusteringpb.TaskResult) *topicclusteringpb.Request {
	return h.run(task, taskcommon.Finished, result)
}

// next runs one round and returns the task it scheduled.
func (h *harness) next(ctx context.Context) *clusteringTask {
	before := h.sched.count()
	h.insp.Check(ctx)
	require.Equal(h.t, before+1, h.sched.count(), "one task is scheduled")
	return h.sched.last()
}

const l2Key = "101/L2/4"

func summaryFile(collID, segID int64, key string) string {
	return SummaryPath(SummaryDir("files", collID, key), segID)
}

// writeHierarchy stands in for the DataNode writing the build's file.
func (h *harness) writeHierarchy(p string) {
	hier := &engine.Hierarchy{
		FormatVersion: 1, Dim: 4, Metric: engine.MetricL2, Branching: []int{2}, NumVectors: 3,
		Roots: []*engine.Node{{Centroid: []float32{0, 0, 0, 0}, Count: 2}, {Centroid: []float32{1, 1, 1, 1}, Count: 1}},
	}
	data, err := hier.Marshal()
	require.NoError(h.t, err)
	h.env.files[p] = data
}

func TestInspectorLifecycle(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.addCollection(2, nil) // topic clustering off
	h.env.setSegments(1, rows(10, 80), rows(11, 40))
	h.env.setSegments(2, rows(20, 500))

	// Every segment is summarized first.
	sum := h.next(ctx)
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeSummarize, sum.GetType())
	assert.Equal(t, []int64{10, 11}, sum.GetSegmentIds())
	assert.Equal(t, map[int64]int64{10: 5, 11: 3}, sum.GetSummaryPoints())
	assert.Empty(t, sum.GetScoreSegmentIds())
	assert.Empty(t, sum.GetHierarchyPath())
	assert.Equal(t, SummaryDir("files", 1, l2Key), sum.GetSummaryDir())
	assert.Equal(t, int64(4), sum.GetTaskSlot())
	assert.Len(t, h.meta.ActiveTasks(1), 1)

	// Nothing more while it runs.
	h.insp.Check(ctx)
	assert.Equal(t, 1, h.sched.count())

	req := h.finish(sum, &topicclusteringpb.TaskResult{NumSummarized: 8})
	assert.Equal(t, int64(1), req.GetVersion())
	assert.Len(t, req.GetSegments(), 2)
	assert.Equal(t, []int64{10, 11}, req.GetSegmentIds())
	assert.Equal(t, sum.GetSummaryPoints(), req.GetSummaryPoints())
	assert.Equal(t, sum.GetSummaryDir(), req.GetSummaryDir())
	info := h.meta.GetInfo(1)
	require.NotNil(t, info)
	assert.Equal(t, l2Key, info.GetSummaryKey())
	assert.Equal(t, []int64{10, 11}, info.GetSummarizedSegmentIds())
	assert.Empty(t, info.GetHierarchyPath())

	// Then one build merges the summaries.
	build := h.next(ctx)
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeBuild, build.GetType())
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonInitial, build.GetReason())
	assert.Equal(t, []int64{10, 11}, build.GetSegmentIds())
	assert.Equal(t, int64(8), build.GetTotalSummaryPoints())
	assert.Equal(t, pathFor(1, 101, build.GetTaskID()), build.GetHierarchyPath())
	req = h.finish(build, &topicclusteringpb.TaskResult{NumVectors: 120, BaselineDistance: 0.5, NumTopics: 2, NumSummarized: 8})
	assert.Empty(t, req.GetSegments(), "a build reads no segment")
	assert.Equal(t, []int64{10, 11}, req.GetSegmentIds())
	assert.Equal(t, build.GetHierarchyPath(), req.GetHierarchyPath())
	assert.Equal(t, int64(1000), req.GetSampleSize())
	assert.Equal(t, int64(2), req.GetEpochs())
	assert.Equal(t, int64(100), req.GetBatchSize())
	assert.Empty(t, h.meta.ActiveTasks(1))
	assert.Nil(t, h.meta.GetTask(build.GetTaskID()), "a finished task leaves the meta")
	info = h.meta.GetInfo(1)
	assert.Equal(t, build.GetTaskID(), info.GetVersion())
	assert.Equal(t, []int64{10, 11}, info.GetCoveredSegmentIds())
	assert.Equal(t, int64(120), info.GetNumVectors())
	assert.Equal(t, 0.5, info.GetBaselineDistance())
	assert.Empty(t, info.GetPreviousPath())
	assert.Equal(t, l2Key, info.GetSummaryKey(), "a build keeps the summaries")
	assert.Equal(t, []int64{10, 11}, info.GetSummarizedSegmentIds())
	h.writeHierarchy(build.GetHierarchyPath())

	// Compaction is not new data: the compacted segment is summarized but
	// not scored, and the summaries of its inputs are removed.
	h.env.setSegments(1, rows(12, 120, 10, 11), rows(13, 50))
	check := h.next(ctx)
	assert.Equal(t, []int64{12}, h.meta.GetInfo(1).GetCoveredSegmentIds(), "coverage follows compaction")
	assert.Empty(t, h.meta.GetInfo(1).GetSummarizedSegmentIds())
	assert.NotContains(t, h.env.files, summaryFile(1, 10, l2Key))
	assert.Equal(t, []int64{12, 13}, check.GetSegmentIds())
	assert.Equal(t, []int64{13}, check.GetScoreSegmentIds())
	assert.Equal(t, build.GetHierarchyPath(), check.GetHierarchyPath(), "scored against the current hierarchy")

	// 50 scored vectors are under minDriftSamples: they wait for more.
	h.finish(check, &topicclusteringpb.TaskResult{NumVectors: 50, DistanceSum: 25, NumSummarized: 12})
	info = h.meta.GetInfo(1)
	assert.Equal(t, []int64{12, 13}, info.GetSummarizedSegmentIds())
	assert.Equal(t, []int64{12}, info.GetCoveredSegmentIds())
	assert.Equal(t, int64(50), info.GetPendingDriftVectors())
	assert.Equal(t, 25.0, info.GetPendingDriftSum())
	assert.Equal(t, []int64{13}, info.GetPendingDriftSegmentIds())
	assert.Zero(t, info.GetLastDriftTime())
	h.insp.Check(ctx)
	assert.Equal(t, 3, h.sched.count(), "nothing to do")

	// 100 more: 150 vectors, a mean of 0.517 against 0.5, low drift.
	h.env.setSegments(1, rows(12, 120, 10, 11), rows(13, 50), rows(14, 100))
	check = h.next(ctx)
	assert.Equal(t, []int64{14}, check.GetScoreSegmentIds())
	h.finish(check, &topicclusteringpb.TaskResult{NumVectors: 100, DistanceSum: 52.5})
	info = h.meta.GetInfo(1)
	assert.Equal(t, []int64{12, 13, 14}, info.GetCoveredSegmentIds(), "low drift: the segments are covered")
	assert.False(t, info.GetRebuildPending())
	assert.InDelta(t, 77.5/150/0.5, info.GetLastDriftScore(), 1e-9)
	assert.Equal(t, h.now.UnixMilli(), info.GetLastDriftTime())
	assert.Zero(t, info.GetPendingDriftVectors())
	assert.Empty(t, info.GetPendingDriftSegmentIds())

	// 200 more rows, now drifting.
	h.env.setSegments(1, rows(12, 120, 10, 11), rows(13, 50), rows(14, 100), rows(15, 200))
	check = h.next(ctx)
	assert.Equal(t, []int64{15}, check.GetSegmentIds())
	h.finish(check, &topicclusteringpb.TaskResult{NumVectors: 200, DistanceSum: 160})
	info = h.meta.GetInfo(1)
	assert.True(t, info.GetRebuildPending())
	assert.Equal(t, 1.6, info.GetLastDriftScore())
	assert.Equal(t, []int64{12, 13, 14}, info.GetCoveredSegmentIds(), "drifted segments wait for the rebuild")

	// The rebuild waits for minRebuildInterval.
	h.insp.Check(ctx)
	assert.Equal(t, 5, h.sched.count())
	h.now = h.now.Add(2 * time.Hour)
	rebuild := h.next(ctx)
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonDrift, rebuild.GetReason())
	assert.Equal(t, []int64{12, 13, 14, 15}, rebuild.GetSegmentIds())
	assert.Equal(t, int64(8+4+7+13), rebuild.GetTotalSummaryPoints())
	h.finish(rebuild, &topicclusteringpb.TaskResult{NumVectors: 470, BaselineDistance: 0.6, NumTopics: 2})
	h.writeHierarchy(rebuild.GetHierarchyPath())
	info = h.meta.GetInfo(1)
	assert.Equal(t, rebuild.GetTaskID(), info.GetVersion())
	assert.False(t, info.GetRebuildPending())
	assert.Equal(t, build.GetHierarchyPath(), info.GetPreviousPath(), "the previous version is kept")
	assert.Empty(t, info.GetRetiredPaths())

	// A change of levels rebuilds from the same summaries; the version
	// before the previous one is retired.
	h.env.addCollection(1, enabledProps("3"))
	changed := h.next(ctx)
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeBuild, changed.GetType())
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonConfigChange, changed.GetReason())
	h.finish(changed, &topicclusteringpb.TaskResult{NumVectors: 470, NumTopics: 3})
	info = h.meta.GetInfo(1)
	assert.Equal(t, rebuild.GetHierarchyPath(), info.GetPreviousPath())
	assert.Equal(t, []string{build.GetHierarchyPath()}, info.GetRetiredPaths())
	h.insp.Check(ctx)
	assert.Contains(t, h.env.removed, build.GetHierarchyPath())
	assert.Empty(t, h.meta.GetInfo(1).GetRetiredPaths())
	assert.NotContains(t, h.env.files, build.GetHierarchyPath())

	// Turning it off removes the files and the meta.
	h.env.addCollection(1, map[string]string{engine.PropEnabled: "false"})
	h.insp.Check(ctx)
	assert.Nil(t, h.meta.GetInfo(1))
	assert.Contains(t, h.env.removed, CollectionPrefix("files", 1))
	assert.Empty(t, h.env.files)
}

func TestInspectorMetricChangeSummarizesAgain(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	h.env.setSegments(1, rows(10, 80), rows(11, 100))
	running := h.next(ctx)

	// The metric changes while a task runs: the summaries are reset after it.
	h.env.metrics[1] = "COSINE"
	h.insp.Check(ctx)
	assert.Equal(t, 3, h.sched.count())
	h.finish(running, &topicclusteringpb.TaskResult{NumVectors: 200, DistanceSum: 100})
	assert.Equal(t, []int64{10, 11}, h.meta.GetInfo(1).GetSummarizedSegmentIds())

	// Storage or the meta store fails: the reset waits for the next round.
	h.env.removeErr = errors.New("storage down")
	h.insp.Check(ctx)
	h.env.removeErr = nil
	h.catalog.fail = errors.New("etcd down")
	h.insp.Check(ctx)
	h.catalog.fail = nil
	assert.Equal(t, 3, h.sched.count())
	assert.Equal(t, l2Key, h.meta.GetInfo(1).GetSummaryKey())

	sum := h.next(ctx)
	assert.Contains(t, h.env.removed, SummaryDir("files", 1, l2Key))
	info := h.meta.GetInfo(1)
	assert.Equal(t, "101/COSINE/4", info.GetSummaryKey())
	assert.Equal(t, []int64{10, 11}, sum.GetSegmentIds())
	assert.Empty(t, sum.GetScoreSegmentIds(), "the hierarchy is for another metric")
	assert.Equal(t, SummaryDir("files", 1, "101/COSINE/4"), sum.GetSummaryDir())
	h.finish(sum, &topicclusteringpb.TaskResult{NumSummarized: 20})
	assert.Equal(t, []int64{10, 11}, h.meta.GetInfo(1).GetSummarizedSegmentIds())
	build := h.next(ctx)
	assert.Equal(t, topicclusteringpb.BuildReason_BuildReasonConfigChange, build.GetReason())
}

func TestInspectorPruneSummaries(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	h.env.setSegments(1, rows(10, 80), rows(11, 200))
	h.finish(h.next(ctx), &topicclusteringpb.TaskResult{NumVectors: 200, DistanceSum: 100})

	// While a build reads the summaries, a dropped segment keeps its own.
	h.env.addCollection(1, enabledProps("3"))
	build := h.next(ctx)
	h.env.setSegments(1, rows(11, 200))
	h.insp.Check(ctx)
	assert.Equal(t, []int64{10, 11}, h.meta.GetInfo(1).GetSummarizedSegmentIds())
	assert.Contains(t, h.env.files, summaryFile(1, 10, l2Key))
	h.finish(build, &topicclusteringpb.TaskResult{NumVectors: 280})
	h.insp.Check(ctx)
	assert.Equal(t, []int64{11}, h.meta.GetInfo(1).GetSummarizedSegmentIds())
	assert.NotContains(t, h.env.files, summaryFile(1, 10, l2Key))

	// A summary that will not go stays listed; a failed meta write keeps
	// every one listed.
	info := h.meta.GetInfo(1)
	info.SummarizedSegmentIds = []int64{11, 12, 13}
	require.NoError(t, h.meta.UpdateInfo(ctx, 1, func(i *topicclusteringpb.Info) bool {
		i.SummarizedSegmentIds = info.SummarizedSegmentIds
		return true
	}))
	h.env.removeFail = map[string]bool{summaryFile(1, 12, l2Key): true}
	h.insp.pruneSummaries(ctx, info, []SegmentView{rows(11, 200)}, nil)
	assert.Equal(t, []int64{11, 12}, info.GetSummarizedSegmentIds())
	assert.Equal(t, []int64{11, 12}, h.meta.GetInfo(1).GetSummarizedSegmentIds())
	h.env.removeFail = nil
	h.catalog.fail = errors.New("etcd down")
	h.insp.pruneSummaries(ctx, info, []SegmentView{rows(11, 200)}, nil)
	assert.Equal(t, []int64{11, 12}, info.GetSummarizedSegmentIds())
	h.catalog.fail = nil
}

func TestInspectorDroppedCollection(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	task := h.next(ctx)

	// Gone in one round: kept, it may be a stale view.
	delete(h.env.collections, 1)
	h.insp.Check(ctx)
	assert.NotNil(t, h.meta.GetTask(task.GetTaskID()))
	assert.Empty(t, h.sched.aborted)

	// Back again: the count restarts.
	h.env.addCollection(1, enabledProps("2"))
	h.insp.Check(ctx)
	delete(h.env.collections, 1)
	h.insp.Check(ctx)
	assert.NotNil(t, h.meta.GetTask(task.GetTaskID()))

	// Gone in a second round in a row: its running task is aborted and its meta removed.
	h.insp.Check(ctx)
	assert.Equal(t, []int64{task.GetTaskID()}, h.sched.aborted)
	assert.Empty(t, h.meta.Collections())

	// The aborted task, if queried again, leaves.
	cluster := session.NewMockCluster(t)
	cluster.EXPECT().DropTopicClustering(mock.Anything, task.GetTaskID()).Return(nil).Maybe()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.None, task.GetTaskState())
}

func TestInspectorCleanupRetriesOnRemoveFailure(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)

	h.env.addCollection(1, nil)
	h.env.removeErr = errors.New("storage down")
	h.insp.Check(ctx)
	assert.NotNil(t, h.meta.GetInfo(1), "meta stays until the files are gone")
	h.env.removeErr = nil
	h.insp.Check(ctx)
	assert.Nil(t, h.meta.GetInfo(1))
}

func TestInspectorInvalidSettingsKeepHierarchy(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	count := h.sched.count()

	h.env.addCollection(1, enabledProps("1"))
	h.insp.Check(ctx)
	assert.NotNil(t, h.meta.GetInfo(1))
	assert.Equal(t, count, h.sched.count())
}

func TestInspectorConcurrencyAndSwitch(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 150), rows(11, 150), rows(12, 150))
	h.env.addCollection(2, enabledProps("2"))
	h.env.setSegments(2, rows(20, 80))
	h.params.Enable = false
	h.insp.Check(ctx)
	assert.Equal(t, 0, h.sched.count())

	// Three summarize tasks for collection 1, at most two at once.
	h.params.Enable = true
	h.insp.Check(ctx)
	assert.Equal(t, 2, h.sched.count())
	assert.Len(t, h.meta.ActiveTasks(1), 2)
	assert.Empty(t, h.meta.ActiveTasks(2))
	h.insp.Check(ctx)
	assert.Equal(t, 2, h.sched.count())

	h.finish(h.sched.enqueued[0].(*clusteringTask), &topicclusteringpb.TaskResult{NumSummarized: 7})
	third := h.next(ctx)
	assert.Equal(t, []int64{12}, third.GetSegmentIds())
	assert.Empty(t, h.meta.ActiveTasks(2))

	h.finish(h.sched.enqueued[1].(*clusteringTask), &topicclusteringpb.TaskResult{NumSummarized: 7})
	other := h.next(ctx)
	assert.Equal(t, int64(2), other.GetCollectionId())
}

func TestInspectorFailureBackoff(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	first := h.next(ctx)
	h.run(first, taskcommon.Failed, nil)
	assert.Nil(t, h.meta.GetTask(first.GetTaskID()))
	assert.Nil(t, h.meta.GetInfo(1))

	h.insp.Check(ctx)
	assert.Equal(t, 1, h.sched.count(), "backing off")
	h.now = h.now.Add(time.Minute)
	h.finish(h.next(ctx), &topicclusteringpb.TaskResult{NumSummarized: 5})
	h.finish(h.next(ctx), &topicclusteringpb.TaskResult{NumVectors: 80})

	// A failed summarize task leaves the hierarchy as it is.
	h.env.setSegments(1, rows(10, 80), rows(11, 100))
	h.run(h.next(ctx), taskcommon.Failed, nil)
	assert.Equal(t, []int64{10}, h.meta.GetInfo(1).GetSummarizedSegmentIds())

	// A failed rebuild retires the file it may have written.
	h.now = h.now.Add(time.Hour)
	h.env.setSegments(1, rows(10, 80))
	h.env.addCollection(1, enabledProps("3"))
	failed := h.next(ctx)
	require.Equal(t, topicclusteringpb.TaskType_TaskTypeBuild, failed.GetType())
	h.run(failed, taskcommon.Failed, nil)
	assert.Equal(t, []string{failed.GetHierarchyPath()}, h.meta.GetInfo(1).GetRetiredPaths())
}

func TestInspectorStaleDrift(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	h.env.setSegments(1, rows(10, 80), rows(11, 200))
	check := h.next(ctx)

	// A newer hierarchy replaced the one the check scored against.
	require.NoError(t, h.meta.UpdateInfo(ctx, 1, func(i *topicclusteringpb.Info) bool {
		i.HierarchyPath = "files/other"
		return true
	}))
	h.finish(check, &topicclusteringpb.TaskResult{NumVectors: 200, DistanceSum: 900})
	info := h.meta.GetInfo(1)
	assert.False(t, info.GetRebuildPending())
	assert.Zero(t, info.GetPendingDriftVectors())
	assert.Equal(t, []int64{10}, info.GetCoveredSegmentIds())
	assert.Equal(t, []int64{10, 11}, info.GetSummarizedSegmentIds(), "the summary still counts")
}

func TestInspectorRestart(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	buildOnce(h)
	h.env.setSegments(1, rows(10, 80), rows(11, 200))
	h.insp.Check(ctx)

	meta, err := NewMeta(ctx, h.catalog)
	require.NoError(t, err)
	assert.NotNil(t, meta.GetInfo(1))
	sched := &fakeScheduler{}
	insp := NewInspector(ctx, h.env, meta, h.alloc, sched, func() Params { return h.params })
	insp.Start()
	insp.Stop()
	require.Equal(t, 1, sched.count(), "the running task is handed back")
	assert.Equal(t, topicclusteringpb.TaskType_TaskTypeSummarize, sched.last().GetType())
}

func TestTaskWorkerErrors(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	task := h.next(ctx)
	assert.Equal(t, taskcommon.TopicClustering, task.GetTaskType())
	task.SetTaskTime(taskcommon.TimeStart, h.now)
	assert.Equal(t, h.now, task.GetTaskTime(taskcommon.TimeStart))

	// The worker refuses the task: it stays Init for the scheduler to retry.
	cluster := session.NewMockCluster(t)
	cluster.EXPECT().CreateTopicClustering(int64(3), mock.Anything, mock.Anything).Return(errors.New("busy")).Once()
	cluster.EXPECT().DropTopicClustering(int64(3), task.GetTaskID()).Return(nil).Once()
	task.CreateTaskOnWorker(3, cluster, taskcommon.Resource{CPU: 1, Memory: 1})
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	assert.Equal(t, int64(1), task.GetTaskVersion())

	// A query error or an unknown task goes back to Init.
	cluster.EXPECT().CreateTopicClustering(int64(3), mock.Anything, mock.Anything).Return(nil).Once()
	task.CreateTaskOnWorker(3, cluster, taskcommon.Resource{CPU: 1, Memory: 1})
	assert.Equal(t, taskcommon.InProgress, task.GetTaskState())
	assert.Equal(t, int64(2), task.GetTaskVersion())
	cluster.EXPECT().QueryTopicClustering(int64(3), task.GetTaskID()).Return(nil, taskcommon.None, "", errors.New("node down")).Once()
	cluster.EXPECT().DropTopicClustering(int64(3), task.GetTaskID()).Return(nil).Once()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	assert.Equal(t, indexpb.JobState_JobStateInit, h.meta.GetTask(task.GetTaskID()).GetState())

	cluster.EXPECT().CreateTopicClustering(int64(3), mock.Anything, mock.Anything).Return(nil).Once()
	task.CreateTaskOnWorker(3, cluster, taskcommon.Resource{CPU: 1, Memory: 1})
	cluster.EXPECT().QueryTopicClustering(int64(3), task.GetTaskID()).Return(&topicclusteringpb.Result{}, taskcommon.InProgress, "", nil).Once()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.InProgress, task.GetTaskState())
	cluster.EXPECT().QueryTopicClustering(int64(3), task.GetTaskID()).Return(&topicclusteringpb.Result{}, taskcommon.Retry, "oom", nil).Once()
	cluster.EXPECT().DropTopicClustering(int64(3), task.GetTaskID()).Return(nil).Once()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.Init, task.GetTaskState())
	assert.Equal(t, "oom", task.GetFailReason())

	// A meta write failure keeps the task InProgress, to be queried again.
	cluster.EXPECT().CreateTopicClustering(int64(3), mock.Anything, mock.Anything).Return(nil).Once()
	task.CreateTaskOnWorker(3, cluster, taskcommon.Resource{CPU: 1, Memory: 1})
	h.catalog.fail = errors.New("etcd down")
	cluster.EXPECT().QueryTopicClustering(int64(3), task.GetTaskID()).
		Return(&topicclusteringpb.Result{Result: &topicclusteringpb.TaskResult{NumVectors: 1}}, taskcommon.Finished, "", nil).Once()
	task.QueryTaskOnWorker(cluster)
	assert.Equal(t, taskcommon.InProgress, task.GetTaskState())
	h.catalog.fail = nil

	// Segments that are gone fail a summarize task; the next round plans
	// again. A build reads no segment, so it goes on.
	h.env.binlogsErr = errors.New("segment 10 is dropped")
	other := newClusteringTask(&topicclusteringpb.Task{TaskId: 5000, CollectionId: 1, State: indexpb.JobState_JobStateInit,
		Type: topicclusteringpb.TaskType_TaskTypeSummarize, SegmentIds: []int64{10}}, h.insp)
	require.NoError(t, h.meta.AddTask(ctx, other.Task))
	other.CreateTaskOnWorker(3, cluster, taskcommon.Resource{})
	assert.Equal(t, taskcommon.Failed, other.GetTaskState())
	assert.Nil(t, h.meta.GetTask(5000))
	build := newClusteringTask(&topicclusteringpb.Task{TaskId: 5001, CollectionId: 1, State: indexpb.JobState_JobStateInit,
		Type: topicclusteringpb.TaskType_TaskTypeBuild, SegmentIds: []int64{10}}, h.insp)
	require.NoError(t, h.meta.AddTask(ctx, build.Task))
	cluster.EXPECT().CreateTopicClustering(int64(3), mock.Anything, mock.Anything).
		RunAndReturn(func(_ int64, req *topicclusteringpb.Request, _ taskcommon.Resource) error {
			assert.Empty(t, req.GetSegments())
			assert.Equal(t, []int64{10}, req.GetSegmentIds())
			return nil
		}).Once()
	build.CreateTaskOnWorker(3, cluster, taskcommon.Resource{})
	assert.Equal(t, taskcommon.InProgress, build.GetTaskState())

	// A task no longer in meta leaves the scheduler.
	gone := newClusteringTask(&topicclusteringpb.Task{TaskId: 6000, CollectionId: 1}, h.insp)
	gone.CreateTaskOnWorker(3, cluster, taskcommon.Resource{})
	assert.Equal(t, taskcommon.None, gone.GetTaskState())

	// A dropped collection fails its task.
	h.env.binlogsErr = nil
	orphan := newClusteringTask(&topicclusteringpb.Task{TaskId: 7000, CollectionId: 99, State: indexpb.JobState_JobStateInit}, h.insp)
	require.NoError(t, h.meta.AddTask(ctx, orphan.Task))
	orphan.CreateTaskOnWorker(3, cluster, taskcommon.Resource{})
	assert.Equal(t, taskcommon.Failed, orphan.GetTaskState())
	cluster.EXPECT().DropTopicClustering(int64(0), int64(7000)).Return(errors.New("no node")).Once()
	orphan.DropTaskOnWorker(cluster)
}

func TestDescribeJSON(t *testing.T) {
	h := newHarness(t)
	ctx := context.Background()
	_, err := h.insp.DescribeJSON(ctx, 0)
	assert.Error(t, err)
	_, err = h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err)

	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	sum := h.next(ctx)
	out, err := h.insp.DescribeJSON(ctx, 1)
	require.NoError(t, err)
	assert.Contains(t, out, `"pending_tasks"`)
	assert.Contains(t, out, `"summarize"`)
	h.finish(sum, &topicclusteringpb.TaskResult{NumSummarized: 5})
	_, err = h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err, "summarized, not built yet")

	build := h.next(ctx)
	out, err = h.insp.DescribeJSON(ctx, 1)
	require.NoError(t, err)
	assert.Contains(t, out, `"build"`)

	h.finish(build, &topicclusteringpb.TaskResult{NumVectors: 3, BaselineDistance: 0.25, NumTopics: 2})
	_, err = h.insp.DescribeJSON(ctx, 1)
	assert.Error(t, err, "the file is not there")
	h.writeHierarchy(build.GetHierarchyPath())
	out, err = h.insp.DescribeJSON(ctx, 1)
	require.NoError(t, err)
	var view TopicsView
	require.NoError(t, json.Unmarshal([]byte(out), &view))
	assert.Equal(t, int64(1), view.CollectionID)
	assert.Equal(t, int64(101), view.FieldID)
	assert.Equal(t, "L2", view.Metric)
	assert.Equal(t, []int32{2}, view.Levels)
	assert.Equal(t, build.GetTaskID(), view.Version)
	assert.Equal(t, "initial", view.BuildReason)
	assert.Equal(t, 0.25, view.BaselineDistance)
	assert.NotEmpty(t, view.BuildTime)
	assert.Equal(t, int64(1), view.SummarizedSegments)
	assert.Empty(t, view.PendingTasks)
	require.NotNil(t, view.Hierarchy)
	assert.Len(t, view.Hierarchy.Roots, 2)
	assert.Equal(t, []float32{1, 1, 1, 1}, view.Hierarchy.Roots[1].Centroid)
}

func TestInspectorLoop(t *testing.T) {
	h := newHarness(t)
	h.params.CheckInterval = 10 * time.Millisecond
	h.env.addCollection(1, enabledProps("2"))
	h.env.setSegments(1, rows(10, 80))
	h.insp.Start()
	assert.Eventually(t, func() bool { return len(h.meta.ActiveTasks(1)) > 0 }, 5*time.Second, 10*time.Millisecond)
	h.insp.Stop()
}
