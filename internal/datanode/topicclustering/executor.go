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
	"sync"
	"sync/atomic"
	"time"

	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// DefaultTerminalTaskTTL is how long a finished or failed task waits for the
// coordinator to query it before the executor forgets it.
const DefaultTerminalTaskTTL = 30 * time.Minute

// RunFunc runs one task to its end.
type RunFunc func(ctx context.Context, req *topicclusteringpb.Request) (*topicclusteringpb.TaskResult, error)

type taskKey struct {
	clusterID string
	taskID    int64
}

type task struct {
	key      taskKey
	req      *topicclusteringpb.Request
	slot     int64
	resource taskcommon.Resource
	cancel   context.CancelFunc
	done     chan struct{}

	lastQueried atomic.Int64

	mu     sync.Mutex
	state  taskcommon.State
	reason string
	result *topicclusteringpb.TaskResult
}

func (t *task) get() (taskcommon.State, string, *topicclusteringpb.TaskResult) {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.state, t.reason, t.result
}

func (t *task) set(state taskcommon.State, reason string, result *topicclusteringpb.TaskResult) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.state, t.reason, t.result = state, reason, result
}

// Executor runs the topic clustering tasks of a DataNode. Each task runs in
// its own goroutine as soon as it is created: the coordinator bounds the
// work on a node with task slots. A task stays until the coordinator drops
// it, or until DefaultTerminalTaskTTL after it ended without a query.
type Executor struct {
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup
	run    RunFunc
	ttl    time.Duration
	now    func() time.Time

	mu     sync.Mutex
	tasks  map[taskKey]*task
	closed bool
}

// NewExecutor returns an executor that runs tasks with run.
func NewExecutor(ctx context.Context, run RunFunc) *Executor {
	ctx, cancel := context.WithCancel(ctx)
	return &Executor{
		ctx:    ctx,
		cancel: cancel,
		run:    run,
		ttl:    DefaultTerminalTaskTTL,
		now:    time.Now,
		tasks:  make(map[taskKey]*task),
	}
}

// Start runs the removal of terminal tasks nobody queries until Close.
func (e *Executor) Start() {
	e.wg.Add(1)
	go func() {
		defer e.wg.Done()
		ticker := time.NewTicker(max(e.ttl/4, 10*time.Millisecond))
		defer ticker.Stop()
		for {
			select {
			case <-e.ctx.Done():
				return
			case <-ticker.C:
				e.reap()
			}
		}
	}()
}

// Close cancels every task and waits for them. Create fails afterwards.
func (e *Executor) Close() {
	e.mu.Lock()
	e.closed = true
	tasks := e.tasks
	e.tasks = make(map[taskKey]*task)
	e.mu.Unlock()
	e.cancel()
	for _, t := range tasks {
		<-t.done
	}
	e.wg.Wait()
}

// Create starts a task. A retry of the same version is a no-op; another
// version replaces the earlier attempt.
func (e *Executor) Create(ctx context.Context, clusterID string, req *topicclusteringpb.Request, slot int64, resource taskcommon.Resource) error {
	if req.GetTaskId() <= 0 {
		return merr.WrapErrParameterInvalidMsg("topic clustering task has no id")
	}
	key := taskKey{clusterID: clusterID, taskID: req.GetTaskId()}
	if slot <= 0 {
		slot = req.GetTaskSlot()
	}
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return merr.WrapErrServiceNotReadyMsg("topic clustering executor is closed")
	}
	old, ok := e.tasks[key]
	if ok && old.req.GetVersion() == req.GetVersion() {
		old.lastQueried.Store(e.now().UnixNano())
		e.mu.Unlock()
		return nil
	}
	tctx, cancel := context.WithCancel(e.ctx)
	t := &task{key: key, req: req, slot: slot, resource: resource, cancel: cancel, done: make(chan struct{}), state: taskcommon.InProgress}
	t.lastQueried.Store(e.now().UnixNano())
	e.tasks[key] = t
	e.mu.Unlock()
	if ok {
		old.cancel()
		<-old.done
	}

	mlog.Info(ctx, "topic clustering task accepted", mlog.String("clusterID", clusterID), mlog.FieldTaskID(req.GetTaskId()),
		mlog.FieldCollectionID(req.GetCollectionId()), mlog.String("type", req.GetType().String()),
		mlog.Int64("version", req.GetVersion()), mlog.Int("segments", len(req.GetSegments())))
	go e.execute(tctx, t)
	return nil
}

func (e *Executor) execute(ctx context.Context, t *task) {
	defer close(t.done)
	defer t.cancel()
	start := time.Now()
	result, err := e.run(ctx, t.req)
	elapsed := time.Since(start)
	typeLabel := typeLabel(t.req.GetType())
	if err != nil {
		t.set(taskcommon.Failed, err.Error(), nil)
		metrics.DataNodeTopicClusteringTaskDuration.WithLabelValues(typeLabel, metrics.FailLabel).Observe(elapsed.Seconds())
		mlog.Warn(ctx, "topic clustering task failed", mlog.FieldTaskID(t.req.GetTaskId()), mlog.String("type", typeLabel),
			mlog.Duration("elapsed", elapsed), mlog.Err(err))
		return
	}
	t.set(taskcommon.Finished, "", result)
	metrics.DataNodeTopicClusteringTaskDuration.WithLabelValues(typeLabel, metrics.SuccessLabel).Observe(elapsed.Seconds())
	mlog.Info(ctx, "topic clustering task finished", mlog.FieldTaskID(t.req.GetTaskId()), mlog.String("type", typeLabel),
		mlog.Int64("vectors", result.GetNumVectors()), mlog.Int64("summarized", result.GetNumSummarized()),
		mlog.Float64("driftScore", result.GetDriftScore()),
		mlog.Int64("topics", result.GetNumTopics()), mlog.Duration("elapsed", elapsed))
}

func typeLabel(t topicclusteringpb.TaskType) string {
	if t == topicclusteringpb.TaskType_TaskTypeBuild {
		return "build"
	}
	return "summarize"
}

// Query returns the state of a task, and false when the executor does not
// know it.
func (e *Executor) Query(clusterID string, taskID int64) (*topicclusteringpb.Result, taskcommon.State, string, bool) {
	e.mu.Lock()
	t, ok := e.tasks[taskKey{clusterID: clusterID, taskID: taskID}]
	e.mu.Unlock()
	if !ok {
		return nil, taskcommon.None, "", false
	}
	t.lastQueried.Store(e.now().UnixNano())
	state, reason, result := t.get()
	return &topicclusteringpb.Result{
		TaskId:     taskID,
		State:      state,
		FailReason: reason,
		Result:     result,
	}, state, reason, true
}

// Drop cancels a task and waits for it to stop.
func (e *Executor) Drop(clusterID string, taskID int64) {
	key := taskKey{clusterID: clusterID, taskID: taskID}
	e.mu.Lock()
	t, ok := e.tasks[key]
	delete(e.tasks, key)
	e.mu.Unlock()
	if ok {
		t.cancel()
		<-t.done
	}
}

// Slots is the sum of the slots of the running tasks.
func (e *Executor) Slots() int64 {
	var total int64
	e.forRunning(func(t *task) { total += t.slot })
	return total
}

// Resource is the sum of the resources of the running tasks.
func (e *Executor) Resource() taskcommon.Resource {
	var used taskcommon.Resource
	e.forRunning(func(t *task) { used = used.Add(t.resource) })
	return used
}

func (e *Executor) forRunning(fn func(t *task)) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, t := range e.tasks {
		if state, _, _ := t.get(); state == taskcommon.InProgress {
			fn(t)
		}
	}
}

// reap forgets terminal tasks that nobody queried for the TTL: a
// coordinator that restarted does not know them any more.
func (e *Executor) reap() {
	cutoff := e.now().Add(-e.ttl).UnixNano()
	e.mu.Lock()
	defer e.mu.Unlock()
	for key, t := range e.tasks {
		if state, _, _ := t.get(); state != taskcommon.InProgress && t.lastQueried.Load() < cutoff {
			delete(e.tasks, key)
			mlog.Info(e.ctx, "topic clustering task forgotten: nobody queried it", mlog.String("clusterID", key.clusterID),
				mlog.FieldTaskID(key.taskID), mlog.Duration("ttl", e.ttl))
		}
	}
}
