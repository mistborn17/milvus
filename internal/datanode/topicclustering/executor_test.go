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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
)

// gate is a run function whose tasks wait until released.
type gate struct {
	started chan int64
	release chan struct{}
	err     error
}

func newGate() *gate {
	return &gate{started: make(chan int64, 16), release: make(chan struct{})}
}

func (g *gate) run(ctx context.Context, req *topicclusteringpb.Request) (*topicclusteringpb.TaskResult, error) {
	g.started <- req.GetVersion()
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-g.release:
	}
	if g.err != nil {
		return nil, g.err
	}
	return &topicclusteringpb.TaskResult{NumVectors: req.GetVersion()}, nil
}

func req(taskID, version int64, typ topicclusteringpb.TaskType) *topicclusteringpb.Request {
	return &topicclusteringpb.Request{TaskId: taskID, Version: version, Type: typ, TaskSlot: 4}
}

func waitState(t *testing.T, e *Executor, cluster string, taskID int64, want taskcommon.State) *topicclusteringpb.Result {
	var res *topicclusteringpb.Result
	require.Eventually(t, func() bool {
		r, state, _, ok := e.Query(cluster, taskID)
		res = r
		return ok && state == want
	}, 5*time.Second, time.Millisecond)
	return res
}

func TestExecutorLifecycle(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	e := NewExecutor(ctx, g.run)
	defer e.Close()

	_, state, _, ok := e.Query("c", 1)
	assert.False(t, ok)
	assert.Equal(t, taskcommon.None, state)
	assert.Error(t, e.Create(ctx, "c", req(0, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))

	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{CPU: 1, Memory: 100}))
	assert.Equal(t, int64(1), <-g.started)
	// A transport retry of the same version changes nothing.
	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{CPU: 1, Memory: 100}))
	require.NoError(t, e.Create(ctx, "c", req(2, 1, topicclusteringpb.TaskType_TaskTypeSummarize), 2, taskcommon.Resource{CPU: 1, Memory: 50}))
	assert.Equal(t, int64(1), <-g.started)
	assert.Equal(t, int64(6), e.Slots(), "the request's slot, then the explicit one")
	assert.Equal(t, taskcommon.Resource{CPU: 2, Memory: 150}, e.Resource())
	_, state, _, _ = e.Query("c", 1)
	assert.Equal(t, taskcommon.InProgress, state)

	close(g.release)
	res := waitState(t, e, "c", 1, taskcommon.Finished)
	assert.Equal(t, int64(1), res.GetResult().GetNumVectors())
	assert.Equal(t, int64(1), res.GetTaskId())
	waitState(t, e, "c", 2, taskcommon.Finished)
	assert.Zero(t, e.Slots(), "finished tasks hold no slot")
	assert.Equal(t, taskcommon.Resource{}, e.Resource())

	e.Drop("c", 1)
	e.Drop("c", 1)
	_, _, _, ok = e.Query("c", 1)
	assert.False(t, ok)
}

func TestExecutorFailureAndNewVersion(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	e := NewExecutor(ctx, g.run)
	defer e.Close()

	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	<-g.started
	// A new version cancels the earlier attempt before it starts.
	require.NoError(t, e.Create(ctx, "c", req(1, 2, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	assert.Equal(t, int64(2), <-g.started)

	g.err = errBoom
	close(g.release)
	res := waitState(t, e, "c", 1, taskcommon.Failed)
	assert.Equal(t, errBoom.Error(), res.GetFailReason())

	// The same task ID in another cluster is another task.
	_, _, _, ok := e.Query("other", 1)
	assert.False(t, ok)
}

func TestExecutorDropCancelsRunningTask(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	e := NewExecutor(ctx, g.run)
	defer e.Close()
	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeSummarize), 0, taskcommon.Resource{}))
	<-g.started
	e.Drop("c", 1)
	_, _, _, ok := e.Query("c", 1)
	assert.False(t, ok)
}

func TestExecutorClose(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	e := NewExecutor(ctx, g.run)
	e.Start()
	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	<-g.started
	e.Close()
	e.Close()
	assert.Error(t, e.Create(ctx, "c", req(2, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	_, _, _, ok := e.Query("c", 1)
	assert.False(t, ok)
}

func TestExecutorReap(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	close(g.release)
	e := NewExecutor(ctx, g.run)
	now := time.Unix(1000, 0)
	e.now = func() time.Time { return now }
	defer e.Close()

	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	waitState(t, e, "c", 1, taskcommon.Finished)
	// Within the TTL a terminal task stays.
	e.reap()
	_, _, _, ok := e.Query("c", 1)
	assert.True(t, ok)
	// Past the TTL with no query, it goes.
	now = now.Add(time.Hour)
	e.reap()
	_, _, _, ok = e.Query("c", 1)
	assert.False(t, ok)
}

func TestExecutorReapLoop(t *testing.T) {
	ctx := context.Background()
	g := newGate()
	close(g.release)
	e := NewExecutor(ctx, g.run)
	e.ttl = 10 * time.Millisecond
	e.Start()
	defer e.Close()
	require.NoError(t, e.Create(ctx, "c", req(1, 1, topicclusteringpb.TaskType_TaskTypeBuild), 0, taskcommon.Resource{}))
	assert.Eventually(t, func() bool {
		e.mu.Lock()
		defer e.mu.Unlock()
		return len(e.tasks) == 0
	}, 5*time.Second, time.Millisecond)
}
