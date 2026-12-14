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
	"path"
	"strconv"
	"strings"
	"sync"
	"time"

	"golang.org/x/time/rate"

	globalTask "github.com/milvus-io/milvus/internal/datacoord/task"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
)

// hierarchyFile is the name of a serialized hierarchy under its version.
const hierarchyFile = "hierarchy.json"

// CollectionPrefix is the object storage prefix of every hierarchy of a
// collection, with a trailing slash.
func CollectionPrefix(root string, collectionID int64) string {
	return path.Join(root, common.TopicStatsPath, strconv.FormatInt(collectionID, 10)) + "/"
}

// HierarchyPath is where the build task taskID writes its hierarchy:
// {root}/topic_stats/{collectionID}/{fieldID}/{taskID}/hierarchy.json.
func HierarchyPath(root string, collectionID, fieldID, taskID int64) string {
	return path.Join(root, common.TopicStatsPath, strconv.FormatInt(collectionID, 10),
		strconv.FormatInt(fieldID, 10), strconv.FormatInt(taskID, 10), hierarchyFile)
}

// SummaryDir is the folder that holds one summary object per segment for
// a summary key ("field/metric/dim"), so a change of key leaves the old
// folder to remove as a whole.
func SummaryDir(root string, collectionID int64, key string) string {
	return path.Join(root, common.TopicStatsPath, strconv.FormatInt(collectionID, 10), "summaries", key) + "/"
}

// SummaryPath is the summary object of one segment.
func SummaryPath(dir string, segmentID int64) string {
	return dir + strconv.FormatInt(segmentID, 10)
}

func reasonLabel(r topicclusteringpb.BuildReason) string {
	return strings.ToLower(strings.TrimPrefix(r.String(), "BuildReason"))
}

// Inspector decides, every check interval, which collections need a build
// or a drift check, sends those tasks to the global task scheduler, records
// their results and removes the hierarchies nobody reads any more.
type Inspector struct {
	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	env       Environment
	meta      *Meta
	alloc     IDAllocator
	scheduler globalTask.GlobalScheduler
	params    func() Params
	now       func() time.Time

	// mu guards the round state below; rounds and task results can run at
	// the same time.
	mu       sync.Mutex
	failures map[int64]Failure
	// missing counts the rounds a collection with topic meta was not found,
	// so a collection is cleaned up only once it is gone in two rounds.
	missing map[int64]int
}

// NewInspector returns an inspector. params is read at every round, so
// configuration changes apply without a restart.
func NewInspector(ctx context.Context, env Environment, meta *Meta, alloc IDAllocator,
	scheduler globalTask.GlobalScheduler, params func() Params,
) *Inspector {
	ctx, cancel := context.WithCancel(ctx)
	return &Inspector{
		ctx:       ctx,
		cancel:    cancel,
		env:       env,
		meta:      meta,
		alloc:     alloc,
		scheduler: scheduler,
		params:    params,
		now:       time.Now,
		failures:  make(map[int64]Failure),
		missing:   make(map[int64]int),
	}
}

// Start hands the tasks that were running before a restart back to the
// scheduler and starts the check loop.
func (i *Inspector) Start() {
	for _, t := range i.meta.Tasks() {
		if IsActive(t) {
			i.scheduler.Enqueue(newClusteringTask(t, i))
		}
	}
	i.wg.Add(1)
	go i.loop()
}

// Stop stops the check loop.
func (i *Inspector) Stop() {
	i.cancel()
	i.wg.Wait()
}

func (i *Inspector) loop() {
	defer i.wg.Done()
	for {
		interval := i.params().CheckInterval
		if interval <= 0 {
			interval = time.Minute
		}
		timer := time.NewTimer(interval)
		select {
		case <-i.ctx.Done():
			timer.Stop()
			return
		case <-timer.C:
			i.Check(i.ctx)
		}
	}
}

// Check runs one round: it removes the hierarchies of dropped or disabled
// collections and old versions, then schedules builds and drift checks.
func (i *Inspector) Check(ctx context.Context) {
	p := i.params()
	targets := make(map[int64]*Target)
	present := make(map[int64]bool)
	for _, coll := range i.env.Collections() {
		present[coll.ID] = true
		target, err := ResolveTarget(coll, func(fieldID int64) string { return i.env.IndexMetric(coll.ID, fieldID) })
		if err != nil {
			// The proxy checks the properties when they are set, so this is a
			// collection set up before that check or a field that changed.
			mlog.RatedWarn(ctx, rate.Every(10*time.Minute), "skip topic clustering of a collection with invalid settings",
				mlog.FieldCollectionID(coll.ID), mlog.Err(err))
			continue
		}
		if target != nil {
			targets[coll.ID] = target
		}
	}

	i.cleanup(ctx, targets, present)
	i.retireOldVersions(ctx)
	if !p.Enable {
		return
	}
	i.schedule(ctx, p, targets)
}

// cleanup removes the hierarchies and tasks of collections that turned
// topic clustering off, and of collections missing in two rounds in a row.
func (i *Inspector) cleanup(ctx context.Context, targets map[int64]*Target, present map[int64]bool) {
	for _, collID := range i.meta.Collections() {
		if _, on := targets[collID]; on {
			i.setMissing(collID, 0)
			continue
		}
		if present[collID] {
			// The collection is there with topic clustering off, or with
			// settings that no longer resolve: keep the hierarchy for the
			// latter, a typo should not drop it.
			if coll, ok := i.env.Collection(collID); ok {
				if _, err := ResolveTarget(coll, func(fieldID int64) string { return i.env.IndexMetric(collID, fieldID) }); err != nil {
					continue
				}
			}
			i.setMissing(collID, 0)
		} else if i.setMissing(collID, i.getMissing(collID)+1) < 2 {
			continue
		}
		if err := i.dropCollection(ctx, collID); err != nil {
			mlog.Warn(ctx, "failed to remove the topic hierarchy of a collection", mlog.FieldCollectionID(collID), mlog.Err(err))
			continue
		}
		i.setMissing(collID, 0)
		mlog.Info(ctx, "removed the topic hierarchy of a collection", mlog.FieldCollectionID(collID), mlog.Bool("dropped", !present[collID]))
	}
}

func (i *Inspector) getMissing(collID int64) int {
	i.mu.Lock()
	defer i.mu.Unlock()
	return i.missing[collID]
}

func (i *Inspector) setMissing(collID int64, n int) int {
	i.mu.Lock()
	defer i.mu.Unlock()
	if n == 0 {
		delete(i.missing, collID)
	} else {
		i.missing[collID] = n
	}
	return n
}

// dropCollection stops the tasks of a collection, removes its files, then
// its meta. Files go first: if their removal fails, the meta still names
// the collection and the next round tries again.
func (i *Inspector) dropCollection(ctx context.Context, collID int64) error {
	for _, t := range i.meta.Tasks() {
		if t.GetCollectionId() == collID && IsActive(t) {
			i.scheduler.AbortAndRemoveTask(t.GetTaskId())
		}
	}
	if err := i.env.RemoveWithPrefix(ctx, CollectionPrefix(i.env.StorageRoot(), collID)); err != nil {
		return err
	}
	if err := i.meta.DropCollection(ctx, collID); err != nil {
		return err
	}
	i.mu.Lock()
	delete(i.failures, collID)
	i.mu.Unlock()
	metrics.DataCoordTopicClusteringDriftScore.DeleteLabelValues(strconv.FormatInt(collID, 10))
	return nil
}

// retireOldVersions removes the hierarchies older than the previous one.
func (i *Inspector) retireOldVersions(ctx context.Context) {
	for _, info := range i.meta.Infos() {
		if len(info.GetRetiredPaths()) == 0 {
			continue
		}
		removed := make(map[string]bool)
		for _, p := range info.GetRetiredPaths() {
			if err := i.env.Remove(ctx, p); err != nil {
				mlog.Warn(ctx, "failed to remove an old topic hierarchy", mlog.FieldCollectionID(info.GetCollectionId()),
					mlog.String("path", p), mlog.Err(err))
				continue
			}
			removed[p] = true
		}
		if len(removed) == 0 {
			continue
		}
		err := i.meta.UpdateInfo(ctx, info.GetCollectionId(), func(cur *topicclusteringpb.Info) bool {
			kept := cur.GetRetiredPaths()[:0]
			for _, p := range cur.GetRetiredPaths() {
				if !removed[p] {
					kept = append(kept, p)
				}
			}
			cur.RetiredPaths = kept
			return true
		})
		if err != nil {
			mlog.Warn(ctx, "failed to save the removal of old topic hierarchies", mlog.FieldCollectionID(info.GetCollectionId()), mlog.Err(err))
		}
	}
}

func (i *Inspector) schedule(ctx context.Context, p Params, targets map[int64]*Target) {
	active := i.meta.CountActive()
	ids := make([]int64, 0, len(targets))
	for id := range targets {
		ids = append(ids, id)
	}
	sortInt64s(ids)
	now := i.now()
	for _, collID := range ids {
		if p.MaxConcurrentTasks > 0 && active >= p.MaxConcurrentTasks {
			return
		}
		target := targets[collID]
		running := i.meta.ActiveTasks(collID)
		info := i.meta.GetInfo(collID)
		if !i.resetSummaries(ctx, target, info, running) {
			continue
		}
		info = i.meta.GetInfo(collID)
		segments := i.env.Segments(collID)
		i.pruneSummaries(ctx, info, segments, running)
		i.pruneCoverage(ctx, info, segments)

		i.mu.Lock()
		failure := i.failures[collID]
		i.mu.Unlock()
		for _, d := range Decide(now, p, target, info, segments, failure, running) {
			if p.MaxConcurrentTasks > 0 && active >= p.MaxConcurrentTasks {
				return
			}
			if err := i.submit(ctx, target, info, d); err != nil {
				mlog.Warn(ctx, "failed to schedule a topic clustering task", mlog.FieldCollectionID(collID), mlog.Err(err))
				break
			}
			active++
		}
	}
}

// resetSummaries drops the summaries of a collection whose field, metric or
// dimension changed, once none of its tasks runs. It reports whether the
// collection can be scheduled this round.
func (i *Inspector) resetSummaries(ctx context.Context, target *Target, info *topicclusteringpb.Info, running []*topicclusteringpb.Task) bool {
	key := SummaryKey(target.Settings)
	old := info.GetSummaryKey()
	if old == "" || old == key {
		return true
	}
	if len(running) > 0 {
		return false
	}
	collID := target.Collection.ID
	if err := i.env.RemoveWithPrefix(ctx, SummaryDir(i.env.StorageRoot(), collID, old)); err != nil {
		mlog.Warn(ctx, "failed to remove stale topic clustering summaries", mlog.FieldCollectionID(collID), mlog.Err(err))
		return false
	}
	err := i.meta.UpdateInfo(ctx, collID, func(cur *topicclusteringpb.Info) bool {
		cur.SummaryKey = key
		cur.SummarizedSegmentIds = nil
		resetPendingDrift(cur)
		return true
	})
	if err != nil {
		mlog.Warn(ctx, "failed to save the reset of topic clustering summaries", mlog.FieldCollectionID(collID), mlog.Err(err))
		return false
	}
	mlog.Info(ctx, "topic clustering settings changed, summaries are made again", mlog.FieldCollectionID(collID),
		mlog.String("from", old), mlog.String("to", key))
	return true
}

// pruneSummaries removes the summaries of segments that compaction or a drop
// removed. It waits while a build, which reads them, runs.
func (i *Inspector) pruneSummaries(ctx context.Context, info *topicclusteringpb.Info, segments []SegmentView, running []*topicclusteringpb.Task) {
	if len(info.GetSummarizedSegmentIds()) == 0 {
		return
	}
	for _, t := range running {
		if t.GetType() == topicclusteringpb.TaskType_TaskTypeBuild {
			return
		}
	}
	healthy := make(map[int64]bool, len(segments))
	for _, s := range segments {
		healthy[s.ID] = true
	}
	dir := SummaryDir(i.env.StorageRoot(), info.GetCollectionId(), info.GetSummaryKey())
	removed := make(map[int64]bool)
	for _, id := range info.GetSummarizedSegmentIds() {
		if healthy[id] {
			continue
		}
		if err := i.env.Remove(ctx, SummaryPath(dir, id)); err != nil {
			mlog.Warn(ctx, "failed to remove the topic clustering summary of a segment", mlog.FieldCollectionID(info.GetCollectionId()),
				mlog.FieldSegmentID(id), mlog.Err(err))
			continue
		}
		removed[id] = true
	}
	if len(removed) == 0 {
		return
	}
	keep := func(ids []int64) []int64 {
		out := make([]int64, 0, len(ids))
		for _, id := range ids {
			if !removed[id] {
				out = append(out, id)
			}
		}
		return out
	}
	err := i.meta.UpdateInfo(ctx, info.GetCollectionId(), func(cur *topicclusteringpb.Info) bool {
		cur.SummarizedSegmentIds = keep(cur.GetSummarizedSegmentIds())
		return true
	})
	if err != nil {
		mlog.Warn(ctx, "failed to save the removal of topic clustering summaries", mlog.FieldCollectionID(info.GetCollectionId()), mlog.Err(err))
		return
	}
	info.SummarizedSegmentIds = keep(info.GetSummarizedSegmentIds())
}

func (i *Inspector) pruneCoverage(ctx context.Context, info *topicclusteringpb.Info, segments []SegmentView) {
	if info.GetHierarchyPath() == "" {
		return
	}
	covered, _ := Coverage(info.GetCoveredSegmentIds(), segments)
	if equalInt64s(covered, info.GetCoveredSegmentIds()) {
		return
	}
	err := i.meta.UpdateInfo(ctx, info.GetCollectionId(), func(cur *topicclusteringpb.Info) bool {
		if cur.GetVersion() != info.GetVersion() || !equalInt64s(cur.GetCoveredSegmentIds(), info.GetCoveredSegmentIds()) {
			return false
		}
		cur.CoveredSegmentIds = covered
		return true
	})
	if err != nil {
		mlog.Warn(ctx, "failed to save the segments a topic hierarchy covers", mlog.FieldCollectionID(info.GetCollectionId()), mlog.Err(err))
		return
	}
	info.CoveredSegmentIds = covered
}

func (i *Inspector) submit(ctx context.Context, target *Target, info *topicclusteringpb.Info, d Decision) error {
	taskID, err := i.alloc.AllocID(ctx)
	if err != nil {
		return err
	}
	collID := target.Collection.ID
	t := &topicclusteringpb.Task{
		TaskId:             taskID,
		CollectionId:       collID,
		Type:               d.Type,
		Settings:           target.Settings,
		SegmentIds:         d.SegmentIDs,
		Reason:             d.Reason,
		State:              indexpb.JobState_JobStateInit,
		CreateTime:         i.now().UnixMilli(),
		ScoreSegmentIds:    d.ScoreSegmentIDs,
		SummaryPoints:      d.SummaryPoints,
		TotalSummaryPoints: d.TotalPoints,
		SummaryDir:         SummaryDir(i.env.StorageRoot(), collID, SummaryKey(target.Settings)),
	}
	switch {
	case d.Type == topicclusteringpb.TaskType_TaskTypeBuild:
		t.HierarchyPath = HierarchyPath(i.env.StorageRoot(), collID, target.Settings.GetFieldId(), taskID)
	case len(d.ScoreSegmentIDs) > 0:
		t.HierarchyPath = info.GetHierarchyPath()
	}
	if err := i.meta.AddTask(ctx, t); err != nil {
		return err
	}
	i.scheduler.Enqueue(newClusteringTask(t, i))
	mlog.Info(ctx, "scheduled a topic clustering task", mlog.FieldTaskID(taskID), mlog.FieldCollectionID(collID),
		mlog.String("type", d.Type.String()), mlog.String("reason", d.Reason.String()),
		mlog.Int("segments", len(d.SegmentIDs)), mlog.Int("scored", len(d.ScoreSegmentIDs)), mlog.Int64("rows", d.Rows))
	return nil
}

func resetPendingDrift(info *topicclusteringpb.Info) {
	info.PendingDriftVectors = 0
	info.PendingDriftSum = 0
	info.PendingDriftSegmentIds = nil
}

// driftScore is the mean leaf distance of n vectors over the baseline, as
// the engine's DriftMonitor computes it.
func driftScore(n int64, sum, baseline, ratio float64) float64 {
	mean := sum / float64(n)
	if baseline == 0 {
		if mean == 0 {
			return 1
		}
		return ratio + 1
	}
	return mean / baseline
}

func (i *Inspector) finishTask(ctx context.Context, t *topicclusteringpb.Task, state indexpb.JobState, reason string, result *topicclusteringpb.TaskResult) error {
	collID := t.GetCollectionId()
	failed := state != indexpb.JobState_JobStateFinished
	now := i.now()
	ratio := defaultDriftRatio
	scored := !failed && t.GetType() == topicclusteringpb.TaskType_TaskTypeSummarize && len(t.GetScoreSegmentIds()) > 0
	if scored {
		ratio = i.driftRatio(collID)
	}
	minSamples := max(i.params().MinDriftSamples, 1)
	var built, drifted bool
	var score float64
	err := i.meta.FinishTask(ctx, t.GetTaskId(), func(cur *topicclusteringpb.Info) *topicclusteringpb.Info {
		built, drifted = false, false
		if failed {
			if t.GetType() == topicclusteringpb.TaskType_TaskTypeBuild && cur != nil && cur.GetHierarchyPath() != t.GetHierarchyPath() {
				cur.RetiredPaths = appendUnique(cur.GetRetiredPaths(), t.GetHierarchyPath())
				return cur
			}
			return nil
		}
		switch t.GetType() {
		case topicclusteringpb.TaskType_TaskTypeBuild:
			next := &topicclusteringpb.Info{
				CollectionId:         collID,
				Settings:             t.GetSettings(),
				Version:              t.GetTaskId(),
				HierarchyPath:        t.GetHierarchyPath(),
				CoveredSegmentIds:    sortedCopy(t.GetSegmentIds()),
				NumVectors:           result.GetNumVectors(),
				BaselineDistance:     result.GetBaselineDistance(),
				BuildTime:            now.UnixMilli(),
				BuildReason:          t.GetReason(),
				NumTopics:            result.GetNumTopics(),
				SummaryKey:           cur.GetSummaryKey(),
				SummarizedSegmentIds: cur.GetSummarizedSegmentIds(),
			}
			if cur != nil {
				next.RetiredPaths = cur.GetRetiredPaths()
				if cur.GetPreviousPath() != "" {
					next.RetiredPaths = appendUnique(next.RetiredPaths, cur.GetPreviousPath())
				}
				next.PreviousPath = cur.GetHierarchyPath()
			}
			built = true
			return next
		case topicclusteringpb.TaskType_TaskTypeSummarize:
			key := SummaryKey(t.GetSettings())
			if cur == nil {
				cur = &topicclusteringpb.Info{CollectionId: collID, SummaryKey: key}
			}
			if cur.GetSummaryKey() == "" {
				cur.SummaryKey = key
			}
			if cur.GetSummaryKey() != key {
				return nil
			}
			cur.SummarizedSegmentIds = mergeSorted(cur.GetSummarizedSegmentIds(), sortedCopy(t.GetSegmentIds()))
			if !scored || cur.GetHierarchyPath() != t.GetHierarchyPath() || cur.GetRebuildPending() {
				return cur
			}
			cur.PendingDriftVectors += result.GetNumVectors()
			cur.PendingDriftSum += result.GetDistanceSum()
			cur.PendingDriftSegmentIds = mergeSorted(cur.GetPendingDriftSegmentIds(), sortedCopy(t.GetScoreSegmentIds()))
			if cur.GetPendingDriftVectors() < minSamples {
				return cur
			}
			score = driftScore(cur.GetPendingDriftVectors(), cur.GetPendingDriftSum(), cur.GetBaselineDistance(), ratio)
			cur.LastDriftScore = score
			cur.LastDriftTime = now.UnixMilli()
			if score > ratio {
				cur.RebuildPending = true
			} else {
				cur.CoveredSegmentIds = mergeSorted(cur.GetCoveredSegmentIds(), cur.GetPendingDriftSegmentIds())
			}
			resetPendingDrift(cur)
			drifted = true
			return cur
		}
		return nil
	})
	if err != nil {
		return err
	}

	i.mu.Lock()
	if failed {
		f := i.failures[collID]
		i.failures[collID] = Failure{Count: f.Count + 1, At: now}
	} else {
		delete(i.failures, collID)
	}
	i.mu.Unlock()

	label := strconv.FormatInt(collID, 10)
	switch {
	case built:
		metrics.DataCoordTopicClusteringBuilds.WithLabelValues(label, reasonLabel(t.GetReason())).Inc()
		metrics.DataCoordTopicClusteringDriftScore.WithLabelValues(label).Set(0)
	case drifted:
		metrics.DataCoordTopicClusteringDriftScore.WithLabelValues(label).Set(score)
	case failed:
		mlog.Warn(ctx, "topic clustering task failed", mlog.FieldTaskID(t.GetTaskId()), mlog.FieldCollectionID(collID),
			mlog.String("type", t.GetType().String()), mlog.String("reason", reason))
	}
	return nil
}

func (i *Inspector) driftRatio(collID int64) float64 {
	if coll, ok := i.env.Collection(collID); ok {
		if target, err := ResolveTarget(coll, func(fieldID int64) string { return i.env.IndexMetric(collID, fieldID) }); err == nil && target != nil {
			return target.DriftRatio
		}
	}
	return defaultDriftRatio
}
