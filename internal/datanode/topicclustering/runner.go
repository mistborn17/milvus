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
	"strconv"

	engine "github.com/milvus-io/milvus/internal/util/topicclustering"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Storage reads and writes hierarchy and summary objects.
type Storage interface {
	Read(ctx context.Context, path string) ([]byte, error)
	Write(ctx context.Context, path string, data []byte) error
}

// Inputs is what a task reads from: its segments and object storage.
type Inputs struct {
	Segments []Segment
	Storage  Storage
}

// Run runs one summarize or build task to its end.
func Run(ctx context.Context, req *topicclusteringpb.Request, in Inputs) (*topicclusteringpb.TaskResult, error) {
	if err := validate(req); err != nil {
		return nil, err
	}
	if req.GetType() == topicclusteringpb.TaskType_TaskTypeBuild {
		return build(ctx, req, in.Storage)
	}
	return summarize(ctx, req, in)
}

func validate(req *topicclusteringpb.Request) error {
	s := req.GetSettings()
	switch {
	case req.GetType() != topicclusteringpb.TaskType_TaskTypeBuild && req.GetType() != topicclusteringpb.TaskType_TaskTypeSummarize:
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d has unknown type %s", req.GetTaskId(), req.GetType())
	case s.GetDim() <= 0 || s.GetFieldId() <= 0 || len(s.GetLevels()) == 0:
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d has incomplete settings", req.GetTaskId())
	case req.GetSummaryDir() == "":
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d has no summary folder", req.GetTaskId())
	case req.GetType() == topicclusteringpb.TaskType_TaskTypeBuild && req.GetHierarchyPath() == "":
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d has no hierarchy path", req.GetTaskId())
	case req.GetType() == topicclusteringpb.TaskType_TaskTypeSummarize && pkFieldID(req) == 0:
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d has no primary key in its schema", req.GetTaskId())
	case req.GetType() == topicclusteringpb.TaskType_TaskTypeSummarize && len(req.GetScoreSegmentIds()) > 0 && req.GetHierarchyPath() == "":
		return merr.WrapErrParameterInvalidMsg("topic clustering task %d scores segments without a hierarchy", req.GetTaskId())
	}
	return nil
}

func pkFieldID(req *topicclusteringpb.Request) int64 {
	for _, f := range req.GetSchema().GetFields() {
		if f.GetIsPrimaryKey() {
			return f.GetFieldID()
		}
	}
	return 0
}

// SummaryPath is the summary object of one segment in a summary folder. It
// matches the coordinator's naming.
func SummaryPath(dir string, segmentID int64) string {
	return dir + strconv.FormatInt(segmentID, 10)
}

func loadHierarchy(ctx context.Context, store Storage, path string, dim int) (*engine.Hierarchy, error) {
	data, err := store.Read(ctx, path)
	if err != nil {
		return nil, err
	}
	h, err := engine.Unmarshal(data)
	if err != nil {
		return nil, err
	}
	if h.Dim != dim {
		return nil, merr.WrapErrParameterInvalidMsg("hierarchy %s has dim %d, the field has %d", path, h.Dim, dim)
	}
	return h, nil
}

// summarize reads each segment once per pass, where it runs, and writes its
// summary. Segments to score are scored against the current hierarchy from
// their summaries, so drift costs no extra read.
func summarize(ctx context.Context, req *topicclusteringpb.Request, in Inputs) (*topicclusteringpb.TaskResult, error) {
	dim := int(req.GetSettings().GetDim())
	score := make(map[int64]bool, len(req.GetScoreSegmentIds()))
	for _, id := range req.GetScoreSegmentIds() {
		score[id] = true
	}
	var h *engine.Hierarchy
	if len(score) > 0 {
		var err error
		if h, err = loadHierarchy(ctx, in.Storage, req.GetHierarchyPath(), dim); err != nil {
			return nil, err
		}
	}
	result := &topicclusteringpb.TaskResult{}
	for _, seg := range in.Segments {
		src := &segmentSource{
			dim:       dim,
			fieldID:   req.GetSettings().GetFieldId(),
			pkFieldID: pkFieldID(req),
			batchSize: int(req.GetBatchSize()),
			segments:  []Segment{seg},
		}
		s, err := engine.Summarize(ctx, src, engine.SummaryConfig{
			Points:     int(max(req.GetSummaryPoints()[seg.ID], 2)),
			Metric:     engine.Metric(req.GetSettings().GetMetric()),
			BatchSize:  int(req.GetBatchSize()),
			Epochs:     int(req.GetEpochs()),
			SampleSize: int(req.GetSampleSize()),
			Seed:       req.GetSeed() ^ seg.ID,
		})
		if err != nil {
			return nil, err
		}
		if err := in.Storage.Write(ctx, SummaryPath(req.GetSummaryDir(), seg.ID), s.Marshal()); err != nil {
			return nil, err
		}
		result.NumSummarized += s.NumVectors()
		if score[seg.ID] {
			n, sum, err := h.ScoreSummary(s)
			if err != nil {
				return nil, err
			}
			result.NumVectors += n
			result.DistanceSum += sum
		}
	}
	if h != nil {
		// The coordinator adds up the sums over tasks and compares with the
		// collection's ratio; this score is for the task's own log.
		result.DriftScore = h.DriftScore(result.NumVectors, result.DistanceSum, engine.DefaultDriftRatio)
	}
	return result, nil
}

// build merges the summaries of the listed segments into a hierarchy. It
// reads no raw vectors.
func build(ctx context.Context, req *topicclusteringpb.Request, store Storage) (*topicclusteringpb.TaskResult, error) {
	summaries := make([]*engine.Summary, 0, len(req.GetSegmentIds()))
	var points int64
	for _, id := range req.GetSegmentIds() {
		data, err := store.Read(ctx, SummaryPath(req.GetSummaryDir(), id))
		if err != nil {
			return nil, err
		}
		s, err := engine.UnmarshalSummary(data)
		if err != nil {
			return nil, err
		}
		if s.Dim != int(req.GetSettings().GetDim()) {
			return nil, merr.WrapErrParameterInvalidMsg("summary of segment %d has dim %d, the field has %d", id, s.Dim, req.GetSettings().GetDim())
		}
		points += int64(len(s.Points))
		summaries = append(summaries, s)
	}
	levels := req.GetSettings().GetLevels()
	branching := make([]int, len(levels))
	for i, k := range levels {
		branching[i] = int(k)
	}
	h, err := engine.FitSummaries(ctx, summaries, engine.Config{
		Branching: branching,
		Metric:    engine.Metric(req.GetSettings().GetMetric()),
		Epochs:    int(req.GetEpochs()),
		Seed:      req.GetSeed(),
	})
	if err != nil {
		return nil, err
	}
	data, err := h.Marshal()
	if err != nil {
		return nil, err
	}
	if err := store.Write(ctx, req.GetHierarchyPath(), data); err != nil {
		return nil, err
	}
	return &topicclusteringpb.TaskResult{
		NumVectors:       h.NumVectors,
		BaselineDistance: h.BaselineDistance,
		NumTopics:        countTopics(h.Roots),
		NumSummarized:    points,
	}, nil
}

func countTopics(nodes []*engine.Node) int64 {
	n := int64(len(nodes))
	for _, c := range nodes {
		n += countTopics(c.Children)
	}
	return n
}
