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

package datanode

import (
	"context"
	"time"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/compaction"
	"github.com/milvus-io/milvus/internal/datanode/compactor"
	"github.com/milvus-io/milvus/internal/datanode/topicclustering"
	"github.com/milvus-io/milvus/internal/flushcommon/io"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/hookutil"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/topicclusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/workerpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func (node *DataNode) initTopicClustering() {
	node.topicClustering = topicclustering.NewExecutor(node.ctx, node.runTopicClustering)
}

func (node *DataNode) closeTopicClustering() {
	if node.topicClustering != nil {
		node.topicClustering.Close()
	}
}

func (node *DataNode) topicClusteringSlots() int64 {
	if node.topicClustering == nil {
		return 0
	}
	return node.topicClustering.Slots()
}

func (node *DataNode) topicClusteringResource() taskcommon.Resource {
	if node.topicClustering == nil {
		return taskcommon.Resource{}
	}
	return node.topicClustering.Resource()
}

func (node *DataNode) topicClusteringNotReady() error {
	if node.topicClustering == nil {
		return merr.WrapErrServiceNotReady(paramtable.GetRole(), node.GetNodeID(), "topic clustering not initialized")
	}
	return nil
}

func (node *DataNode) createTopicClustering(ctx context.Context, clusterID string, req *topicclusteringpb.Request, slot int64, resource taskcommon.Resource) (*commonpb.Status, error) {
	if err := node.topicClusteringNotReady(); err != nil {
		return merr.Status(err), nil
	}
	if err := hookutil.RegisterEZsFromPluginContext(req.GetPluginContext()); err != nil {
		return merr.Status(err), nil
	}
	if err := node.topicClustering.Create(ctx, clusterID, req, slot, resource); err != nil {
		mlog.Warn(ctx, "topic clustering task rejected", mlog.FieldTaskID(req.GetTaskId()), mlog.Err(err))
		return merr.Status(err), nil
	}
	return merr.Success(), nil
}

// queryTopicClustering answers a QueryTask. A task this node does not know
// is reported as None: the coordinator dispatches it again.
func (node *DataNode) queryTopicClustering(_ context.Context, clusterID string, taskID int64) (*workerpb.QueryTaskResponse, error) {
	if err := node.topicClusteringNotReady(); err != nil {
		return &workerpb.QueryTaskResponse{Status: merr.Status(err)}, nil
	}
	result, state, reason, ok := node.topicClustering.Query(clusterID, taskID)
	if !ok {
		result = &topicclusteringpb.Result{TaskId: taskID}
	}
	result.Status = merr.Success()
	properties := taskcommon.NewProperties(nil)
	properties.AppendTaskState(state)
	properties.AppendReason(reason)
	return wrapQueryTaskResult(result, properties)
}

func (node *DataNode) dropTopicClustering(_ context.Context, clusterID string, taskID int64) (*commonpb.Status, error) {
	if err := node.topicClusteringNotReady(); err != nil {
		return merr.Status(err), nil
	}
	node.topicClustering.Drop(clusterID, taskID)
	return merr.Success(), nil
}

// runTopicClustering reads the request's segments and runs the summarize or
// build task. A build has no segments: it reads the summaries.
func (node *DataNode) runTopicClustering(ctx context.Context, req *topicclusteringpb.Request) (*topicclusteringpb.TaskResult, error) {
	cfg := req.GetStorageConfig()
	if cfg == nil {
		return nil, merr.WrapErrParameterInvalidMsg("topic clustering task %d has no storage config", req.GetTaskId())
	}
	pkField, err := typeutil.GetPrimaryFieldSchema(req.GetSchema())
	if err != nil {
		return nil, err
	}
	cm, err := node.storageFactory.NewChunkManager(ctx, cfg)
	if err != nil {
		return nil, err
	}
	binlogIO := io.NewBinlogIO(cm)
	readSchema := topicClusteringReadSchema(req.GetSchema(), pkField.GetFieldID(), req.GetSettings().GetFieldId())
	now := time.Now()
	segments := make([]topicclustering.Segment, 0, len(req.GetSegments()))
	for _, seg := range req.GetSegments() {
		deletes, err := compaction.ComposeDeleteFromDeltalogs(ctx, pkField.GetDataType(), seg,
			storage.WithDownloader(binlogIO.Download),
			storage.WithStorageConfig(cfg))
		if err != nil {
			return nil, err
		}
		// Expiry by collection TTL is left to compaction: an expired row
		// still says what the collection held.
		filter := compaction.NewEntityFilter(deletes, 0, now, seg.GetCommitTimestamp())
		segments = append(segments, topicclustering.Segment{
			ID:   seg.GetSegmentID(),
			Open: openTopicClusteringSegment(seg, readSchema, cfg, req.GetCollectionId(), binlogIO),
			Keep: func(pk any, ts uint64) bool { return !filter.Filtered(pk, ts, -1) },
		})
	}
	return topicclustering.Run(ctx, req, topicclustering.Inputs{Segments: segments, Storage: cm})
}

func openTopicClusteringSegment(seg *datapb.CompactionSegmentBinlogs, schema *schemapb.CollectionSchema, cfg *indexpb.StorageConfig,
	collectionID int64, binlogIO io.BinlogIO,
) func(ctx context.Context) (topicclustering.RecordReader, error) {
	return func(ctx context.Context) (topicclustering.RecordReader, error) {
		reader, err := compactor.OpenSegmentRecordReader(ctx, seg, schema, cfg,
			storage.WithCollectionID(collectionID),
			storage.WithDownloader(binlogIO.Download),
			storage.WithVersion(seg.GetStorageVersion()),
			storage.WithStorageConfig(cfg))
		if err != nil {
			return nil, err
		}
		return recordReader{reader}, nil
	}
}

// topicClusteringReadSchema keeps the fields a topic clustering task reads:
// the row ID and timestamp, the primary key and the vector field.
func topicClusteringReadSchema(schema *schemapb.CollectionSchema, pkFieldID, vectorFieldID int64) *schemapb.CollectionSchema {
	read := proto.Clone(schema).(*schemapb.CollectionSchema)
	fields := make([]*schemapb.FieldSchema, 0, 4)
	for _, f := range read.GetFields() {
		switch f.GetFieldID() {
		case common.RowIDField, common.TimeStampField, pkFieldID, vectorFieldID:
			fields = append(fields, f)
		}
	}
	read.Fields = fields
	read.StructArrayFields = nil
	return read
}

type recordReader struct{ storage.RecordReader }

func (r recordReader) Next() (topicclustering.Record, error) {
	rec, err := r.RecordReader.Next()
	if err != nil {
		return nil, err
	}
	return rec, nil
}
