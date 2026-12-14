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

package datacoord

import (
	"context"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/datacoord/index"
	"github.com/milvus-io/milvus/internal/datacoord/meta"
	"github.com/milvus-io/milvus/internal/datacoord/taskresource"
	"github.com/milvus-io/milvus/internal/datacoord/topicclustering"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/hookutil"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// topicClusteringEnv is the coordinator's view the topic clustering
// inspector works on.
type topicClusteringEnv struct {
	meta      *meta.Meta
	indexMeta *index.IndexMeta
	storage   storage.ChunkManager
}

var _ topicclustering.Environment = (*topicClusteringEnv)(nil)

func collectionView(coll *meta.CollectionInfo) topicclustering.CollectionView {
	props := make(map[string]string, len(coll.Properties))
	for _, kv := range coll.Properties {
		props[kv.GetKey()] = kv.GetValue()
	}
	return topicclustering.CollectionView{ID: coll.ID, Schema: coll.Schema, Properties: props}
}

func (e *topicClusteringEnv) Collections() []topicclustering.CollectionView {
	colls := e.meta.GetCollections()
	out := make([]topicclustering.CollectionView, 0, len(colls))
	for _, coll := range colls {
		out = append(out, collectionView(coll))
	}
	return out
}

func (e *topicClusteringEnv) Collection(collectionID int64) (topicclustering.CollectionView, bool) {
	coll := e.meta.GetCollection(collectionID)
	if coll == nil || !coll.IsCreated() {
		return topicclustering.CollectionView{}, false
	}
	return collectionView(coll), true
}

// topicClusteringSegment selects the segments a hierarchy is built from:
// flushed, visible segments that hold inserted rows.
func topicClusteringSegment(seg *meta.SegmentInfo) bool {
	return meta.IsSegmentHealthy(seg) &&
		seg.GetState() == commonpb.SegmentState_Flushed &&
		seg.GetLevel() != datapb.SegmentLevel_L0 &&
		!seg.GetIsImporting() &&
		!seg.GetIsInvisible() &&
		seg.GetNumOfRows() > 0
}

func (e *topicClusteringEnv) Segments(collectionID int64) []topicclustering.SegmentView {
	segments := e.meta.SelectSegments(context.TODO(), meta.WithCollection(collectionID),
		meta.SegmentFilterFunc(topicClusteringSegment))
	out := make([]topicclustering.SegmentView, 0, len(segments))
	for _, seg := range segments {
		out = append(out, topicclustering.SegmentView{
			ID:             seg.GetID(),
			PartitionID:    seg.GetPartitionID(),
			NumRows:        seg.GetNumOfRows(),
			CompactionFrom: seg.GetCompactionFrom(),
		})
	}
	return out
}

func (e *topicClusteringEnv) IndexMetric(collectionID, fieldID int64) string {
	for _, idx := range e.indexMeta.GetFieldIndexes(collectionID, fieldID, "") {
		for _, kv := range idx.IndexParams {
			if kv.GetKey() == common.MetricTypeKey {
				return kv.GetValue()
			}
		}
	}
	return ""
}

func (e *topicClusteringEnv) SegmentBinlogs(ctx context.Context, collectionID int64, segmentIDs []int64) ([]*datapb.CompactionSegmentBinlogs, error) {
	out := make([]*datapb.CompactionSegmentBinlogs, 0, len(segmentIDs))
	for _, segID := range segmentIDs {
		seg := e.meta.GetHealthySegment(ctx, segID)
		if seg == nil || seg.GetCollectionID() != collectionID {
			return nil, merr.WrapErrSegmentNotFound(segID)
		}
		out = append(out, &datapb.CompactionSegmentBinlogs{
			SegmentID:           segID,
			CollectionID:        seg.GetCollectionID(),
			PartitionID:         seg.GetPartitionID(),
			Level:               seg.GetLevel(),
			InsertChannel:       seg.GetInsertChannel(),
			FieldBinlogs:        seg.GetBinlogs(),
			Field2StatslogPaths: seg.GetStatslogs(),
			Deltalogs:           seg.GetDeltalogs(),
			IsSorted:            seg.GetIsSorted(),
			StorageVersion:      seg.GetStorageVersion(),
			Manifest:            seg.GetManifestPath(),
			FieldLogicalSizes:   meta.SegmentFieldLogicalSizes(seg.SegmentInfo),
			CommitTimestamp:     seg.GetCommitTimestamp(),
		})
	}
	return out, nil
}

func (e *topicClusteringEnv) StorageConfig() *indexpb.StorageConfig {
	return meta.CreateStorageConfig()
}

func (e *topicClusteringEnv) StorageRoot() string {
	return e.storage.RootPath()
}

func (e *topicClusteringEnv) PluginContext(collectionID int64, schema *schemapb.CollectionSchema) ([]*commonpb.KeyValuePair, error) {
	return hookutil.GetStoragePluginContext(schema.GetProperties(), collectionID)
}

func (e *topicClusteringEnv) Price(rawBytes int64) taskcommon.Resource {
	return taskresource.Analyze(rawBytes)
}

func (e *topicClusteringEnv) Read(ctx context.Context, path string) ([]byte, error) {
	return e.storage.Read(ctx, path)
}

func (e *topicClusteringEnv) Remove(ctx context.Context, path string) error {
	return e.storage.Remove(ctx, path)
}

func (e *topicClusteringEnv) RemoveWithPrefix(ctx context.Context, prefix string) error {
	return e.storage.RemoveWithPrefix(ctx, prefix)
}

func (s *Server) initTopicClusteringInspector(storageCli storage.ChunkManager) error {
	if s.topicClusteringInspector != nil {
		return nil
	}
	tcMeta, err := topicclustering.NewMeta(s.ctx, s.meta.Catalog)
	if err != nil {
		return err
	}
	env := &topicClusteringEnv{meta: s.meta, indexMeta: s.indexMeta, storage: storageCli}
	s.topicClusteringInspector = topicclustering.NewInspector(s.ctx, env, tcMeta, s.allocator, s.globalScheduler,
		topicclustering.ParamsFromTable)
	return nil
}
