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

// Package topicclustering runs topic clustering in DataCoord: it decides
// when a collection's topic hierarchy is built or checked for drift, sends
// those tasks to DataNodes through the global task scheduler, keeps their
// meta and removes old results. The clustering itself is in
// internal/util/topicclustering.
//
// The package does not import the DataCoord meta, so its decisions can be
// tested without a running coordinator; Environment is the coordinator's
// view it needs, supplied by the server.
package topicclustering

import (
	"context"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
)

// CollectionView is what the inspector reads of a collection.
type CollectionView struct {
	ID         int64
	Schema     *schemapb.CollectionSchema
	Properties map[string]string
}

// SegmentView is what the inspector reads of a segment.
type SegmentView struct {
	ID          int64
	PartitionID int64
	NumRows     int64
	// CompactionFrom lists the segments this one was compacted from.
	CompactionFrom []int64
}

// Environment is the coordinator state and services the inspector uses.
type Environment interface {
	// Collections returns the collections that are created and not being
	// dropped.
	Collections() []CollectionView
	// Collection returns one collection, and false when it is not created
	// or is being dropped.
	Collection(collectionID int64) (CollectionView, bool)
	// Segments returns the flushed, healthy segments of a collection that
	// hold inserted rows (no L0 segments, no segments still importing).
	Segments(collectionID int64) []SegmentView
	// IndexMetric returns the metric type of the vector index on a field,
	// or "" when the field has no index.
	IndexMetric(collectionID, fieldID int64) string
	// SegmentBinlogs describes the given segments for a DataNode to read.
	// It fails when one of them is no longer healthy.
	SegmentBinlogs(ctx context.Context, collectionID int64, segmentIDs []int64) ([]*datapb.CompactionSegmentBinlogs, error)
	// StorageConfig is the object storage a DataNode reads and writes.
	StorageConfig() *indexpb.StorageConfig
	// StorageRoot is the root path in that storage.
	StorageRoot() string
	// PluginContext returns the storage plugin context (encryption zones)
	// a DataNode needs to read the collection's data.
	PluginContext(collectionID int64, schema *schemapb.CollectionSchema) ([]*commonpb.KeyValuePair, error)
	// Price returns the resource a task that holds rawBytes of vectors
	// in memory reserves on a DataNode.
	Price(rawBytes int64) taskcommon.Resource
	// Read reads a file from object storage.
	Read(ctx context.Context, path string) ([]byte, error)
	// Remove removes a file from object storage. A missing file is not
	// an error.
	Remove(ctx context.Context, path string) error
	// RemoveWithPrefix removes every file under prefix.
	RemoveWithPrefix(ctx context.Context, prefix string) error
}

// IDAllocator allocates task IDs.
type IDAllocator interface {
	AllocID(ctx context.Context) (int64, error)
}
