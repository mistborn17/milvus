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

// Package topicclustering builds a hierarchy of topic centroids over every
// vector of a field ("k-means within k-means") and tells when new data has
// drifted far enough from it that it should be rebuilt.
//
// The package is pure Go and storage agnostic: callers stream vectors through
// a VectorSource, so the same code runs over segment binlogs on a DataNode and
// over in-memory slices in tests.
package topicclustering

import (
	"strconv"
	"strings"

	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// Metric is the distance the hierarchy is built and assigned with.
type Metric string

const (
	// MetricL2 uses squared euclidean distance.
	MetricL2 Metric = "L2"
	// MetricCosine uses 1 - cosine similarity. Vectors and centroids are
	// normalized, which is spherical k-means.
	MetricCosine Metric = "COSINE"
	// MetricIP is accepted for fields indexed with inner product. Topics are
	// built on normalized vectors, as with MetricCosine, because raw inner
	// product has no well-defined centroid.
	MetricIP Metric = "IP"
)

// Collection property keys that turn topic clustering on and configure it.
// They are set with AlterCollectionProperties, so no API change is needed.
const (
	PropEnabled    = "topic_clustering.enabled"
	PropField      = "topic_clustering.field"
	PropLevels     = "topic_clustering.levels"
	PropDriftRatio = "topic_clustering.drift_ratio"
)

const (
	DefaultBatchSize  = 4096
	DefaultEpochs     = 3
	DefaultSampleSize = 65536
	// MinSamplesPerTopic is the smallest sample kept per child topic, so a
	// deep level with many parents still seeds each of them well.
	MinSamplesPerTopic = 16
	DefaultDriftRatio  = 1.2
	// MaxLevels and MaxBranching bound the size of a hierarchy so a typo in a
	// collection property cannot ask for millions of centroids.
	MaxLevels    = 4
	MaxBranching = 4096
	MaxLeaves    = 1 << 20
)

// Config describes one hierarchy.
type Config struct {
	// Branching holds the number of child topics per node at each level, so
	// len(Branching) is the number of levels. {32, 8} builds 32 topics, each
	// split into at most 8 subtopics.
	Branching []int
	Metric    Metric
	// BatchSize is the mini-batch size of the refinement passes.
	BatchSize int
	// Epochs is the number of full passes over the data per level.
	Epochs int
	// SampleSize bounds the vectors kept in memory per level to seed the
	// children with k-means++. It is shared by the parents of the level, and
	// every parent keeps at least MinSamplesPerTopic per child it seeds.
	SampleSize int
	Seed       int64
}

// Validate fills defaults and checks the bounds.
func (c *Config) Validate() error {
	if len(c.Branching) == 0 {
		return merr.WrapErrParameterInvalidMsg("topic clustering needs at least one level")
	}
	if len(c.Branching) > MaxLevels {
		return merr.WrapErrParameterInvalidMsg("topic clustering supports at most %d levels, got %d", MaxLevels, len(c.Branching))
	}
	leaves := 1
	for i, k := range c.Branching {
		if k < 2 || k > MaxBranching {
			return merr.WrapErrParameterInvalidMsg("topic clustering level %d needs 2 to %d topics, got %d", i+1, MaxBranching, k)
		}
		leaves *= k
		if leaves > MaxLeaves {
			return merr.WrapErrParameterInvalidMsg("topic clustering levels %v give more than %d leaf topics", c.Branching, MaxLeaves)
		}
	}
	switch c.Metric {
	case "":
		c.Metric = MetricL2
	case MetricL2, MetricCosine, MetricIP:
	default:
		return merr.WrapErrParameterInvalidMsg("topic clustering does not support metric %s", c.Metric)
	}
	if c.BatchSize <= 0 {
		c.BatchSize = DefaultBatchSize
	}
	if c.Epochs <= 0 {
		c.Epochs = DefaultEpochs
	}
	if c.SampleSize <= 0 {
		c.SampleSize = DefaultSampleSize
	}
	return nil
}

// CollectionConfig is what the collection properties ask for.
type CollectionConfig struct {
	Enabled    bool
	FieldName  string
	Branching  []int
	DriftRatio float64
}

// ParseCollectionProperties reads the topic_clustering.* properties. A
// collection without topic_clustering.enabled=true returns Enabled false and
// no error, whatever the other keys say.
func ParseCollectionProperties(props map[string]string) (*CollectionConfig, error) {
	cfg := &CollectionConfig{DriftRatio: DefaultDriftRatio}
	enabled, ok := props[PropEnabled]
	if !ok {
		return cfg, nil
	}
	b, err := strconv.ParseBool(strings.TrimSpace(enabled))
	if err != nil {
		return nil, merr.WrapErrParameterInvalidMsg("%s must be true or false, got %q", PropEnabled, enabled)
	}
	if !b {
		return cfg, nil
	}
	cfg.Enabled = true
	cfg.FieldName = strings.TrimSpace(props[PropField])

	levels, ok := props[PropLevels]
	if !ok || strings.TrimSpace(levels) == "" {
		return nil, merr.WrapErrParameterInvalidMsg("%s is required when %s is true, for example \"32,8\"", PropLevels, PropEnabled)
	}
	for _, part := range strings.Split(levels, ",") {
		k, err := strconv.Atoi(strings.TrimSpace(part))
		if err != nil {
			return nil, merr.WrapErrParameterInvalidMsg("%s must be a comma-separated list of integers, got %q", PropLevels, levels)
		}
		cfg.Branching = append(cfg.Branching, k)
	}
	if err := (&Config{Branching: cfg.Branching}).Validate(); err != nil {
		return nil, err
	}

	if v, ok := props[PropDriftRatio]; ok && strings.TrimSpace(v) != "" {
		r, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if err != nil || r <= 1 {
			return nil, merr.WrapErrParameterInvalidMsg("%s must be a number greater than 1, got %q", PropDriftRatio, v)
		}
		cfg.DriftRatio = r
	}
	return cfg, nil
}
