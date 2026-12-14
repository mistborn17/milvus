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

package index

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/milvus-io/milvus/client/v3/entity"
)

func TestSPFreshIndexDefaults(t *testing.T) {
	idx := NewSPFreshIndex(entity.COSINE)

	assert.Equal(t, SPFRESH, idx.IndexType())
	assert.Equal(t, map[string]string{
		MetricTypeKey: string(entity.COSINE),
		IndexTypeKey:  string(SPFRESH),
	}, idx.Params())
}

func TestSPFreshIndexOptions(t *testing.T) {
	idx := NewSPFreshIndex(entity.L2).
		WithPostingSizeLimit(512).
		WithMergeThreshold(32).
		WithReplicaCount(8).
		WithRngFactor(1.5).
		WithReassignRange(128)

	result := idx.Params()
	assert.EqualValues(t, entity.L2, result[MetricTypeKey])
	assert.EqualValues(t, SPFRESH, result[IndexTypeKey])
	assert.Equal(t, "512", result[spfreshPostingSizeLimitKey])
	assert.Equal(t, "32", result[spfreshMergeThresholdKey])
	assert.Equal(t, "8", result[spfreshReplicaCountKey])
	assert.Equal(t, "1.5", result[spfreshRngFactorKey])
	assert.Equal(t, "128", result[spfreshReassignRangeKey])

	// Params returns a copy, so callers can not change the index through it.
	result[spfreshReplicaCountKey] = "1"
	assert.Equal(t, "8", idx.Params()[spfreshReplicaCountKey])
}

func TestSPFreshAnnParam(t *testing.T) {
	ap := NewSPFreshAnnParam(64)
	ap.WithRadius(0.5)

	result := ap.Params()
	assert.Equal(t, 64, result[spfreshNProbeKey])
	assert.Equal(t, 0.5, result["radius"])
}
