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

import "strconv"

const (
	spfreshPostingSizeLimitKey = `posting_size_limit`
	spfreshMergeThresholdKey   = `merge_threshold`
	spfreshReplicaCountKey     = `replica_count`
	spfreshRngFactorKey        = `rng_factor`
	spfreshReassignRangeKey    = `reassign_range`
	spfreshNProbeKey           = `nprobe`
)

var _ Index = (*spfreshIndex)(nil)

// spfreshIndex is an SPFresh index: SPANN-style postings kept balanced by
// in-place split, merge and reassignment. Options left unset use the server
// defaults.
type spfreshIndex struct {
	baseIndex

	params map[string]string
}

func (idx *spfreshIndex) Params() map[string]string {
	result := map[string]string{
		MetricTypeKey: string(idx.metricType),
		IndexTypeKey:  string(SPFRESH),
	}
	for k, v := range idx.params {
		result[k] = v
	}
	return result
}

// WithPostingSizeLimit sets the length above which a posting is split.
func (idx *spfreshIndex) WithPostingSizeLimit(limit int) *spfreshIndex {
	idx.params[spfreshPostingSizeLimitKey] = strconv.Itoa(limit)
	return idx
}

// WithMergeThreshold sets the live size below which a posting is merged away.
func (idx *spfreshIndex) WithMergeThreshold(threshold int) *spfreshIndex {
	idx.params[spfreshMergeThresholdKey] = strconv.Itoa(threshold)
	return idx
}

// WithReplicaCount sets how many postings a vector may be written to.
func (idx *spfreshIndex) WithReplicaCount(count int) *spfreshIndex {
	idx.params[spfreshReplicaCountKey] = strconv.Itoa(count)
	return idx
}

// WithRngFactor sets how strictly boundary replicas are pruned.
func (idx *spfreshIndex) WithRngFactor(factor float64) *spfreshIndex {
	idx.params[spfreshRngFactorKey] = strconv.FormatFloat(factor, 'f', -1, 64)
	return idx
}

// WithReassignRange sets how many neighboring postings are checked for
// reassignment after a split.
func (idx *spfreshIndex) WithReassignRange(postings int) *spfreshIndex {
	idx.params[spfreshReassignRangeKey] = strconv.Itoa(postings)
	return idx
}

func NewSPFreshIndex(metricType MetricType) *spfreshIndex {
	return &spfreshIndex{
		baseIndex: baseIndex{
			metricType: metricType,
			indexType:  SPFRESH,
		},
		params: make(map[string]string),
	}
}

type spfreshAnnParam struct {
	baseAnnParam
	nprobe int
}

// NewSPFreshAnnParam sets how many postings a search probes.
func NewSPFreshAnnParam(nprobe int) spfreshAnnParam {
	return spfreshAnnParam{
		baseAnnParam: baseAnnParam{
			params: make(map[string]any),
		},
		nprobe: nprobe,
	}
}

func (ap spfreshAnnParam) Params() map[string]any {
	result := ap.baseAnnParam.params
	result[spfreshNProbeKey] = ap.nprobe
	return result
}
