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
	"sync"

	"github.com/milvus-io/milvus/internal/json"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// DriftMonitor measures how well a fitted hierarchy still describes new
// vectors. It tracks the mean distance of observed vectors to their leaf
// topic; when that grows past ratio times the fit-time baseline, the data
// has moved away from the topics and the hierarchy should be rebuilt.
//
// The monitor only needs the vectors written since the last fit, for example
// those of segments flushed after it, so checking drift is much cheaper than
// rebuilding.
type DriftMonitor struct {
	mu         sync.Mutex
	h          *Hierarchy
	ratio      float64
	minSamples int64
	sum        float64
	n          int64
}

// NewDriftMonitor returns a monitor that asks for a rebuild once at least
// minSamples vectors have been observed and their mean leaf distance is
// above ratio times the baseline.
func NewDriftMonitor(h *Hierarchy, ratio float64, minSamples int64) (*DriftMonitor, error) {
	if h == nil {
		return nil, merr.WrapErrParameterInvalidMsg("drift monitor needs a hierarchy")
	}
	if ratio <= 1 {
		return nil, merr.WrapErrParameterInvalidMsg("drift ratio must be greater than 1, got %f", ratio)
	}
	if minSamples < 1 {
		minSamples = 1
	}
	return &DriftMonitor{h: h, ratio: ratio, minSamples: minSamples}, nil
}

// Observe adds vectors written since the hierarchy was fitted.
func (m *DriftMonitor) Observe(batch [][]float32) error {
	var sum float64
	for _, v := range batch {
		d, err := m.h.LeafDistance(v)
		if err != nil {
			return err
		}
		sum += d
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.sum += sum
	m.n += int64(len(batch))
	return nil
}

// Score is the observed mean leaf distance divided by the baseline, or 0
// before anything was observed. 1 means new data fits as well as the data the
// hierarchy was built on.
func (m *DriftMonitor) Score() float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.scoreLocked()
}

func (m *DriftMonitor) scoreLocked() float64 {
	if m.n == 0 {
		return 0
	}
	mean := m.sum / float64(m.n)
	if m.h.BaselineDistance == 0 {
		if mean == 0 {
			return 1
		}
		// Every fitted vector sat on its centroid; any distance is drift.
		return m.ratio + 1
	}
	return mean / m.h.BaselineDistance
}

// Observed is the number of vectors observed so far.
func (m *DriftMonitor) Observed() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.n
}

// ShouldRebuild reports whether drift is past the ratio.
func (m *DriftMonitor) ShouldRebuild() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.n >= m.minSamples && m.scoreLocked() > m.ratio
}

// Marshal encodes the hierarchy for storage.
func (h *Hierarchy) Marshal() ([]byte, error) {
	return json.Marshal(h)
}

// Unmarshal decodes a hierarchy written by Marshal and checks it.
func Unmarshal(data []byte) (*Hierarchy, error) {
	h := &Hierarchy{}
	if err := json.Unmarshal(data, h); err != nil {
		return nil, merr.WrapErrDataIntegrity(err, "malformed topic hierarchy")
	}
	if h.FormatVersion != formatVersion {
		return nil, merr.WrapErrDataIntegrityMsg("unsupported topic hierarchy format version %d", h.FormatVersion)
	}
	var check func(nodes []*Node, depth int) error
	check = func(nodes []*Node, depth int) error {
		if len(nodes) > 0 && depth > len(h.Branching) {
			return merr.WrapErrDataIntegrityMsg("topic hierarchy is deeper than its %d levels", len(h.Branching))
		}
		for _, n := range nodes {
			if len(n.Centroid) != h.Dim {
				return merr.WrapErrDataIntegrityMsg("topic centroid has dimension %d, want %d", len(n.Centroid), h.Dim)
			}
			if err := check(n.Children, depth+1); err != nil {
				return err
			}
		}
		return nil
	}
	if err := check(h.Roots, 1); err != nil {
		return nil, err
	}
	return h, nil
}
