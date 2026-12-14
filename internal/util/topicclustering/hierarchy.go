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
	"math"
	"math/rand"

	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// VectorSource streams every vector of a field. Scan may be called several
// times and must yield the same vectors each time; the order may differ.
// Batches are only valid for the duration of the callback.
type VectorSource interface {
	Dim() int
	Scan(ctx context.Context, fn func(batch [][]float32) error) error
}

// Node is one topic. Leaves are the finest topics.
type Node struct {
	Centroid []float32 `json:"centroid"`
	// Count is the number of vectors assigned to this topic at fit time.
	Count int64 `json:"count"`
	// MeanDistance is the mean distance of those vectors to Centroid.
	MeanDistance float64 `json:"mean_distance"`
	Children     []*Node `json:"children,omitempty"`
}

// Hierarchy is a fitted topic tree.
type Hierarchy struct {
	FormatVersion int     `json:"format_version"`
	Dim           int     `json:"dim"`
	Metric        Metric  `json:"metric"`
	Branching     []int   `json:"branching"`
	NumVectors    int64   `json:"num_vectors"`
	Roots         []*Node `json:"roots"`
	// BaselineDistance is the mean distance of every vector to its leaf topic
	// at fit time. Drift is measured against it.
	BaselineDistance float64 `json:"baseline_distance"`
}

const formatVersion = 1

// Fit builds the hierarchy level by level over every vector of src.
//
// For each level, one pass routes every vector to its parent topic (the leaf
// of the levels built so far) and keeps a reservoir sample per parent. The
// children of each parent are seeded with k-means++ on that sample, then
// refined with Epochs passes of mini-batch k-means over all vectors routed
// to the parent. A last pass records counts and distances. Children that
// end up empty are dropped, so a parent can have fewer than Branching[l]
// children when its data does not support that many.
func Fit(ctx context.Context, src VectorSource, cfg Config) (*Hierarchy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	dim := src.Dim()
	if dim <= 0 {
		return nil, merr.WrapErrParameterInvalidMsg("topic clustering needs a positive dimension, got %d", dim)
	}
	f := &fitter{
		cfg: cfg,
		dim: dim,
		rng: rand.New(rand.NewSource(cfg.Seed)), // #nosec G404 -- clustering seed, not security sensitive
		h: &Hierarchy{
			FormatVersion: formatVersion,
			Dim:           dim,
			Metric:        cfg.Metric,
			Branching:     append([]int(nil), cfg.Branching...),
		},
	}
	// A virtual root holds the top level as its children while fitting.
	root := &Node{}
	for level := range cfg.Branching {
		if err := f.fitLevel(ctx, src, root, level); err != nil {
			return nil, err
		}
		if len(root.Children) == 0 {
			return nil, merr.WrapErrParameterInvalidMsg("topic clustering found no vectors to cluster")
		}
	}
	if err := f.finalize(ctx, src, root); err != nil {
		return nil, err
	}
	f.h.Roots = root.Children
	return f.h, nil
}

type fitter struct {
	cfg Config
	dim int
	rng *rand.Rand
	h   *Hierarchy
}

// parentsAt returns the nodes at depth level-1 below root (root itself for
// level 0), in a stable order.
func parentsAt(root *Node, level int) []*Node {
	nodes := []*Node{root}
	for i := 0; i < level; i++ {
		next := make([]*Node, 0)
		for _, n := range nodes {
			next = append(next, n.Children...)
		}
		nodes = next
	}
	return nodes
}

func (f *fitter) prepare(batch [][]float32, buf [][]float32) ([][]float32, error) {
	buf = buf[:0]
	for _, v := range batch {
		if len(v) != f.dim {
			return nil, merr.WrapErrParameterInvalidMsg("topic clustering got a vector of dimension %d, want %d", len(v), f.dim)
		}
		if f.cfg.Metric == MetricL2 {
			buf = append(buf, v)
			continue
		}
		c := make([]float32, f.dim)
		copy(c, v)
		normalize(c)
		buf = append(buf, c)
	}
	return buf, nil
}

func (f *fitter) fitLevel(ctx context.Context, src VectorSource, root *Node, level int) error {
	parents := parentsAt(root, level)
	index := make(map[*Node]int, len(parents))
	for i, p := range parents {
		index[p] = i
	}
	k := f.cfg.Branching[level]
	perParent := f.cfg.SampleSize / len(parents)
	if perParent < k*MinSamplesPerTopic {
		perParent = k * MinSamplesPerTopic
	}

	// Pass 1: reservoir sample per parent.
	samples := make([][][]float32, len(parents))
	seen := make([]int64, len(parents))
	var buf [][]float32
	err := src.Scan(ctx, func(batch [][]float32) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		vecs, err := f.prepare(batch, buf)
		if err != nil {
			return err
		}
		buf = vecs
		for _, v := range vecs {
			// A parent that the previous level left without vectors has no
			// children, so descend can stop above this level; skip those.
			p, ok := index[descend(root, v, level, f.cfg.Metric)]
			if !ok {
				continue
			}
			seen[p]++
			if len(samples[p]) < perParent {
				samples[p] = append(samples[p], cloneVec(v))
			} else if j := f.rng.Int63n(seen[p]); j < int64(perParent) {
				samples[p][j] = cloneVec(v)
			}
		}
		return nil
	})
	if err != nil {
		return err
	}

	// Seed children with k-means++ on each sample.
	for i, p := range parents {
		if len(samples[i]) == 0 {
			continue
		}
		centroids := f.kmeansPlusPlus(samples[i], k)
		p.Children = make([]*Node, len(centroids))
		for j, c := range centroids {
			p.Children[j] = &Node{Centroid: c}
		}
	}

	// Passes 2..: mini-batch k-means over all vectors (Sculley, 2010). Each
	// child moves toward its assigned vectors with a per-center learning
	// rate of 1/count, computed over the whole batch before updating.
	counts := make(map[*Node]int64)
	for epoch := 0; epoch < f.cfg.Epochs; epoch++ {
		pending := make([][]float32, 0, f.cfg.BatchSize)
		flush := func() {
			assigned := make([]*Node, len(pending))
			for i, v := range pending {
				p := descend(root, v, level, f.cfg.Metric)
				if len(p.Children) == 0 {
					continue
				}
				assigned[i] = p.Children[nearest(p.Children, v, f.cfg.Metric)]
			}
			for i, v := range pending {
				c := assigned[i]
				if c == nil {
					continue
				}
				counts[c]++
				eta := float32(1.0 / float64(counts[c]))
				for d := range c.Centroid {
					c.Centroid[d] += eta * (v[d] - c.Centroid[d])
				}
				if f.cfg.Metric != MetricL2 {
					normalize(c.Centroid)
				}
			}
			pending = pending[:0]
		}
		err := src.Scan(ctx, func(batch [][]float32) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			vecs, err := f.prepare(batch, buf)
			if err != nil {
				return err
			}
			buf = vecs
			for _, v := range vecs {
				pending = append(pending, cloneVec(v))
				if len(pending) == f.cfg.BatchSize {
					flush()
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
		flush()
	}

	// Drop children that never received a vector.
	for _, p := range parents {
		kept := p.Children[:0]
		for _, c := range p.Children {
			if counts[c] > 0 {
				kept = append(kept, c)
			}
		}
		p.Children = kept
	}
	return nil
}

// finalize records counts, mean distances and the baseline with the final
// centroids, and removes nodes that the final assignment leaves empty.
func (f *fitter) finalize(ctx context.Context, src VectorSource, root *Node) error {
	sums := make(map[*Node]float64)
	counts := make(map[*Node]int64)
	var total float64
	var n int64
	var buf [][]float32
	err := src.Scan(ctx, func(batch [][]float32) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		vecs, err := f.prepare(batch, buf)
		if err != nil {
			return err
		}
		buf = vecs
		for _, v := range vecs {
			node := root
			for len(node.Children) > 0 {
				node = node.Children[nearest(node.Children, v, f.cfg.Metric)]
				d := distance(node.Centroid, v, f.cfg.Metric)
				sums[node] += d
				counts[node]++
				if len(node.Children) == 0 {
					total += d
				}
			}
			n++
		}
		return nil
	})
	if err != nil {
		return err
	}
	var walk func(nodes []*Node) []*Node
	walk = func(nodes []*Node) []*Node {
		kept := nodes[:0]
		for _, node := range nodes {
			if counts[node] == 0 {
				continue
			}
			node.Count = counts[node]
			node.MeanDistance = sums[node] / float64(counts[node])
			node.Children = walk(node.Children)
			kept = append(kept, node)
		}
		return kept
	}
	root.Children = walk(root.Children)
	f.h.NumVectors = n
	if n > 0 {
		f.h.BaselineDistance = total / float64(n)
	}
	return nil
}

func (f *fitter) kmeansPlusPlus(points [][]float32, k int) [][]float32 {
	if k > len(points) {
		k = len(points)
	}
	centroids := make([][]float32, 0, k)
	centroids = append(centroids, cloneVec(points[f.rng.Intn(len(points))]))
	dist := make([]float64, len(points))
	for i, p := range points {
		dist[i] = distance(centroids[0], p, f.cfg.Metric)
	}
	for len(centroids) < k {
		var sum float64
		for _, d := range dist {
			sum += d
		}
		var next int
		if sum == 0 {
			// Every remaining point sits on a centroid already.
			break
		}
		r := f.rng.Float64() * sum
		for i, d := range dist {
			r -= d
			if r <= 0 {
				next = i
				break
			}
			next = i
		}
		c := cloneVec(points[next])
		centroids = append(centroids, c)
		for i, p := range points {
			if d := distance(c, p, f.cfg.Metric); d < dist[i] {
				dist[i] = d
			}
		}
	}
	return centroids
}

// Path returns the index of the topic chosen at each level for v, from the
// top level down. It is shorter than the number of levels when v lands in a
// topic that has no subtopics.
func (h *Hierarchy) Path(v []float32) ([]int, error) {
	if len(v) != h.Dim {
		return nil, merr.WrapErrParameterInvalidMsg("vector has dimension %d, want %d", len(v), h.Dim)
	}
	v = h.prepareOne(v)
	path := make([]int, 0, len(h.Branching))
	nodes := h.Roots
	for len(nodes) > 0 {
		i := nearest(nodes, v, h.Metric)
		path = append(path, i)
		nodes = nodes[i].Children
	}
	return path, nil
}

// LeafDistance returns the distance of v to its leaf topic.
func (h *Hierarchy) LeafDistance(v []float32) (float64, error) {
	if len(v) != h.Dim {
		return 0, merr.WrapErrParameterInvalidMsg("vector has dimension %d, want %d", len(v), h.Dim)
	}
	v = h.prepareOne(v)
	nodes := h.Roots
	d := math.Inf(1)
	for len(nodes) > 0 {
		i := nearest(nodes, v, h.Metric)
		d = distance(nodes[i].Centroid, v, h.Metric)
		nodes = nodes[i].Children
	}
	return d, nil
}

func (h *Hierarchy) prepareOne(v []float32) []float32 {
	if h.Metric == MetricL2 {
		return v
	}
	c := cloneVec(v)
	normalize(c)
	return c
}

// descend routes v from root down `levels` levels.
func descend(root *Node, v []float32, levels int, m Metric) *Node {
	node := root
	for i := 0; i < levels && len(node.Children) > 0; i++ {
		node = node.Children[nearest(node.Children, v, m)]
	}
	return node
}

func nearest(nodes []*Node, v []float32, m Metric) int {
	best, bestD := 0, math.Inf(1)
	for i, n := range nodes {
		if d := distance(n.Centroid, v, m); d < bestD {
			best, bestD = i, d
		}
	}
	return best
}

// distance is the squared L2 distance, or 1 - cosine for normalized vectors.
func distance(a, b []float32, m Metric) float64 {
	if m == MetricL2 {
		var s float64
		for i := range a {
			d := float64(a[i] - b[i])
			s += d * d
		}
		return s
	}
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	return 1 - dot
}

func normalize(v []float32) {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return
	}
	inv := float32(1 / math.Sqrt(s))
	for i := range v {
		v[i] *= inv
	}
}

func cloneVec(v []float32) []float32 {
	c := make([]float32, len(v))
	copy(c, v)
	return c
}
