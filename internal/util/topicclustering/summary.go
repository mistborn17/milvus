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
	"encoding/binary"
	"math"
	"math/rand"

	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// A Summary is the local clustering of one segment: a set of weighted points
// that stand for the segment's vectors. The topics of a whole collection are
// built from the summaries of its segments (FitSummaries), so the raw vectors
// are read once, where they are stored, and only the small summaries move.
//
// Each point keeps what the merge needs to be exact for the vectors it
// stands for, as long as they all go to the same topic:
//   - L2: the mean of the vectors and the sum of their squared distances to
//     it, so the mean squared distance to any centroid c is
//     |mean - c|^2 + SSE/Count.
//   - COSINE and IP: the mean of the normalized vectors, not normalized
//     itself, so the mean of 1 - cos(v, c) to any unit centroid c is
//     1 - mean . c.
type Summary struct {
	Dim    int
	Metric Metric
	Points []SummaryPoint
}

// SummaryPoint is one local cluster of a segment.
type SummaryPoint struct {
	Mean  []float32
	Count int64
	// SSE is the sum of squared L2 distances of the vectors to Mean. It is 0
	// for COSINE and IP, where Mean alone gives exact distances.
	SSE float64
}

// SummaryConfig describes how a segment is summarized.
type SummaryConfig struct {
	// Points is the number of local clusters to keep. A segment with at most
	// this many vectors keeps every vector as its own point.
	Points int
	Metric Metric
	// BatchSize, Epochs, SampleSize and Seed are passed to the local k-means.
	BatchSize  int
	Epochs     int
	SampleSize int
	Seed       int64
}

// NumVectors is the number of vectors the summary stands for.
func (s *Summary) NumVectors() int64 {
	var n int64
	for _, p := range s.Points {
		n += p.Count
	}
	return n
}

// Summarize clusters the vectors of src into at most cfg.Points weighted
// points. It reads src at most cfg.Epochs+3 times and keeps at most the
// sample, one batch and the points in memory.
func Summarize(ctx context.Context, src VectorSource, cfg SummaryConfig) (*Summary, error) {
	if cfg.Points < 2 || cfg.Points > MaxBranching {
		return nil, merr.WrapErrParameterInvalidMsg("topic clustering keeps 2 to %d summary points per segment, got %d", MaxBranching, cfg.Points)
	}
	fitCfg := Config{
		Branching:  []int{cfg.Points},
		Metric:     cfg.Metric,
		BatchSize:  cfg.BatchSize,
		Epochs:     cfg.Epochs,
		SampleSize: cfg.SampleSize,
		Seed:       cfg.Seed,
	}
	if err := fitCfg.Validate(); err != nil {
		return nil, err
	}
	dim := src.Dim()
	if dim <= 0 {
		return nil, merr.WrapErrParameterInvalidMsg("topic clustering needs a positive dimension, got %d", dim)
	}
	s := &Summary{Dim: dim, Metric: fitCfg.Metric}
	prep := &fitter{cfg: fitCfg, dim: dim}

	// Small segments keep every vector.
	var small [][]float32
	var count int
	err := src.Scan(ctx, func(batch [][]float32) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		vecs, err := prep.prepare(batch, nil)
		if err != nil {
			return err
		}
		count += len(vecs)
		if count <= cfg.Points {
			for _, v := range vecs {
				small = append(small, cloneVec(v))
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if count <= cfg.Points {
		for _, v := range small {
			s.Points = append(s.Points, SummaryPoint{Mean: v, Count: 1})
		}
		return s, nil
	}

	h, err := Fit(ctx, src, Config{
		Branching:  []int{cfg.Points},
		Metric:     fitCfg.Metric,
		BatchSize:  fitCfg.BatchSize,
		Epochs:     fitCfg.Epochs,
		SampleSize: fitCfg.SampleSize,
		Seed:       fitCfg.Seed,
	})
	if err != nil {
		return nil, err
	}

	// One more pass gives the exact mean (and SSE) of every local cluster.
	k := len(h.Roots)
	sums := make([][]float64, k)
	sq := make([]float64, k)
	counts := make([]int64, k)
	for i := range sums {
		sums[i] = make([]float64, dim)
	}
	var buf [][]float32
	err = src.Scan(ctx, func(batch [][]float32) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		vecs, err := prep.prepare(batch, buf)
		if err != nil {
			return err
		}
		buf = vecs
		for _, v := range vecs {
			i := nearest(h.Roots, v, fitCfg.Metric)
			counts[i]++
			for d, x := range v {
				sums[i][d] += float64(x)
				sq[i] += float64(x) * float64(x)
			}
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	// Fit dropped the centroids that its last pass, with the same rule, left
	// empty, so every count here is positive.
	for i := range sums {
		n := float64(counts[i])
		mean := make([]float32, dim)
		var meanSq float64
		for d := range mean {
			m := sums[i][d] / n
			mean[d] = float32(m)
			meanSq += m * m
		}
		p := SummaryPoint{Mean: mean, Count: counts[i]}
		if fitCfg.Metric == MetricL2 {
			// sum |v - m|^2 = sum |v|^2 - n |m|^2
			p.SSE = math.Max(sq[i]-n*meanSq, 0)
		}
		s.Points = append(s.Points, p)
	}
	return s, nil
}

// pointDistance is the mean distance of the vectors of p to the centroid c.
func pointDistance(p *SummaryPoint, c []float32, m Metric) float64 {
	if m == MetricL2 {
		return distance(c, p.Mean, m) + p.SSE/float64(p.Count)
	}
	return distance(c, p.Mean, m)
}

// FitSummaries builds a hierarchy from the summaries of a collection's
// segments. It is weighted hierarchical k-means over the points: for each
// level, the points of every parent are clustered with weighted k-means++
// seeding and cfg.Epochs Lloyd iterations, each point counting as its
// number of vectors. Counts, mean distances and the drift baseline are
// exact for the vectors behind the points, as long as every point's vectors
// share one topic. Nothing is read from storage, and memory is the points
// plus the centroids.
func FitSummaries(ctx context.Context, summaries []*Summary, cfg Config) (*Hierarchy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	var points []*SummaryPoint
	dim := 0
	for _, s := range summaries {
		if s == nil {
			continue
		}
		if dim == 0 {
			dim = s.Dim
		}
		if s.Dim != dim {
			return nil, merr.WrapErrParameterInvalidMsg("topic clustering summaries have dimensions %d and %d", dim, s.Dim)
		}
		if !sameMetricFamily(s.Metric, cfg.Metric) {
			return nil, merr.WrapErrParameterInvalidMsg("topic clustering summary was made with metric %s, want %s", s.Metric, cfg.Metric)
		}
		for i := range s.Points {
			if s.Points[i].Count > 0 {
				points = append(points, &s.Points[i])
			}
		}
	}
	if len(points) == 0 {
		return nil, merr.WrapErrParameterInvalidMsg("topic clustering found no vectors to cluster")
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
	root := &Node{}
	groups := map[*Node][]*SummaryPoint{root: points}
	for level, k := range cfg.Branching {
		next := make(map[*Node][]*SummaryPoint)
		for _, parent := range parentsAt(root, level) {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			// Every parent below the top has points: empty children are
			// dropped as they are made.
			children, assigned := f.weightedKMeans(groups[parent], k)
			parent.Children = children
			for i, c := range children {
				next[c] = assigned[i]
			}
		}
		groups = next
	}

	// Counts, mean distances and the baseline. Points are routed with the
	// same centroids and rule as the last assignment of each level, so every
	// node keeps at least one point.
	var total float64
	var n int64
	for _, p := range points {
		node := root
		for len(node.Children) > 0 {
			node = node.Children[nearestPoint(node.Children, p, cfg.Metric)]
			d := pointDistance(p, node.Centroid, cfg.Metric)
			node.Count += p.Count
			node.MeanDistance += d * float64(p.Count)
			if len(node.Children) == 0 {
				total += d * float64(p.Count)
			}
		}
		n += p.Count
	}
	var walk func(nodes []*Node) []*Node
	walk = func(nodes []*Node) []*Node {
		for _, node := range nodes {
			node.MeanDistance /= float64(node.Count)
			walk(node.Children)
		}
		return nodes
	}
	f.h.Roots = walk(root.Children)
	f.h.NumVectors = n
	f.h.BaselineDistance = total / float64(n)
	return f.h, nil
}

func sameMetricFamily(a, b Metric) bool {
	return (a == MetricL2) == (b == MetricL2)
}

func nearestPoint(nodes []*Node, p *SummaryPoint, m Metric) int {
	// The SSE term is the same for every centroid, so the plain distance to
	// the mean picks the same node.
	return nearest(nodes, p.Mean, m)
}

// weightedKMeans clusters points into at most k children and returns them
// with the points assigned to each.
func (f *fitter) weightedKMeans(points []*SummaryPoint, k int) ([]*Node, [][]*SummaryPoint) {
	return f.lloyd(points, f.weightedSeed(points, k))
}

// lloyd refines the centroids with cfg.Epochs weighted Lloyd iterations and
// returns the children that keep at least one point, with their points.
func (f *fitter) lloyd(points []*SummaryPoint, centroids [][]float32) ([]*Node, [][]*SummaryPoint) {
	nodes := make([]*Node, len(centroids))
	for i, c := range centroids {
		nodes[i] = &Node{Centroid: c}
	}
	assign := make([]int, len(points))
	for iter := 0; ; iter++ {
		for i, p := range points {
			assign[i] = nearestPoint(nodes, p, f.cfg.Metric)
		}
		if iter == f.cfg.Epochs {
			break
		}
		sums := make([][]float64, len(nodes))
		weights := make([]float64, len(nodes))
		for i := range sums {
			sums[i] = make([]float64, f.dim)
		}
		for i, p := range points {
			c := assign[i]
			w := float64(p.Count)
			weights[c] += w
			for d, x := range p.Mean {
				sums[c][d] += w * float64(x)
			}
		}
		for c, node := range nodes {
			if weights[c] == 0 {
				// No points this round; the centroid stays where it is.
				continue
			}
			for d := range node.Centroid {
				node.Centroid[d] = float32(sums[c][d] / weights[c])
			}
			if f.cfg.Metric != MetricL2 {
				normalize(node.Centroid)
			}
		}
	}
	members := make([][]*SummaryPoint, len(nodes))
	for i, p := range points {
		members[assign[i]] = append(members[assign[i]], p)
	}
	var children []*Node
	var groups [][]*SummaryPoint
	for i, node := range nodes {
		if len(members[i]) == 0 {
			continue
		}
		children = append(children, node)
		groups = append(groups, members[i])
	}
	return children, groups
}

// weightedSeed is k-means++ where a point is picked with probability
// proportional to its weight times its squared distance to the nearest
// centroid so far.
func (f *fitter) weightedSeed(points []*SummaryPoint, k int) [][]float32 {
	if k > len(points) {
		k = len(points)
	}
	pick := func(score []float64) int { return weightedPick(score, f.rng.Float64()) }
	score := make([]float64, len(points))
	for i, p := range points {
		score[i] = float64(p.Count)
	}
	first := pick(score)
	centroids := [][]float32{f.centroidOf(points[first])}
	dist := make([]float64, len(points))
	for i, p := range points {
		dist[i] = distance(centroids[0], p.Mean, f.cfg.Metric)
	}
	for len(centroids) < k {
		for i, p := range points {
			score[i] = float64(p.Count) * dist[i]
		}
		next := pick(score)
		if next < 0 {
			// Every remaining point sits on a centroid already.
			break
		}
		c := f.centroidOf(points[next])
		centroids = append(centroids, c)
		for i, p := range points {
			if d := distance(c, p.Mean, f.cfg.Metric); d < dist[i] {
				dist[i] = d
			}
		}
	}
	return centroids
}

// weightedPick returns the index i with probability score[i]/sum(score),
// for u drawn uniformly from [0, 1), or -1 when every score is 0.
func weightedPick(score []float64, u float64) int {
	var sum float64
	for _, s := range score {
		sum += s
	}
	if sum == 0 {
		return -1
	}
	r := u * sum
	last := -1
	for i, s := range score {
		if s == 0 {
			continue
		}
		last = i
		if r < s {
			return i
		}
		r -= s
	}
	// Rounding left r at or past the end.
	return last
}

func (f *fitter) centroidOf(p *SummaryPoint) []float32 {
	c := cloneVec(p.Mean)
	if f.cfg.Metric != MetricL2 {
		normalize(c)
	}
	return c
}

// ScoreSummary returns the number of vectors behind s and the sum of their
// distances to their leaf topics, so drift can be added up over segments.
func (h *Hierarchy) ScoreSummary(s *Summary) (int64, float64, error) {
	if s.Dim != h.Dim {
		return 0, 0, merr.WrapErrParameterInvalidMsg("summary has dimension %d, want %d", s.Dim, h.Dim)
	}
	if !sameMetricFamily(s.Metric, h.Metric) {
		return 0, 0, merr.WrapErrParameterInvalidMsg("summary was made with metric %s, want %s", s.Metric, h.Metric)
	}
	var n int64
	var sum float64
	for i := range s.Points {
		p := &s.Points[i]
		if p.Count == 0 {
			continue
		}
		nodes := h.Roots
		d := math.Inf(1)
		for len(nodes) > 0 {
			j := nearestPoint(nodes, p, h.Metric)
			d = pointDistance(p, nodes[j].Centroid, h.Metric)
			nodes = nodes[j].Children
		}
		n += p.Count
		sum += d * float64(p.Count)
	}
	return n, sum, nil
}

// DriftScore turns a sum of leaf distances over n vectors into a score
// against the hierarchy's baseline, as DriftMonitor.Score does.
func (h *Hierarchy) DriftScore(n int64, sum, ratio float64) float64 {
	if n == 0 {
		return 0
	}
	mean := sum / float64(n)
	if h.BaselineDistance == 0 {
		if mean == 0 {
			return 1
		}
		return ratio + 1
	}
	return mean / h.BaselineDistance
}

const summaryMagic = "TCS1"

// Marshal encodes the summary in a compact little-endian binary format:
// magic, dim, metric, point count, then per point count, SSE and the mean.
func (s *Summary) Marshal() []byte {
	size := 4 + 4 + 1 + len(s.Metric) + 8 + len(s.Points)*(8+8+4*s.Dim)
	buf := make([]byte, 0, size)
	buf = append(buf, summaryMagic...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(s.Dim))
	buf = append(buf, byte(len(s.Metric)))
	buf = append(buf, s.Metric...)
	buf = binary.LittleEndian.AppendUint64(buf, uint64(len(s.Points)))
	for _, p := range s.Points {
		buf = binary.LittleEndian.AppendUint64(buf, uint64(p.Count))
		buf = binary.LittleEndian.AppendUint64(buf, math.Float64bits(p.SSE))
		for _, x := range p.Mean {
			buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(x))
		}
	}
	return buf
}

// UnmarshalSummary decodes a summary written by Marshal.
func UnmarshalSummary(data []byte) (*Summary, error) {
	bad := func(what string) (*Summary, error) {
		return nil, merr.WrapErrDataIntegrityMsg("malformed topic clustering summary: %s", what)
	}
	if len(data) < 9 || string(data[:4]) != summaryMagic {
		return bad("bad header")
	}
	dim := int(binary.LittleEndian.Uint32(data[4:]))
	ml := int(data[8])
	off := 9
	if dim <= 0 || len(data) < off+ml+8 {
		return bad("bad header")
	}
	s := &Summary{Dim: dim, Metric: Metric(data[off : off+ml])}
	off += ml
	switch s.Metric {
	case MetricL2, MetricCosine, MetricIP:
	default:
		return bad("unknown metric")
	}
	n := binary.LittleEndian.Uint64(data[off:])
	off += 8
	per := uint64(16 + 4*dim)
	if n > uint64(len(data)-off)/per || uint64(len(data)-off) != n*per {
		return bad("wrong length")
	}
	s.Points = make([]SummaryPoint, n)
	for i := range s.Points {
		p := &s.Points[i]
		p.Count = int64(binary.LittleEndian.Uint64(data[off:]))
		p.SSE = math.Float64frombits(binary.LittleEndian.Uint64(data[off+8:]))
		off += 16
		p.Mean = make([]float32, dim)
		for d := range p.Mean {
			p.Mean[d] = math.Float32frombits(binary.LittleEndian.Uint32(data[off:]))
			off += 4
		}
		if p.Count < 0 {
			return bad("negative count")
		}
	}
	return s, nil
}
