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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
)

func vecField(id int64, name string, dt schemapb.DataType, dim string) *schemapb.FieldSchema {
	f := &schemapb.FieldSchema{FieldID: id, Name: name, DataType: dt}
	if dim != "" {
		f.TypeParams = []*commonpb.KeyValuePair{{Key: "dim", Value: dim}}
	}
	return f
}

func TestResolveField(t *testing.T) {
	pk := &schemapb.FieldSchema{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true}
	one := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{pk, vecField(101, "emb", schemapb.DataType_FloatVector, "8")}}

	f, dim, err := ResolveField(one, "")
	require.NoError(t, err)
	assert.Equal(t, int64(101), f.GetFieldID())
	assert.Equal(t, 8, dim)

	f, _, err = ResolveField(one, "emb")
	require.NoError(t, err)
	assert.Equal(t, "emb", f.GetName())

	_, _, err = ResolveField(one, "missing")
	assert.Error(t, err)
	_, _, err = ResolveField(one, "id")
	assert.Error(t, err)

	two := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		pk, vecField(101, "a", schemapb.DataType_FloatVector, "8"), vecField(102, "b", schemapb.DataType_FloatVector, "4"),
	}}
	_, _, err = ResolveField(two, "")
	assert.Error(t, err)
	f, dim, err = ResolveField(two, "b")
	require.NoError(t, err)
	assert.Equal(t, 4, dim)
	assert.Equal(t, int64(102), f.GetFieldID())

	binary := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{pk, vecField(101, "bin", schemapb.DataType_BinaryVector, "64")}}
	_, _, err = ResolveField(binary, "")
	assert.Error(t, err)
	_, _, err = ResolveField(binary, "bin")
	assert.Error(t, err)

	noDim := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{pk, vecField(101, "emb", schemapb.DataType_FloatVector, "")}}
	_, _, err = ResolveField(noDim, "")
	assert.Error(t, err)
	zeroDim := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{pk, vecField(101, "emb", schemapb.DataType_FloatVector, "0")}}
	_, _, err = ResolveField(zeroDim, "")
	assert.Error(t, err)
}

func TestMetricFor(t *testing.T) {
	for in, want := range map[string]Metric{"": MetricL2, "l2": MetricL2, "COSINE": MetricCosine, " ip ": MetricIP} {
		m, err := MetricFor(in)
		require.NoError(t, err, in)
		assert.Equal(t, want, m, in)
	}
	_, err := MetricFor("HAMMING")
	assert.Error(t, err)
}

func TestValidateCollection(t *testing.T) {
	schema := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "id", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		vecField(101, "emb", schemapb.DataType_FloatVector, "8"),
	}}
	assert.NoError(t, ValidateCollection(schema, nil))
	assert.NoError(t, ValidateCollection(schema, map[string]string{PropEnabled: "false", PropLevels: "bad"}))
	assert.NoError(t, ValidateCollection(schema, map[string]string{PropEnabled: "true", PropLevels: "4,2"}))
	assert.Error(t, ValidateCollection(schema, map[string]string{PropEnabled: "true"}))
	assert.Error(t, ValidateCollection(schema, map[string]string{PropEnabled: "true", PropLevels: "4", PropField: "nope"}))
	assert.Error(t, ValidateCollection(schema, map[string]string{PropEnabled: "yes please", PropLevels: "4"}))
}

func TestValidateChange(t *testing.T) {
	two := &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		vecField(101, "a", schemapb.DataType_FloatVector, "8"),
		vecField(102, "b", schemapb.DataType_FloatVector, "8"),
	}}
	assert.True(t, IsProperty(PropLevels))
	assert.False(t, IsProperty("collection.ttl.seconds"))

	// Alters that do not touch topic clustering are not checked, even when
	// the stored settings are invalid.
	broken := map[string]string{PropEnabled: "true"}
	assert.NoError(t, ValidateChange(two, broken, map[string]string{"collection.ttl.seconds": "10"}, nil))
	assert.NoError(t, ValidateChange(two, broken, nil, []string{"mmap.enabled"}))

	// Turning it on with two vector fields needs the field.
	assert.Error(t, ValidateChange(two, nil, map[string]string{PropEnabled: "true", PropLevels: "4"}, nil))
	ok := map[string]string{PropEnabled: "true", PropLevels: "4", PropField: "b"}
	assert.NoError(t, ValidateChange(two, nil, ok, nil))

	// Changing the levels keeps the stored field.
	assert.NoError(t, ValidateChange(two, ok, map[string]string{PropLevels: "8,4"}, nil))
	assert.Error(t, ValidateChange(two, ok, map[string]string{PropLevels: "1"}, nil))

	// Deleting the field while it is on is refused; deleting enabled is fine.
	assert.Error(t, ValidateChange(two, ok, nil, []string{PropField}))
	assert.NoError(t, ValidateChange(two, ok, nil, []string{PropEnabled}))
}
