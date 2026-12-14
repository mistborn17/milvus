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
	"strings"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// ResolveField returns the vector field a collection clusters and its
// dimension. fieldName is the topic_clustering.field property; when it is
// empty the collection must have exactly one FloatVector field.
func ResolveField(schema *schemapb.CollectionSchema, fieldName string) (*schemapb.FieldSchema, int, error) {
	var field *schemapb.FieldSchema
	if fieldName != "" {
		for _, f := range schema.GetFields() {
			if f.GetName() == fieldName {
				field = f
				break
			}
		}
		if field == nil {
			return nil, 0, merr.WrapErrParameterInvalidMsg("%s names field %q, which the collection does not have", PropField, fieldName)
		}
	} else {
		for _, f := range schema.GetFields() {
			if f.GetDataType() != schemapb.DataType_FloatVector {
				continue
			}
			if field != nil {
				return nil, 0, merr.WrapErrParameterInvalidMsg("the collection has more than one float vector field, so %s is required", PropField)
			}
			field = f
		}
		if field == nil {
			return nil, 0, merr.WrapErrParameterInvalidMsg("topic clustering needs a float vector field, and the collection has none")
		}
	}
	if field.GetDataType() != schemapb.DataType_FloatVector {
		return nil, 0, merr.WrapErrParameterInvalidMsg("topic clustering supports FloatVector fields only, and field %q is %s", field.GetName(), field.GetDataType())
	}
	dim, err := typeutil.GetDim(field)
	if err != nil {
		return nil, 0, err
	}
	if dim <= 0 {
		return nil, 0, merr.WrapErrParameterInvalidMsg("field %q has no dimension", field.GetName())
	}
	return field, int(dim), nil
}

// MetricFor maps the metric type of the field's vector index to the metric
// the topics are built with. A field without an index is clustered with L2.
func MetricFor(indexMetric string) (Metric, error) {
	switch m := Metric(strings.ToUpper(strings.TrimSpace(indexMetric))); m {
	case "":
		return MetricL2, nil
	case MetricL2, MetricCosine, MetricIP:
		return m, nil
	default:
		return "", merr.WrapErrParameterInvalidMsg("topic clustering does not support metric %s", indexMetric)
	}
}

// ValidateCollection checks the topic_clustering.* properties of a
// collection against its schema. It is what the proxy runs when the
// properties are set, so the coordinator never meets a bad configuration.
func ValidateCollection(schema *schemapb.CollectionSchema, props map[string]string) error {
	cfg, err := ParseCollectionProperties(props)
	if err != nil {
		return err
	}
	if !cfg.Enabled {
		return nil
	}
	_, _, err = ResolveField(schema, cfg.FieldName)
	return err
}

// propertyPrefix starts every topic clustering collection property.
const propertyPrefix = "topic_clustering."

// IsProperty reports whether key is a topic clustering collection property.
func IsProperty(key string) bool { return strings.HasPrefix(key, propertyPrefix) }

// ValidateChange checks the properties a collection would have after an
// alter: current with set applied and deleteKeys removed. It checks nothing
// when the alter touches no topic clustering property, so collections that
// predate this feature can still be altered in other ways.
func ValidateChange(schema *schemapb.CollectionSchema, current map[string]string, set map[string]string, deleteKeys []string) error {
	touched := false
	next := make(map[string]string, len(current)+len(set))
	for k, v := range current {
		next[k] = v
	}
	for k, v := range set {
		touched = touched || IsProperty(k)
		next[k] = v
	}
	for _, k := range deleteKeys {
		touched = touched || IsProperty(k)
		delete(next, k)
	}
	if !touched {
		return nil
	}
	return ValidateCollection(schema, next)
}
