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

// Knowhere adapter for the SPFresh engine. Registering the "SPFRESH" index
// type in Knowhere's IndexFactory is all Milvus needs: the Go side learns the
// type and its features through GetIndexFeatures, and index params are checked
// by Knowhere's config validation, so no per-type Go checker is required.
//
// fp16 and bf16 vectors are served through Knowhere's data mock wrapper, which
// converts them to fp32 before they reach this node.

#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "index/vector/spfresh/SpfreshEngine.h"
#include "knowhere/config.h"
#include "knowhere/context.h"
#include "knowhere/dataset.h"
#include "knowhere/feature.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/index/index_node.h"
#include "knowhere/index/index_node_data_mock_wrapper.h"
#include "knowhere/log.h"
#include "knowhere/range_util.h"

namespace knowhere {

namespace spfresh = milvus::index::spfresh;

inline constexpr const char* kSpfreshIndexType = "SPFRESH";

class SpfreshConfig : public BaseConfig {
 public:
    CFG_INT posting_size_limit;
    CFG_INT merge_threshold;
    CFG_INT replica_count;
    CFG_FLOAT rng_factor;
    CFG_INT reassign_range;
    CFG_INT nprobe;

    KNOWHERE_DECLARE_CONFIG(SpfreshConfig) {
        KNOWHERE_CONFIG_DECLARE_FIELD(posting_size_limit)
            .description("a posting longer than this is split in two")
            .set_default(256)
            .for_train()
            .set_range(8, 65536);
        KNOWHERE_CONFIG_DECLARE_FIELD(merge_threshold)
            .description("a posting with fewer live vectors is merged away")
            .set_default(16)
            .for_train()
            .set_range(0, 32768);
        KNOWHERE_CONFIG_DECLARE_FIELD(replica_count)
            .description(
                "postings a vector is written to, boundary replicas included")
            .set_default(4)
            .for_train()
            .set_range(1, 32);
        KNOWHERE_CONFIG_DECLARE_FIELD(rng_factor)
            .description("strictness of the RNG rule for boundary replicas")
            .set_default(1.0f)
            .for_train()
            .set_range(0.5f, 4.0f);
        KNOWHERE_CONFIG_DECLARE_FIELD(reassign_range)
            .description(
                "neighboring postings checked for reassignment after a split")
            .set_default(64)
            .for_train()
            .set_range(0, 4096);
        KNOWHERE_CONFIG_DECLARE_FIELD(nprobe)
            .description("postings probed per query")
            .set_default(32)
            .for_search()
            .for_range_search()
            .set_range(1, 65536);
    }

 protected:
    Status
    CheckAndAdjust(PARAM_TYPE param_type, std::string* const err_msg) override {
        if (param_type == PARAM_TYPE::TRAIN &&
            merge_threshold.value() >= posting_size_limit.value() / 2) {
            return HandleError(
                err_msg,
                "merge_threshold must be below half of posting_size_limit",
                Status::out_of_range_in_json);
        }
        return Status::success;
    }
};

template <typename DataType>
class SpfreshIndexNode : public IndexNode {
 public:
    SpfreshIndexNode(const int32_t version, const Object&)
        : IndexNode(version) {
        // The fp16 and bf16 registrations only use the static members of their
        // instantiation; their data reaches the fp32 node through the mock
        // wrapper.
        static_assert(std::is_same_v<DataType, fp32>,
                      "SpfreshIndexNode only serves fp32");
    }

    Status
    Train(const DataSetPtr dataset,
          std::shared_ptr<Config> cfg,
          bool) override {
        const auto& s_cfg = static_cast<const SpfreshConfig&>(*cfg);
        auto metric = spfresh::ParseMetric(s_cfg.metric_type.value());
        if (!metric.has_value()) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH does not support metric type "
                                << s_cfg.metric_type.value();
            return Status::invalid_metric_type;
        }
        spfresh::Params params;
        params.dim = dataset->GetDim();
        params.metric = metric.value();
        params.posting_size_limit =
            static_cast<uint32_t>(s_cfg.posting_size_limit.value());
        params.merge_threshold =
            static_cast<uint32_t>(s_cfg.merge_threshold.value());
        params.replica_count =
            static_cast<uint32_t>(s_cfg.replica_count.value());
        params.rng_factor = s_cfg.rng_factor.value();
        params.reassign_range =
            static_cast<uint32_t>(s_cfg.reassign_range.value());
        if (s_cfg.num_build_thread.has_value() &&
            s_cfg.num_build_thread.value() > 0) {
            params.build_threads =
                static_cast<uint32_t>(s_cfg.num_build_thread.value());
        }
        try {
            auto engine = std::make_unique<spfresh::SpfreshIndex>(params);
            engine->Train(static_cast<const float*>(dataset->GetTensor()),
                          dataset->GetRows());
            engine_ = std::move(engine);
        } catch (const std::invalid_argument& e) {
            LOG_KNOWHERE_ERROR_ << "invalid SPFRESH params: " << e.what();
            return Status::invalid_args;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH train failed: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    }

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config>, bool) override {
        if (!engine_) {
            return Status::index_not_trained;
        }
        try {
            engine_->Add(static_cast<const float*>(dataset->GetTensor()),
                         dataset->GetRows());
            // Let splits and reassignments settle so a serialized index has
            // bounded postings.
            engine_->WaitForRebuild();
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH add failed: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    }

    expected<DataSetPtr>
    Search(const DataSetPtr dataset,
           std::unique_ptr<Config> cfg,
           const BitsetView& bitset,
           milvus::OpContext* op_context) const override {
        if (!engine_) {
            return expected<DataSetPtr>::Err(Status::empty_index,
                                             "index not loaded");
        }
        const auto& s_cfg = static_cast<const SpfreshConfig&>(*cfg);
        const auto k = static_cast<int64_t>(s_cfg.k.value());
        const auto nprobe = static_cast<int64_t>(s_cfg.nprobe.value());
        const auto nq = dataset->GetRows();
        const auto dim = dataset->GetDim();
        const auto* queries = static_cast<const float*>(dataset->GetTensor());

        auto ids = std::make_unique<int64_t[]>(nq * k);
        auto distances = std::make_unique<float[]>(nq * k);
        spfresh::IdFilter filter = [&bitset](int64_t id) {
            return bitset.test(id);
        };
        const spfresh::IdFilter* filter_ptr =
            bitset.empty() ? nullptr : &filter;
        try {
            for (int64_t q = 0; q < nq; ++q) {
                checkCancellation(op_context);
                engine_->Search(queries + q * dim,
                                k,
                                nprobe,
                                filter_ptr,
                                ids.get() + q * k,
                                distances.get() + q * k);
            }
        } catch (const folly::FutureCancellation& e) {
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "SPFRESH search failed: " << e.what();
            return expected<DataSetPtr>::Err(Status::internal_error, e.what());
        }
        auto res = GenResultDataSet(nq, k, ids.release(), distances.release());
        MapSearchResultIdsToOutIds(res);
        return res;
    }

    expected<DataSetPtr>
    RangeSearch(const DataSetPtr dataset,
                std::unique_ptr<Config> cfg,
                const BitsetView& bitset,
                milvus::OpContext* op_context) const override {
        if (!engine_) {
            return expected<DataSetPtr>::Err(Status::empty_index,
                                             "index not loaded");
        }
        const auto& s_cfg = static_cast<const SpfreshConfig&>(*cfg);
        const auto nprobe = static_cast<int64_t>(s_cfg.nprobe.value());
        const auto nq = dataset->GetRows();
        const auto dim = dataset->GetDim();
        const auto* queries = static_cast<const float*>(dataset->GetTensor());
        const float radius = s_cfg.radius.value();
        const float range_filter = s_cfg.range_filter.value();
        const bool is_ip = spfresh::LargerIsCloser(engine_->GetParams().metric);
        std::optional<float> second_bound;
        if (range_filter != defaultRangeFilter) {
            second_bound = range_filter;
        }

        std::vector<std::vector<int64_t>> result_ids(nq);
        std::vector<std::vector<float>> result_distances(nq);
        spfresh::IdFilter filter = [&bitset](int64_t id) {
            return bitset.test(id);
        };
        const spfresh::IdFilter* filter_ptr =
            bitset.empty() ? nullptr : &filter;
        RangeSearchResult range_result;
        try {
            for (int64_t q = 0; q < nq; ++q) {
                checkCancellation(op_context);
                auto hits = engine_->RangeSearch(queries + q * dim,
                                                 radius,
                                                 second_bound,
                                                 nprobe,
                                                 filter_ptr);
                result_ids[q].reserve(hits.size());
                result_distances[q].reserve(hits.size());
                for (const auto& hit : hits) {
                    result_ids[q].push_back(hit.id);
                    result_distances[q].push_back(hit.distance);
                }
            }
            range_result = GetRangeSearchResult(
                result_distances, result_ids, is_ip, nq, radius, range_filter);
        } catch (const folly::FutureCancellation& e) {
            return expected<DataSetPtr>::Err(Status::cancelled, e.what());
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "SPFRESH range search failed: "
                                  << e.what();
            return expected<DataSetPtr>::Err(Status::internal_error, e.what());
        }
        auto res = GenResultDataSet(nq, std::move(range_result));
        MapSearchResultIdsToOutIds(res);
        return res;
    }

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset,
                   milvus::OpContext*) const override {
        if (dataset == nullptr) {
            return expected<DataSetPtr>::Err(Status::invalid_args,
                                             "GetVectorByIds dataset is null");
        }
        if (!engine_) {
            return expected<DataSetPtr>::Err(Status::empty_index,
                                             "index not loaded");
        }
        const auto dim = Dim();
        std::vector<int64_t> in_ids;
        auto status =
            this->CompactOutToIn(dataset->GetIds(), dataset->GetRows(), in_ids);
        if (status != Status::success) {
            return expected<DataSetPtr>::Err(
                status, "GetVectorByIds failed to map ids");
        }
        const auto rows = static_cast<int64_t>(in_ids.size());
        if (rows == 0) {
            return GenResultDataSet(0, dim, nullptr);
        }
        auto data = std::make_unique<float[]>(rows * dim);
        try {
            for (int64_t i = 0; i < rows; ++i) {
                engine_->GetVector(in_ids[i], data.get() + i * dim);
            }
        } catch (const std::exception& e) {
            return expected<DataSetPtr>::Err(Status::invalid_args, e.what());
        }
        return GenResultDataSet(rows, dim, data.release());
    }

    static bool
    StaticHasRawData(const BaseConfig&, const IndexVersion&) {
        return true;
    }

    bool
    HasRawData(const std::string&) const override {
        return true;
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config>) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented,
                                         "GetIndexMeta not implemented");
    }

    Status
    Serialize(BinarySet& binset) const override {
        if (!engine_) {
            LOG_KNOWHERE_ERROR_ << "can not serialize an empty SPFRESH index";
            return Status::empty_index;
        }
        try {
            auto bytes = engine_->Serialize();
            std::shared_ptr<uint8_t[]> data(new uint8_t[bytes.size()]);
            std::memcpy(data.get(), bytes.data(), bytes.size());
            binset.Append(Type(), data, static_cast<int64_t>(bytes.size()));
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH serialize failed: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config>) override {
        auto binary = binset.GetByName(Type());
        if (binary == nullptr) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH binary not found in binary set";
            return Status::invalid_binary_set;
        }
        return Load(binary->data.get(), static_cast<size_t>(binary->size));
    }

    Status
    DeserializeFromFile(const std::string& filename,
                        std::shared_ptr<Config>) override {
        std::ifstream in(filename, std::ios::binary | std::ios::ate);
        if (!in) {
            LOG_KNOWHERE_ERROR_ << "can not open SPFRESH index file "
                                << filename;
            return Status::disk_file_error;
        }
        const auto size = static_cast<size_t>(in.tellg());
        std::vector<uint8_t> bytes(size);
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(size))) {
            LOG_KNOWHERE_ERROR_ << "can not read SPFRESH index file "
                                << filename;
            return Status::disk_file_error;
        }
        return Load(bytes.data(), bytes.size());
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        return std::make_unique<SpfreshConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        return engine_ ? engine_->Dim() : 0;
    }

    int64_t
    Size() const override {
        return engine_ ? engine_->MemoryBytes() : 0;
    }

    int64_t
    Count() const override {
        return engine_ ? engine_->Count() : 0;
    }

    std::string
    Type() const override {
        return kSpfreshIndexType;
    }

 private:
    Status
    Load(const uint8_t* data, size_t size) {
        spfresh::Params runtime;
        runtime.rebuild_threads = 1;
        try {
            engine_ = spfresh::SpfreshIndex::Deserialize(data, size, runtime);
        } catch (const spfresh::SpfreshError& e) {
            LOG_KNOWHERE_ERROR_ << "invalid SPFRESH binary: " << e.what();
            return Status::invalid_binary_set;
        } catch (const std::exception& e) {
            LOG_KNOWHERE_ERROR_ << "SPFRESH load failed: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    }

    std::unique_ptr<spfresh::SpfreshIndex> engine_;
};

KNOWHERE_MOCK_REGISTER_DENSE_FLOAT_ALL_GLOBAL(SPFRESH,
                                              SpfreshIndexNode,
                                              knowhere::feature::NONE);

}  // namespace knowhere
