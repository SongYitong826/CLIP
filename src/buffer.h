#pragma once
#include <memory>
#include <faiss/Index.h> 
#include <faiss/MetricType.h>
#include <faiss/IndexIVFFlat.h>
#include <vector>


namespace vlsm {
class Buffer {
    public:
        int d, capacity, count;
        faiss::MetricType faiss_metric;    // Distance metric
        // std::unique_ptr<faiss::IndexScalarQuantizer> sq_;
        std::vector<float> data;
        std::vector<faiss::idx_t> map_ids;          // global IDs of data_

        Buffer(int d, int capacity, 
                faiss::MetricType metric = faiss::METRIC_L2);
        bool add(const float* vec, faiss::idx_t vec_id);          // Append to buffer, single vector insertion
        void search(const float* q, int k, float* distances, 
                    faiss::idx_t* labels, faiss::IndexIVFStats* stats = nullptr) const;
        bool full() const { return count == capacity; }
        int  size() const { return count; }
        void reset();                        // Clear

};

}  // namespace vlsm