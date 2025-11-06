#pragma once
#include <memory>
#include <faiss/Index.h> 
#include <faiss/MetricType.h>
#include <faiss/IndexIVFFlat.h>
#include <vector>


namespace vlsm {
// 暂时不用 SQ 先看看效果
class Buffer {
    public:
        int d, capacity, count;
        faiss::MetricType faiss_metric;    // 距离度量
        // std::unique_ptr<faiss::IndexScalarQuantizer> sq_;
        std::vector<float> data;
        std::vector<faiss::idx_t> map_ids;          // data_在全局的实际id

        Buffer(int d, int capacity, 
                faiss::MetricType metric = faiss::METRIC_L2);
        bool add(const float* vec, faiss::idx_t vec_id);          // 追加到缓冲区, 单向量插入
        void search(const float* q, int k, float* distances, 
                    faiss::idx_t* labels, faiss::IndexIVFStats* stats = nullptr) const;
        bool full() const { return count == capacity; }
        int  size() const { return count; }
        void reset();                        // 清空

};

}  // namespace vlsm