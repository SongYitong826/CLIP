#pragma once
#include <memory>
#include <faiss/Index.h> 
#include <faiss/MetricType.h>
#include <vector>

// ivf没按照顺序排序，并保存距离

namespace vlsm {
// 暂时不用 SQ 先看看效果
class Buffer {
public:
    Buffer(int d, int capacity, faiss::MetricType metric = faiss::METRIC_L2);
    bool add(const float* vec, int64_t vec_id);          // 追加到缓冲区, 单向量插入
    void search(const float* q, int k,
                float* distances, int64_t* labels) const;
    bool full() const { return count_ == capacity_; }
    int  size() const { return count_; }
    void reset();                        // 清空
    void build_ivf();                    // 把缓冲区建成 IVF 块
    faiss::Index* ivf_segment() const;     // 返回已建好的块
    
private:
    int d_, capacity_, count_;
    faiss::MetricType faiss_metric_;    // 距离度量
    // std::unique_ptr<faiss::IndexScalarQuantizer> sq_;
    std::unique_ptr<faiss::Index> ivf_;  // 建块后持有
    std::vector<float> data_;
    std::vector<int64_t> ids_;          // data_在全局的实际id
};

}  // namespace vlsm