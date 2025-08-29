#pragma once
#include <faiss/IndexScalarQuantizer.h>
#include <vector>

namespace vlsm {

class Buffer {
public:
    explicit Buffer(int d, int capacity);
    void add(const float* vec);          // 追加到缓冲区
    void search(const float* q, int k,
                float* distances, int64_t* labels) const;
    bool full() const { return count_ == capacity_; }
    int  size() const { return count_; }
    void reset();                        // 清空
    void build_ivf();                    // 把缓冲区建成 IVFFastScan 块
    faiss::Index* ivf_segment() const;     // 返回已建好的块
private:
    int d_, capacity_, count_;
    std::unique_ptr<faiss::IndexScalarQuantizer> sq_;
    std::unique_ptr<faiss::Index> ivf_;  // 建块后持有
    std::vector<float> data_;
};

}  // namespace vlsm