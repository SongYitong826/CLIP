#pragma once
#include <vector>
#include <memory>
#include <faiss/Index.h>
#include "merge_policy/merge_policy.h"

namespace vlsm {

struct Segment {
    std::unique_ptr<faiss::Index> index;
    vector<vector<float>> distances;
    int level;
};

class Level {
public:
    explicit Level(int level, const MergePolicy* policy, int capacity = 3);
    void add_segment(std::unique_ptr<faiss::Index> segment);
    size_t size() const { return count_; }
    bool full() const { return count_ == capacity_;}
    std::unique_ptr<faiss::Index> merge() // 放到最后
    // search 看QPS、recall
    // delete_segments 批量删除
    // reset
private:
    int level_, capacity_, count_;
    faiss::MetricType faiss_metric_;    // 距离度量
    const MergePolicy* policy_;
    std::vector<Segment> segments_;
};

}  // namespace vlsm