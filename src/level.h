#pragma once
#include <vector>
#include <memory>
#include <faiss/Index.h>
#include "merge_policy/merge_policy.h"

namespace vlsm {

struct Segment {
    std::unique_ptr<faiss::Index> index;
    int level;
};

class Level {
public:
    explicit Level(int level, const MergePolicy* policy, int capacity = 3, faiss::MetricType metric = faiss::METRIC_L2);
    void add_segment(vlsm::Segment&& segment); 
    size_t size() const { return count_; }
    bool full() const { return count_ == capacity_;}
    std::unique_ptr<faiss::Index> merge();
private:
    int level_, capacity_, count_;
    faiss::MetricType faiss_metric_;
    const MergePolicy* policy_;
    std::vector<Segment> segments_;
};

}  // namespace vlsm