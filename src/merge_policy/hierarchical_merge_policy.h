#pragma once
#include "merge_policy.h"

namespace vlsm {

class HierarchicalMergePolicy : public MergePolicy {
public:
    /**
     * @param max_segments     触发合并的 segment 数量
     * @param branching_factor 每一层再聚类后的中心数量（上一层中心数 / branching_factor）
     */
    explicit HierarchicalMergePolicy(int max_segments = 4,
                                     int branching_factor = 4)
        : max_segments_(max_segments),
          branching_factor_(branching_factor) {}

    bool should_merge(size_t current_segments) const override;

    std::unique_ptr<faiss::Index>
    merge_segments(const std::vector<std::unique_ptr<faiss::Index>>& segments,
                   int d) const override;

private:
    int max_segments_;
    int branching_factor_;
};

}  // namespace vlsm