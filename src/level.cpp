#include "level.h"
#include "merge_policy/hierarchical_merge_policy.h"
#include "merge_policy/merge_policy.h"
#include <faiss/IndexIVFFastScan.h>
#include <faiss/IndexFlat.h>

namespace vlsm {

// 默认策略实例（可被外部传入替换）
static const HierarchicalMergePolicy kDefaultPolicy(4, 4);

Level::Level(int level, const MergePolicy* policy, int capacity, faiss::MetricType metric)
    : level_(level), 
      policy_(policy ? policy : &kDefaultPolicy), 
      capacity_(capacity), 
      faiss_metric_(metric), 
      count_(0)
    {
        segments_ = std::vector<vlsm::Segment>(capacity);
    }

void Level::add_segment(vlsm::Segment&& segment) {
    segments_.push_back(std::move(segment));
}

std::unique_ptr<faiss::Index> Level::merge() {
    if (!policy_->should_merge(segments_.size())) {
        return nullptr;   // 不满足合并条件
    }

    // 把 segments 中的 index 收集到 vector<Index*>
    std::vector<std::unique_ptr<faiss::Index>> tmp;
    tmp.reserve(segments_.size());
    for (auto& seg : segments_) {
        tmp.emplace_back(std::move(seg.index));
    }
    segments_.clear();   // 清空本层

    // 用策略合并
    int d = (tmp.empty() ? 0 : tmp[0]->d);
    return policy_->merge_segments(tmp, d);
}

}  // namespace vlsm