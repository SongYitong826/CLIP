#include "index_vlsm.h"
#include "level.h"
#include "merge_policy/hierarchical_merge_policy.h"

namespace vlsm {

// 默认策略实例（可被外部传入替换）
static const HierarchicalMergePolicy kDefaultPolicy(4, 4);

VLSMIndex::VLSMIndex(int d, int buffer_capacity)
    : d_(d), buffer_(d, buffer_capacity) {
    levels_.emplace_back(std::make_unique<Level>(0, &kDefaultPolicy));
}

void VLSMIndex::insert(const std::vector<float>& vec) {
    // TODO
    // buffer_.add(vec.data());
    // if (buffer_.full()) flush();
}

void VLSMIndex::flush() {
    buffer_.build_ivf();
    levels_[0]->add_segment(std::unique_ptr<faiss::Index>(buffer_.ivf_segment()));
    buffer_.reset();
    // 简易合并策略：level 0 块数 ≥ 4 就往上合并
    if (levels_[0]->size() >= 4) {
        auto merged = levels_[0]->merge();
        if (levels_.size() == 1)
            levels_.emplace_back(std::make_unique<Level>(1, &kDefaultPolicy));
        levels_[1]->add_segment(std::move(merged));
    }
}

std::vector<int64_t> VLSMIndex::ann_search(const float* q, int k) const {
    std::vector<float> dist(k);
    std::vector<int64_t> ids(k);
    buffer_.search(q, k, dist.data(), ids.data());
    return ids;      // 简化：只查 buffer
}

}  // namespace vlsm