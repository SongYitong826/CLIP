#include "hierarchical_merge_policy.h"
#include <faiss/IndexIVFFastScan.h>
#include <faiss/IndexFlat.h>
#include <faiss/Clustering.h>
#include <vector>

namespace vlsm {

bool HierarchicalMergePolicy::should_merge(size_t current_segments) const {
    return current_segments >= static_cast<size_t>(max_segments_);
}

std::unique_ptr<faiss::Index>
HierarchicalMergePolicy::merge_segments(
        const std::vector<std::unique_ptr<faiss::Index>>& segments,
        int d) const {
    // TODO
    return nullptr;
}

}  // namespace vlsm