#pragma once
#include <memory>
#include <vector>
#include <faiss/Index.h>

namespace vlsm {

// 合并的基类，不同的merge策略继承
class MergePolicy {
public:
    virtual ~MergePolicy() = default;

    // 判断是否需要合并
    virtual bool should_merge(size_t current_segments) const = 0;

    // 真正合并成上一层新块
    virtual std::unique_ptr<faiss::Index>
    merge_segments(const std::vector<std::unique_ptr<faiss::Index>>& segments,
                 int d) const = 0;
};

}  // namespace vlsm