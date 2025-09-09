#pragma once
#include <queue>
#include <vector>
#include <utility>
#include <algorithm>
#include <chrono>

namespace vlsm {
namespace utils {

using DistanceNode = std::pair<float, int64_t>;

/* ----------  最大堆的比较器 ---------- */
struct MaxHeap {
    bool operator()(const DistanceNode& a, const DistanceNode& b) const {
        return a.first < b.first; 
    }
};

/* ----------  最小堆的比较器 ---------- */
struct MinHeap {
    bool operator()(const DistanceNode& a, const DistanceNode& b) const {
        return a.first > b.first;
    }
};

/*================  计算 recall@k  =================*/
inline float recall_at_k(const int32_t* gt, const int64_t* labels, int k) {
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        int64_t want = gt[i];
        for (int j = 0; j < k; ++j) if (labels[j] == want) { ++hit; break; }
    }
    return float(hit) / k;
}

/*================  计时助手（毫秒） =================*/
using clock_t = std::chrono::steady_clock;
inline double ms_elapsed(clock_t::time_point s, clock_t::time_point e) {
    return std::chrono::duration<double, std::milli>(e - s).count();
}

// 最大堆（pop出distance最大的）
using MaxDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MaxHeap>;

//最小堆（pop出distance最小的）
using MinDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MinHeap>;

} // namespace utils
} // namespace vlsm