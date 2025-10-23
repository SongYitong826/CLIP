#pragma once
#include <queue>
#include <vector>
#include <utility>
#include <algorithm>
#include <chrono>
#include <faiss/utils/distances.h>
#include "index_hierarchy_ivfflat.h"
#include <mutex>

namespace vlsm {
namespace utils {

using DistanceNode = std::pair<float, IVFNode*>;
using DistanceNonLeafNode = std::pair<float, IVFNonLeafNode*>;
using DistanceLeafNode = std::pair<float, IVFLeafNode*>;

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

// 最大堆（pop出distance最大的）
using MaxDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MaxHeap>;

//最小堆（pop出distance最小的）
using MinDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MinHeap>;


/*================  计算 recall@k  =================*/
inline float recall_at_k(const int32_t* gt, const int64_t* labels, int k) {
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        int64_t want = gt[i];
        for (int j = 0; j < k; ++j) if (labels[j] == want) { ++hit; break; }
    }
    return float(hit) / k;
}

/*================  计算 recall@k  =================*/
inline float recall_at_k_debug(const int32_t* gt, const int64_t* labels, int k) {
    int hit = 0;
    printf("GT      : ");
    for (int i = 0; i < k; ++i) printf("%d, ", gt[i]);
    printf("\nLabels  : ");
    for (int i = 0; i < k; ++i) printf("%lld, ", (long long)labels[i]);
    printf("\n");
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

// 写单个标量
template <typename T>
inline void _write(FILE* f, const T* val) {
    if (std::fwrite(val, sizeof(T), 1, f) != 1) {
        throw std::runtime_error("vlsm::utils::_write() failed");
    }
}

// 写数组
template <typename T>
inline void _write(FILE* f, const T* data, size_t n) {
    if (n == 0) return;
    if (std::fwrite(data, sizeof(T), n, f) != n) {
        throw std::runtime_error("vlsm::utils::_write() failed");
    }
}

template <typename T>
inline void _read(FILE* f, T* val) {
    if (std::fread(val, sizeof(T), 1, f) != 1) {
        throw std::runtime_error("vlsm::utils::_read() failed");
    }
}

template <typename T>
inline void _read(FILE* f, T* data, size_t n) {
    if (n == 0) return;
    if (std::fread(data, sizeof(T), n, f) != n) {
        throw std::runtime_error("vlsm::utils::_read() failed");
    }
}

inline float cos_theta(const float* c,
                       const float* q,
                       const float* v,
                       int d){
    
    std::vector<float> cq(d), cv(d);
    faiss::fvec_sub(d, q, c, cq.data());
    faiss::fvec_sub(d, v, c, cv.data());

    float norm_cq = faiss::fvec_norm_L2sqr(cq.data(), d);
    float norm_cv = faiss::fvec_norm_L2sqr(cv.data(), d);
    constexpr float eps = 1e-8f;
    if (norm_cq < eps || norm_cv < eps || std::abs(norm_cq - norm_cv) < eps) {
        return 0.f;
    }
    // if (norm_cq < eps || norm_cv < eps) {
    //     return 0.f;
    // }
    return faiss::fvec_inner_product(cq.data(), cv.data(), d) / std::sqrt(norm_cq * norm_cv);
}

inline float cos_theta_with_cq(const float* c,
                               const float* q,
                               const float* v,
                               int d, const float* cq)
{

    std::vector<float> cv(d);
    faiss::fvec_sub(d, v, c, cv.data());

    float norm_cq = faiss::fvec_norm_L2sqr(cq, d);
    float norm_cv = faiss::fvec_norm_L2sqr(cv.data(), d);
    constexpr float eps = 1e-8f;
    if (norm_cq < eps || norm_cv < eps || std::abs(norm_cq - norm_cv) < eps) {
        return 0.f;
    }
    // if (norm_cq < eps || norm_cv < eps) {
    //     return 0.f;
    // }
    return faiss::fvec_inner_product(cq, cv.data(), d) / std::sqrt(norm_cq * norm_cv);
}

// // 线程安全的先进先出队列
// template <typename T>
// class FIFOQueue {
// private:
//     std::queue<T> queue;
//     mutable std::mutex mtx;

// public:
//     // 添加元素到队列尾部
//     void enqueue(const T& item) {
//         std::lock_guard<std::mutex> lock(mtx);
//         queue.push(item);
//     }

//     // 从队列头部移除元素
//     bool dequeue(T& item) {
//         std::lock_guard<std::mutex> lock(mtx);
//         if (queue.empty()) {
//             return false;
//         }
//         item = queue.front();
//         queue.pop();
//         return true;
//     }

//     // 检查队列是否为空
//     bool empty() const {
//         std::lock_guard<std::mutex> lock(mtx);
//         return queue.empty();
//     }

//     // 获取队列的大小
//     size_t size() const {
//         std::lock_guard<std::mutex> lock(mtx);
//         return queue.size();
//     }
// };

} // namespace utils
} // namespace vlsm