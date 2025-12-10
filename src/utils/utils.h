#pragma once
#include <queue>
#include <vector>
#include <utility>
#include <algorithm>
#include <chrono>
#include <faiss/utils/distances.h>
#include <mutex>
#include <filesystem>
#include <optional>
#include <string>

#include "index_hierarchy_ivfflat.h"

namespace vlsm {
namespace utils {

using DistanceNode = std::pair<float, IVFNode*>;
using DistanceNodeWithLB = std::tuple<float, IVFNode*, float>;
using DistanceNonLeafNode = std::pair<float, IVFNonLeafNode*>;
using DistanceLeafNode = std::pair<float, IVFLeafNode*>;
using DistanceNodeWithLBAndIndex = std::tuple<float, IVFNode*, float, size_t>;

/* ----------  最大堆的比较器 ---------- */
struct MaxHeap {
    bool operator()(const DistanceNode& a, const DistanceNode& b) const {
        return a.first < b.first; 
    }
};

struct MaxHeapWithLB {
    bool operator()(const DistanceNodeWithLB& a, const DistanceNodeWithLB& b) const {
        return std::get<0>(a) < std::get<0>(b); 
    }
};

struct MaxHeapWithLBAndIndex {
    bool operator()(const DistanceNodeWithLBAndIndex& a, const DistanceNodeWithLBAndIndex& b) const {
        return std::get<0>(a) < std::get<0>(b); 
    }
};

/* ----------  最小堆的比较器 ---------- */
struct MinHeap {
    bool operator()(const DistanceNode& a, const DistanceNode& b) const {
        return a.first > b.first;
    }
};

struct MinHeapWithLB {
    bool operator()(const DistanceNodeWithLB& a, const DistanceNodeWithLB& b) const {
        return std::get<0>(a) > std::get<0>(b); 
    }
};

struct MinHeapWithLBAndIndex {
    bool operator()(const DistanceNodeWithLBAndIndex& a, const DistanceNodeWithLBAndIndex& b) const {
        return std::get<0>(a) > std::get<0>(b); 
    }
};

// 最大堆（pop出distance最大的）
using MaxDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MaxHeap>;
using MaxDistanceHeapWithLB = std::priority_queue<DistanceNodeWithLB,
                                            std::vector<DistanceNodeWithLB>,
                                            MaxHeapWithLB>;         
using MaxDistanceHeapWithLBAndIndex = std::priority_queue<DistanceNodeWithLBAndIndex,
                                            std::vector<DistanceNodeWithLBAndIndex>,
                                            MaxHeapWithLBAndIndex>;     

//最小堆（pop出distance最小的）
using MinDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MinHeap>;
using MinDistanceHeapWithLB = std::priority_queue<DistanceNodeWithLB,
                                            std::vector<DistanceNodeWithLB>,
                                            MinHeapWithLB>;
using MinDistanceHeapWithLBAndIndex = std::priority_queue<DistanceNodeWithLBAndIndex,
                                            std::vector<DistanceNodeWithLBAndIndex>,
                                            MinHeapWithLBAndIndex>;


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

inline std::optional<std::string>
find_index_by_prefix(const std::string& folder, const std::string& prefix){
    
    namespace fs = std::filesystem;
    if (!fs::exists(folder) || !fs::is_directory(folder))
        return std::nullopt;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file()) continue;

        const std::string fname = entry.path().filename().string();

#if __cpp_lib_string_starts_ends_with >= 201711L
        if (fname.starts_with(prefix))
#else
        if (fname.rfind(prefix, 0) == 0)   // 从 0 开始匹配
#endif
        {
            return entry.path().string();  // 返回完整路径
        }
    }
    return std::nullopt;
}

inline std::string extract_index_prefix(const std::string& s) {
    auto start = s.find("IVFFlatSorted_");
    if (start == std::string::npos) return "";               // 找不到前缀

    auto end = s.find("_nlist", start);                          // 从 start 开始找 "_N"
    if (end == std::string::npos) return "";                 // 找不到 "_N"

    return s.substr(start, end - start + 6);                     // 包含 "IVFFlatSorted_" 到 "_nlist"
}

} // namespace utils
} // namespace vlsm