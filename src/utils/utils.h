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

#include "index_hivf_clip.h"

namespace vlsm {
namespace utils {

using DistanceNode = std::pair<float, IVFNode*>;
using DistanceNodeWithLB = std::tuple<float, IVFNode*, float>;
using DistanceNonLeafNode = std::pair<float, IVFNonLeafNode*>;
using DistanceLeafNode = std::pair<float, IVFLeafNode*>;
using DistanceNodeWithLBAndIndex = std::tuple<float, IVFNode*, float, size_t>;

/* ----------  Max-heap comparators ---------- */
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

/* ----------  Min-heap comparators ---------- */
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

// Max-heap (pops the node with the largest distance)
using MaxDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MaxHeap>;
using MaxDistanceHeapWithLB = std::priority_queue<DistanceNodeWithLB,
                                            std::vector<DistanceNodeWithLB>,
                                            MaxHeapWithLB>;         
using MaxDistanceHeapWithLBAndIndex = std::priority_queue<DistanceNodeWithLBAndIndex,
                                            std::vector<DistanceNodeWithLBAndIndex>,
                                            MaxHeapWithLBAndIndex>;     

// Min-heap (pops the node with the smallest distance)
using MinDistanceHeap = std::priority_queue<DistanceNode,
                                            std::vector<DistanceNode>,
                                            MinHeap>;
using MinDistanceHeapWithLB = std::priority_queue<DistanceNodeWithLB,
                                            std::vector<DistanceNodeWithLB>,
                                            MinHeapWithLB>;
using MinDistanceHeapWithLBAndIndex = std::priority_queue<DistanceNodeWithLBAndIndex,
                                            std::vector<DistanceNodeWithLBAndIndex>,
                                            MinHeapWithLBAndIndex>;


/*================  Calculate recall@k  =================*/
inline float recall_at_k(const int32_t* gt, const int64_t* labels, int k) {
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        int64_t want = gt[i];
        for (int j = 0; j < k; ++j) if (labels[j] == want) { ++hit; break; }
    }
    return float(hit) / k;
}

/*================  Calculate recall@k (debug)  =================*/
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

/*================  Timer helper (milliseconds) =================*/
using clock_t = std::chrono::steady_clock;
inline double ms_elapsed(clock_t::time_point s, clock_t::time_point e) {
    return std::chrono::duration<double, std::milli>(e - s).count();
}

// Write a single scalar
template <typename T>
inline void _write(FILE* f, const T* val) {
    if (std::fwrite(val, sizeof(T), 1, f) != 1) {
        throw std::runtime_error("vlsm::utils::_write() failed");
    }
}

// Write an array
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
    if (norm_cq < eps || norm_cv < eps) {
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
    if (norm_cq < eps || norm_cv < eps) {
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
        const bool prefix_match = fname.starts_with(prefix);
#else
        const bool prefix_match = fname.rfind(prefix, 0) == 0;   // Match from index 0
#endif
        if (!prefix_match) continue;
        if (entry.path().extension() != ".bin") continue;
        return entry.path().string();  // Return full path
    }
    return std::nullopt;
}

inline std::string extract_index_prefix(const std::string& s) {
    auto start = s.find("IVFCLIP_");
    if (start == std::string::npos) return "";               // Prefix not found

    auto end = s.find("_nlist", start);                          // Find "_nlist" starting from start
    if (end == std::string::npos) return "";                 // "_nlist" not found

    return s.substr(start, end - start + 6);                     // Includes "IVFCLIP_" up to "_nlist"
}

} // namespace utils
} // namespace vlsm