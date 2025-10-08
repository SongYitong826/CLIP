#include "buffer.h"
#include "utils/utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/utils/distances.h>
#include <algorithm>
#include <limits>

namespace vlsm {

Buffer::Buffer(int d, int capacity, faiss::MetricType metric)
    : d_(d), capacity_(capacity), count_(0),
      data_(d * capacity), ids_(capacity), faiss_metric_(metric){ 
    }

bool Buffer::add(const float* vec, int64_t vec_id) {
    if (count_ == capacity_) return false;
    std::memcpy(data_.data() + count_ * d_, vec, sizeof(float) * d_);
    ids_[count_] = vec_id;
    count_++;
    return true;
}

void Buffer::search(const float* q, int k,float* distances, int64_t* labels) const 
{
    if (count_ == 0 || k <= 0) return;
    k = std::min(k, int(count_));

    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    std::vector<float>       simi(k, HUGE_VALF);
    std::vector<faiss::idx_t> idxi(k, -1);
    faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
    
    float cur_maxDist = simi[0];
    for (int64_t i = 0; i < count_; ++i) {
        const float* xi = data_.data() + i * d_;
        float exact = 0.f;
        switch (faiss_metric_) {
        case faiss::METRIC_L2:
            exact = faiss::fvec_L2sqr(q, xi, d_);
            break;
        case faiss::METRIC_INNER_PRODUCT:
            exact = -faiss::fvec_inner_product(q, xi, d_); // 内积越大越近，取负
            break;
        default:
            throw std::runtime_error("unsupported metric");
        }

        if (exact < cur_maxDist){ 
            faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids_[i]); 
            cur_maxDist = simi[0]; 
        } 
    }

    faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
    std::memcpy(distances, simi.data(), k * sizeof(float));
    std::memcpy(labels, idxi.data(), k * sizeof(faiss::idx_t));

    // /* 堆中即为 Top-k，取出并写回（由小到大） */
    // std::vector<DistanceNode> answer;
    // answer.reserve(k);
    // while (!candidate_set.empty()) { 
    //     answer.push_back(candidate_set.top()); 
    //     candidate_set.pop(); 
    // }
    // std::reverse(answer.begin(), answer.end()); // 最大堆逆序后即为升序

    // for (int i = 0; i < int(answer.size()); ++i) {
    //     distances[i] = answer[i].first;
    //     labels[i]    = ids_[answer[i].second]; // 改成全局编号写出
    // }
}


void Buffer::reset() {
    count_ = 0;
    data_.clear(); // 把 data 的尺寸置为 0，但 capacity 不变
    ids_.clear();
}

}  // namespace vlsm