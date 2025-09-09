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
    // TODO SQ
    }

bool Buffer::add(const float* vec, int64_t vec_id) {
    if (count_ == capacity_) return false;
    std::memcpy(data_.data() + count_ * d_, vec, sizeof(float) * d_);
    ids_[count_] = vec_id;
    count_++;
    return true;
}

void Buffer::search(const float* q, int k,
                    float* distances, int64_t* labels) const {
    // if (ivf_) {          // 已经落盘，用 ivf 查
    //     ivf_->search(1, q, k, distances, labels);
    // } else {             // 仍在缓冲区，用 SQ 查
    //     sq_->search(1, q, k, distances, labels);
    // }
    if (count_ == 0 || k <= 0) return;
    k = std::min(k, int(count_));

    using namespace vlsm::utils;
    MaxDistanceHeap candidate_set;

    for (int64_t i = 0; i < count_; ++i) {
        const float* xi = data_.data() + i * d_;
        float dis = 0.f;
        switch (faiss_metric_) {
        case faiss::METRIC_L2:
            dis = faiss::fvec_L2sqr(q, xi, d_);
            break;
        case faiss::METRIC_INNER_PRODUCT:
            dis = -faiss::fvec_inner_product(q, xi, d_); // 内积越大越近，取负
            break;
        default:
            throw std::runtime_error("unsupported metric");
        }

        if (candidate_set.size() < k || dis < candidate_set.top().first) {
            candidate_set.emplace(dis, i); // 注意这里写入的是当前buffer里的数据编号
            if (candidate_set.size() > k) candidate_set.pop(); // 保持堆大小=k
        }
    }

    /* 堆中即为 Top-k，取出并写回（由小到大） */
    std::vector<DistanceNode> answer;
    answer.reserve(k);
    while (!candidate_set.empty()) { 
        answer.push_back(candidate_set.top()); 
        candidate_set.pop(); 
    }
    std::reverse(answer.begin(), answer.end()); // 最大堆逆序后即为升序

    for (int i = 0; i < int(answer.size()); ++i) {
        distances[i] = answer[i].first;
        labels[i]    = ids_[answer[i].second]; // 改成全局编号写出
    }
}

void Buffer::build_ivf() {
    
    if (count_ == 0) return;
    
    const int64_t nb = count_;
    const int nlist = static_cast<int>(std::clamp<std::size_t>(
        std::sqrt(nb),
        1, 
        65535));

    /* 1. 把缓冲区数据拷到连续 vector */
    std::vector<float> xb(nb * d_);
    std::memcpy(xb.data(), data_.data(), nb * d_ * sizeof(float));

    /* 2. 创建 coarse quantizer */
    std::unique_ptr<faiss::IndexFlat> coarse;
    if (faiss_metric_ == faiss::METRIC_INNER_PRODUCT)
        coarse = std::make_unique<faiss::IndexFlatIP>(d_);
    else
        coarse = std::make_unique<faiss::IndexFlatL2>(d_);

    /* 3. 创建 IndexIVFFlat */
    auto ivf = new faiss::IndexIVFFlat(coarse.get(), d_, nlist, faiss_metric_);

    /* 4. 训练 + 添加 */
    ivf->train(nb, xb.data());
    ivf->add(nb, xb.data());

    /* 5. 保存 */
    ivf_.reset(ivf);
}


void Buffer::reset() {
    count_ = 0;
    ivf_.reset(); 
    data_.clear(); // 把 data 的尺寸置为 0，但 capacity 不变

}

faiss::Index* Buffer::ivf_segment() const { return ivf_.get(); }

}  // namespace vlsm