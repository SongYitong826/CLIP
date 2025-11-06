#include "buffer.h"
#include "utils/utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/utils/distances.h>
#include <algorithm>
#include <limits>

namespace vlsm {

Buffer::Buffer(int d, int capacity, faiss::MetricType metric)
    : d(d), capacity(capacity), count(0),
      data(d * capacity), map_ids(capacity), faiss_metric(metric){ 
    }

bool Buffer::add(const float* vec, faiss::idx_t vec_id) {
    if (count == capacity) return false;
    std::memcpy(data.data() + count * d, vec, sizeof(float) * d);
    map_ids[count] = vec_id;
    count++;
    return true;
}

void Buffer::search(const float* q, int k, float* distances, 
                    faiss::idx_t* labels, faiss::IndexIVFStats* stats) const 
{
    if (count == 0 || k <= 0) return;
    k = std::min(k, int(count));

    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    std::vector<float>       simi(k, HUGE_VALF);
    std::vector<faiss::idx_t> idxi(k, -1);
    faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
    
    float cur_maxDist = simi[0];
    for (int64_t i = 0; i < count; ++i) {
        const float* xi = data.data() + i * d;
        float exact = 0.f;
        switch (faiss_metric) {
        case faiss::METRIC_L2:
            exact = faiss::fvec_L2sqr(q, xi, d);
            break;
        case faiss::METRIC_INNER_PRODUCT:
            exact = -faiss::fvec_inner_product(q, xi, d); // 内积越大越近，取负
            break;
        default:
            throw std::runtime_error("unsupported metric");
        }

        if (exact < cur_maxDist){ 
            faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, map_ids[i]); 
            cur_maxDist = simi[0]; 
        } 
    }

    faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
    std::memcpy(distances, simi.data(), k * sizeof(float));
    std::memcpy(labels, idxi.data(), k * sizeof(faiss::idx_t));

    if(stats){
        stats->ndis += count;
    }
}


void Buffer::reset() {
    count = 0;
    data.clear(); // 把 data 的尺寸置为 0，但 capacity 不变
    map_ids.clear();
}

}  // namespace vlsm