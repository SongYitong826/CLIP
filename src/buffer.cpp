#include "buffer.h"
#include "utils/utils.h"

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/utils/distances.h>
#include <algorithm>
#include <limits>
#include <iostream>

constexpr size_t BATCH_SIZE = 8; 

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
    
    float tmp_dists[BATCH_SIZE];
    faiss::idx_t tmp_ids[BATCH_SIZE];
    int n_tmp = 0;
    float cur_maxDist = distances[0];

    for (int64_t i = 0; i < count; ++i) {
        const float* xi = data.data() + i * d;
        float exact = faiss::fvec_L2sqr(q, xi, d);

        if (exact < cur_maxDist) {
            tmp_dists[n_tmp] = exact;
            tmp_ids[n_tmp] = map_ids[i];
            n_tmp++;
    
            if (n_tmp == BATCH_SIZE) {
                faiss::heap_addn<HeapForL2>(k, distances, labels,
                                            tmp_dists, tmp_ids, n_tmp);
                n_tmp = 0;
                cur_maxDist = distances[0]; 
            }
        }
    }

    if (n_tmp > 0) {
        faiss::heap_addn<HeapForL2>(k, distances, labels,
                                    tmp_dists, tmp_ids, n_tmp);
    }

    if(stats){
        stats->ndis += count;
    }
}


void Buffer::reset() {
    count = 0;
    data.clear(); // Set data size to 0, but keep capacity unchanged
    map_ids.clear();
}

}  // namespace vlsm