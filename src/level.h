#pragma once
#include <vector>
#include <memory>
#include <faiss/Index.h>
#include "index_ivfflat_sorted.h"
#include "index_hierarchy_ivfflat.h"

namespace vlsm {

class Level {
public:
    size_t d, nlist;
    size_t level, capacity, ntotal;
    faiss::MetricType faiss_metric;
    std::unique_ptr<faiss::IndexIVFFlat> index;
    std::vector<faiss::idx_t> map_ids; 

    explicit Level(size_t d, size_t level, size_t nlist, size_t capacity = 100000, faiss::MetricType metric = faiss::METRIC_L2)
                    : d(d), level(level), nlist(nlist), capacity(capacity), faiss_metric(metric), ntotal(0)
                    {
                        map_ids.reserve(capacity);
                    };
    
    void clear() {ntotal = 0; map_ids.clear(); index = nullptr;};
    
    bool full() const { return ntotal == capacity;}

    int get_data_count() { return ntotal;};

    void search(const float* q, int k, float* distances, 
                faiss::idx_t* labels, faiss::IndexIVFStats* stats = nullptr) const;

    void buildHIVF(std::vector<faiss::idx_t> global_ids, 
                  int nb, const float* xb, size_t height,
                  int n_q, int n_c, int N, float quantile,
                  int n_q2, int n_c2, int N2, float quantile2);
    
    void buildIVFS(std::vector<faiss::idx_t> global_ids, 
                    int nb, const float* xb, 
                    int n_q, int n_c, int N, float quantile);

    void get_data(float* data, faiss::idx_t* data_ids) const;
    
};

}  // namespace vlsm