#pragma once
#include <vector>
#include <memory>
#include <faiss/Index.h>
#include "index_ivfflat_sorted.h"
#include "index_hierarchy_ivfflat.h"

namespace vlsm {
    
struct Segment {
    int seg_id;
    std::unique_ptr<faiss::IndexIVFFlat> index;
    std::vector<faiss::idx_t> map_ids;          // data_在全局的实际id

    Segment(int id,
        std::unique_ptr<faiss::IndexIVFFlat> idx,
        std::vector<faiss::idx_t> ids)
    : seg_id(id), index(std::move(idx)), map_ids(std::move(ids)) {}
};

class Level {
public:
    size_t d;
    int level, capacity, count, ntotal;
    faiss::MetricType faiss_metric;
    std::vector<std::unique_ptr<Segment>> segments;

    explicit Level(int d, int level, int capacity = 5, faiss::MetricType metric = faiss::METRIC_L2)
                    : d(d), level(level), capacity(capacity), faiss_metric(metric),
                      count(0), ntotal(0){
                        segments.reserve(capacity);
                      };
    
    void add_segment(std::unique_ptr<Segment> segment);
    
    void clear_segment() {segments.clear(); count = 0; ntotal = 0;};
    
    bool full() const { return count == capacity;}

    void search(const float* q, int k, float* distances, 
                faiss::idx_t* labels, faiss::IndexIVFStats* stats = nullptr) const;

    std::unique_ptr<Segment> create_segment(int seg_id, std::vector<faiss::idx_t> global_ids, 
                                    std::string index_dir, std::string hivf_path, std::string ivf_path,
                                    int nb, const float* xb, size_t nlist, size_t height,
                                    int n_q, int n_c, int N, float quantile,
                                    int n_q2, int n_c2, int N2, float quantile2);
    
    std::unique_ptr<Segment> create_segment(int seg_id, std::vector<faiss::idx_t> global_ids, 
                                    std::string index_dir, std::string index_path,
                                    int nb, const float* xb, size_t nlist,
                                    int n_q, int n_c, int N, float quantile);
    
    int get_data_count();

    void get_segment_data(float* data, faiss::idx_t* data_ids) const;
    
};

}  // namespace vlsm