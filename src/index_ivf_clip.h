#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

namespace vlsm{

struct MyIVFStats {
    faiss::IndexIVFStats base;   // Must be the first member to ensure the same address
    size_t total_scan_nonleaf = 0;
    size_t actual_scan_nonleaf = 0;
    size_t total_scan_leaf = 0;
    size_t actual_scan_leaf = 0;
    size_t total_scanlist = 0;
    size_t total_scanobj = 0;
    size_t clip_scanobj = 0;
    size_t distance_component_evaluations = 0;
    size_t total_wrongLB = 0;
    double coarse_quantization_time_ms = 0.0;
    double exact_distance_time_ms = 0.0;
    double pruning_time_ms = 0.0;
};

struct LowerBoundCountStats {
    struct RankSummary {
        double min = 0.0;
        double q1 = 0.0;
        double mean = 0.0;
        double q3 = 0.0;
        double max = 0.0;
    };

    double avg_all_clusters_le_cur_maxdist = 0.0;
    double avg_topnprobe_clusters_le_cur_maxdist = 0.0;
    RankSummary all_rank_summary;
};


class IndexIVFCLIP : public faiss::IndexIVFFlat {
    public:

    float minDist;
    // float maxDist;
    size_t N;
    float step;
    std::vector<float> lambdas;
    std::vector<std::vector<float>> dists_; // dists_[list][i] corresponds to the i-th sorted distance

    // Runtime scan tuning; not serialized. Zero disables look-ahead prefetch.
    size_t scan_prefetch_step = 8;
    bool immediate_heap_update = true;

    std::unique_ptr<faiss::Index> quantizer_holder;
    

    IndexIVFCLIP(std::unique_ptr<faiss::Index> q,
                       size_t d,
                       size_t nlist,
                       faiss::MetricType metric = faiss::METRIC_L2);
        
    void add(faiss::idx_t n, const float* x) override;

    void merge_sort(faiss::idx_t n, const float* x);

    void clear();

    void compute_lambda_by_par(int nq, /* length of query */
                               const float* q, /* query */
                               int n_q, /* number of random queries */
                               int n_c, /* number of random data points */
                               int N_, /* number of bins */
                               float quantile /* quantile */,
                               unsigned int sampling_seed = 12345,
                               // True only when q[row] has database ID row.
                               // Independent or reordered queries must pass false.
                               bool query_ids_match_base = true);

    // Use every supplied historical query once. Each distance bucket stores
    // the maximum observed cosine over sampled, distinct reference vectors.
    // No quantile or synthetic-shift parameter is used by this estimator.
    void compute_lambda_from_history(int nq,
                                     const float* history,
                                     int vectors_per_list,
                                     int bins,
                                     unsigned int sampling_seed = 12345);

    // Quantile of query/list cosine maxima within each distance bucket.
    // Uses every history query and the same distinct references as the max API.
    // Nearest-rank quantile: rank = ceil(quantile * observations) - 1.
    void compute_lambda_from_history_quantile(int nq,
                                              const float* history,
                                              int vectors_per_list,
                                              int bins,
                                              double quantile,
                                              unsigned int sampling_seed = 12345);

    float get_lambda_by_par(float coarse_d2) const;

    void search_adaptive(faiss::idx_t n,                    
                        const float *x,             
                        faiss::idx_t k,
                        float *distances,
                        faiss::idx_t *labels,
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;
    
    void search(faiss::idx_t n,                    // batch size
                const float *x,                    // n×d query matrix
                faiss::idx_t k,                    // Top-k
                float *distances,                  // out: n×k distances
                faiss::idx_t *labels,              // out: n×k labels
                const faiss::IVFSearchParameters *params = nullptr,
                faiss::IndexIVFStats *stats = nullptr) const;
    
    void search_alabation(faiss::idx_t n,
                          const float *x,
                          faiss::idx_t k,
                          float *distances,
                          faiss::idx_t *labels,             
                          const faiss::IVFSearchParameters *params = nullptr,
                          faiss::IndexIVFStats *stats = nullptr,
                          size_t control = 0 // [in] 0-default both prunings, 1- only inter-pruning (intra-pruning cannot be used alone)
                          ) const;
    
    void search_origin(faiss::idx_t n,                     // batch size
                        const float *x,                    // n×d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k distances
                        faiss::idx_t *labels,              // out: n×k labels
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;

    void search_global(faiss::idx_t n,                    
                        const float *x,                   
                        faiss::idx_t k,                   
                        float *distances,
                        faiss::idx_t *labels,
                        faiss::idx_t* map_ids,
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;   

    void search_preassigned(faiss::idx_t n,
                            const float* x,
                            faiss::idx_t k,
                            const faiss::idx_t* keys,
                            const float* coarse_dis,
                            float* distances,
                            faiss::idx_t* labels,
                            bool store_pairs,
                            const faiss::IVFSearchParameters* params = nullptr,
                            faiss::IndexIVFStats* stats = nullptr) const override;

    void search_preassigned_origin(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   const faiss::idx_t* keys,
                                   const float* coarse_dis,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   bool store_pairs,
                                   const faiss::IVFSearchParameters* params = nullptr,
                                   faiss::IndexIVFStats* stats = nullptr) const;

    void search_preassigned_global(faiss::idx_t n,
                                    const float* x,
                                    faiss::idx_t k,
                                    const faiss::idx_t* keys,
                                    const float* coarse_dis,
                                    float* distances,
                                    faiss::idx_t* labels,
                                    faiss::idx_t* map_ids,
                                    bool store_pairs,
                                    const faiss::IVFSearchParameters* params = nullptr,
                                    faiss::IndexIVFStats* stats = nullptr) const;
    
    void search_preassigned_alabation(faiss::idx_t n,         
                                    const float* x,                   
                                    faiss::idx_t k,             
                                    const faiss::idx_t* keys,
                                    const float* coarse_dis, 
                                    float* distances,
                                    faiss::idx_t* labels,
                                    bool store_pairs,            
                                    const faiss::IVFSearchParameters* params = nullptr,
                                    faiss::IndexIVFStats* stats = nullptr,
                                    size_t control = 0) const;

    LowerBoundCountStats analyze_lower_bound_counts(faiss::idx_t n,
                                                    const float* x,
                                                    const float* cur_max_dists,
                                                    size_t nprobe_eval) const;

    /* Lightweight export: only write ids + dists, no codes */
    void save_index(const std::string& bin_path) const;

    /* Lightweight import: caller provides original vectors, recover codes by id */
    static std::unique_ptr<IndexIVFCLIP> load_index(const std::string& bin_path,
                                                          const float* xb,
                                                          faiss::idx_t nb_);
};

}
