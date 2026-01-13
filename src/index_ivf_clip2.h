#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

#include "index_ivf_clip.h"

namespace vlsm{

// patitioning for each cluster
class IndexIVFCLIP2 : public faiss::IndexIVFFlat {
    public:
    // float minDist;
    std::vector<float> minDist;
    // float maxDist;
    size_t N;
    // float step;
    std::vector<float> step;
    // std::vector<float> lambdas;
    std::vector<std::vector<float>> lambdas;
    std::vector<std::vector<float>> dists_; // dists_[list][i] corresponds to the i-th sorted distance

    std::unique_ptr<faiss::Index> quantizer_holder;
    
    // Constructor: forward directly to the parent class
    IndexIVFCLIP2(std::unique_ptr<faiss::Index> q,
                       size_t d,
                       size_t nlist,
                       faiss::MetricType metric = faiss::METRIC_L2);

    /* When adding vectors: automatic sorting + recording distances */
    void add(faiss::idx_t n, const float* x) override;

    void compute_lambda_by_par(int nq, /*query length*/
                               const float* q, /*query*/
                               int n_q, /*number of random queries*/
                               int n_c, /*random data volume*/
                               int N_, /*number of partitions*/
                               float quantile /*quantile*/);

    float get_lambda_by_par(int list_no, float coarse_d2) const;

    void search_adaptive(faiss::idx_t n,                    // batch size
                        const float *x,             // n×d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,           // out: n×k distances
                        faiss::idx_t *labels,              // out: n×k IDs
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;
    
    void search(faiss::idx_t n,                    // batch size
                const float *x,                    // n×d query matrix
                faiss::idx_t k,                    // Top-k
                float *distances,                  // out: n×k distances
                faiss::idx_t *labels,              // out: n×k IDs
                const faiss::IVFSearchParameters *params = nullptr,
                faiss::IndexIVFStats *stats = nullptr) const;
    
    void search_origin(faiss::idx_t n,                    // batch size
                        const float *x,                    // n×d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k distances
                        faiss::idx_t *labels,              // out: n×k IDs
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;

    /* Real search function: utilize dists_ for early termination */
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

    /* Lightweight export: only write ids + dists, no codes */
    void save_index(const std::string& bin_path) const;

    /* Lightweight import: caller provides original vectors, restore codes by id */
    static std::unique_ptr<IndexIVFCLIP2> load_index(const std::string& bin_path,
                                                          const float* xb,
                                                          faiss::idx_t nb_);
};

}