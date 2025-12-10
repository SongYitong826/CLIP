#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

namespace vlsm{

struct MyIVFStats {
    faiss::IndexIVFStats base;   // 必须放在首成员，保证地址相同
    size_t total_scan_nonleaf = 0;
    size_t actual_scan_nonleaf = 0;
    size_t total_scan_leaf = 0;
    size_t actual_scan_leaf = 0;
    size_t total_scanlist = 0;
    size_t total_scanobj = 0;
    size_t total_wrongLB = 0;
};


class IndexIVFFlatSorted : public faiss::IndexIVFFlat {
    public:

    float minDist;
    // float maxDist;
    size_t N;
    float step;
    std::vector<float> lambdas;
    std::vector<std::vector<float>> dists_; // dists_[list][i] 对应排好序的第 i 条距离

    std::unique_ptr<faiss::Index> quantizer_holder;
    

    IndexIVFFlatSorted(std::unique_ptr<faiss::Index> q,
                       size_t d,
                       size_t nlist,
                       faiss::MetricType metric = faiss::METRIC_L2);
        
    void add(faiss::idx_t n, const float* x) override;

    void clear();

    void compute_lambda_by_par(int nq, /*query 的长度*/
                               const float* q, /*query*/
                               int n_q, /*随机 query 数量*/
                               int n_c, /*随机数据量*/
                               int N_, /*分片数量*/
                               float quantile /*分位数*/);

    float get_lambda_by_par(float coarse_d2) const;

    void search_adaptive(faiss::idx_t n,                    
                        const float *x,             
                        faiss::idx_t k,
                        float *distances,
                        faiss::idx_t *labels,
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;
    
    void search(faiss::idx_t n,                    // batch size
                const float *x,                    // n×d 查询矩阵
                faiss::idx_t k,                    // Top-k
                float *distances,                  // out: n×k 距离
                faiss::idx_t *labels,              // out: n×k 编号
                const faiss::IVFSearchParameters *params = nullptr,
                faiss::IndexIVFStats *stats = nullptr) const;
    
    void search_alabation(faiss::idx_t n,
                          const float *x,
                          faiss::idx_t k,
                          float *distances,
                          faiss::idx_t *labels,             
                          const faiss::IVFSearchParameters *params = nullptr,
                          faiss::IndexIVFStats *stats = nullptr,
                          size_t control = 0 //【in】0-默认两个剪枝都用，1-只用剪枝1（剪枝2无法单独使用）
                          ) const;
    
    void search_origin(faiss::idx_t n,                     // batch size
                        const float *x,                    // n×d 查询矩阵
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k 距离
                        faiss::idx_t *labels,              // out: n×k 编号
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

    /* 轻量导出：只写 ids + dists，不写 codes */
    void save_index(const std::string& bin_path) const;

    /* 轻量导入：调用者提供原始向量，按 id 恢复 codes */
    static std::unique_ptr<IndexIVFFlatSorted> load_index(const std::string& bin_path,
                                                          const float* xb,
                                                          faiss::idx_t nb_);
};

}