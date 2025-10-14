#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

#include "index_ivfflat_sorted.h"

namespace vlsm{

// struct MyIVFStats {
//     faiss::IndexIVFStats base;   // 必须放在首成员，保证地址相同
//     size_t total_scan = 0;
//     size_t total_wrongLB = 0;
// };


// patitioning for each cluster
class IndexIVFFlatSorted2 : public faiss::IndexIVFFlat {
    public:
    // float minDist;
    std::vector<float> minDist;
    // float maxDist;
    size_t N;
    // float step;
    std::vector<float> step;
    // std::vector<float> lambdas;
    std::vector<std::vector<float>> lambdas;
    std::vector<std::vector<float>> dists_; // dists_[list][i] 对应排好序的第 i 条距离
    
    // 构造：直接转发给父类
    IndexIVFFlatSorted2(faiss::Index* quantizer,
                       size_t d,
                       size_t nlist,
                       faiss::MetricType metric = faiss::METRIC_L2);

    /* 添加向量时：自动排序 + 记录距离 */
    void add(faiss::idx_t n, const float* x) override;

    // 1) 用随机点当 query（构建后调用）
    void compute_lambda_rand(int n_samples = 100);

    // 2) 用外部给定查询集计算（构建后调用）
    void compute_lambda(faiss::idx_t nq, const float* q);

    void compute_lambda_quantile(faiss::idx_t nq, const float* q, float ratio);

    void compute_lambda_by_par(int nq, /*query 的长度*/
                               const float* q, /*query*/
                               int n_q, /*随机 query 数量*/
                               int n_c, /*随机数据量*/
                               int N_, /*分片数量*/
                               float quantile /*分位数*/);

    // float get_lambda_by_par(float coarse_d2) const;

    float get_lambda_by_par(int list_no, float coarse_d2) const;

    void search_adaptive(faiss::idx_t n,                    // batch size
                        const float *x,             // n×d 查询矩阵
                        faiss::idx_t k,                    // Top-k
                        float *distances,           // out: n×k 距离
                        faiss::idx_t *labels,              // out: n×k 编号
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;

    /* 真正的搜索函数：利用 dists_ 提前终止 */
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

    /* 公开 dists_，方便外部直接拿 */
    const std::vector<std::vector<float>>& get_dists() const { return dists_; }

    // // pruning parameter
    // void set_lambda(float lambda){lambda_ = lambda;}
    // float get_lambda(){return lambda_;}
    
    std::vector<float>& get_dists(int i){return dists_[i];}
    
    void resize_dists(size_t nlist) { dists_.resize(nlist); }

    void resize_dists(size_t list_no, size_t list_sz) { dists_[list_no].resize(list_sz); }

    /* 轻量导出：只写 ids + dists，不写 codes */
    void save_index(const std::string& bin_path) const;

    /* 轻量导入：调用者提供原始向量，按 id 恢复 codes */
    static std::unique_ptr<IndexIVFFlatSorted2> load_index(const std::string& bin_path,
                                                          const float* xb,
                                                          faiss::idx_t nb_,
                                                          std::unique_ptr<faiss::IndexFlat>& quantizer_out);
    
};

}