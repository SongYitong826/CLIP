#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

#include "index_ivfflat_sorted.h"
#include "index_ivfflat_sorted2.h"

namespace vlsm{
    
    class IVFNode {
        public:
        int node_id; 
        size_t n_sub_element;
        float* center_point;
        float minDist = -1.f;
        float step = -1.f;
        size_t N = 0; // 分片数量
        bool own_center = false;

        IVFNode(int node_id, size_t n_sub_element)
                : node_id(node_id), n_sub_element(n_sub_element), center_point(nullptr), own_center(false){}

        // 浅拷贝
        IVFNode(int node_id, size_t n_sub_element,const float* center_point)
        : node_id(node_id), n_sub_element(n_sub_element), center_point(const_cast<float*>(center_point)), own_center(false){}

        IVFNode(int node_id, size_t n_sub_element, size_t N)
        : node_id(node_id), n_sub_element(n_sub_element), N(N), own_center(false){}
            
        virtual bool isLeaf() const = 0;
        virtual ~IVFNode() {
            if (own_center) {
                delete[] center_point;
            }
        }
    };
        
    class IVFNonLeafNode : public IVFNode {
        public:
        std::vector<IVFNode*> children;
        std::vector<float> distToCenter;
        std::vector<float> lambdas;
       
        IVFNonLeafNode(int node_id,
                       size_t n_sub_element,
                       float* center, // 用深拷贝
                       size_t N,
                       size_t d = 128)
            : IVFNode(node_id, n_sub_element, N) 
        {
            children.resize(n_sub_element);
            distToCenter.resize(n_sub_element, -1.f);
            lambdas.resize(N, -2.f);

            if (center) {
                this->center_point = new float[d];
                this->own_center = true;
                for (int i = 0; i < d; ++i) {
                    this->center_point[i] = center[i];
                }
            } else {
                this->center_point = nullptr;
            }
        }
    
        bool isLeaf() const override { return false; }
    };
        
    class IVFRootNode : public IVFNonLeafNode {
        public:
        explicit IVFRootNode(size_t n_sub_element, size_t d = 128): 
                    IVFNonLeafNode(-1, n_sub_element, nullptr, 1, d) 
        {
            this->center_point = new float[d];
            this->own_center = true;
            for(int i = 0; i < d; ++i) {
                this->center_point[i] = 0.0f;
            }
        }
    };
    
    class IVFLeafNode : public IVFNode {
        public:
            const faiss::idx_t* ids;
            const float* codes;
            const float* distToCenter;
            const std::vector<float>* lambdas;
        
            explicit IVFLeafNode(int node_id,
                                size_t n_sub_element,
                                const float* center_point_ptr,
                                const faiss::idx_t* ids,
                                const float* codes,
                                const float* distToCenter_ptr,
                                const std::vector<float>* lambdas_ptr) // 浅拷贝
                : IVFNode(node_id, n_sub_element, center_point_ptr),
                ids(ids),
                codes(codes),
                distToCenter(distToCenter_ptr),
                lambdas(lambdas_ptr) {}
    
        bool isLeaf() const override { return true; }
    };

    class IndexHierarchyIVFFlat : public faiss::IndexIVFFlat {
        public:
            size_t d;
            size_t height;
            size_t nprobe;
            size_t nlist;
            faiss::idx_t ntotal;
            std::unique_ptr<IVFRootNode> root;
            faiss::MetricType faiss_metric_; 
            std::unique_ptr<vlsm::IndexIVFFlatSorted> src_ivf; // 底层数据聚类
            std::vector<faiss::idx_t> sqid; // 随机采样的 query id

            IndexHierarchyIVFFlat(size_t d, faiss::MetricType faiss_metric);

            void reset() override;

            // find simialr index in index_dir and re-compute lambda (height = 2)
            void buildIndex(std::string index_dir, std::string ivf_path, size_t nlist,
                                        int n_x, const float* x, 
                                        int n_q, int n_c, int N, float quantile,
                                        int n_q_2, int n_c_2, int N_2, float quantile_2);

            // find simialr index in index_dir and re-compute lambda with user-defined height
            void buildIndex(std::string index_dir, std::string ivf_path, size_t nlist, 
                                        int height, int n_x, const float* x, 
                                        int n_q, int n_c, int N, float quantile,
                                        int n_q_2, int n_c_2, int N_2, float quantile_2);

            // build upper layers when src_ivf exists
            void buildIndex(size_t nlist, int height, int n_x, const float* x, 
                                        int n_q_2, int n_c_2, int N_2, float quantile_2);

            void compute_nonleaf_lambda_by_par(int nq, /*query 的长度*/
                                        const float* q, /*query*/
                                        int n_q, /*随机 query 数量*/
                                        int n_c, /*随机数据量*/
                                        int N_, /*分片数量*/
                                        float quantile);

            float get_lambda_by_par(IVFNode* node, float coarse_d2) const;

            void printStructure() const;

            void search(faiss::idx_t n,                    // batch size
                        const float *x,                    // n×d 查询矩阵
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k 距离
                        faiss::idx_t *labels,              // out: n×k 编号
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;
            
            void search_global(faiss::idx_t n,
                        const float* x,
                        faiss::idx_t k,
                        float* distances,
                        faiss::idx_t* labels,
                        faiss::idx_t* map_ids,
                        const faiss::IVFSearchParameters *params,
                        faiss::IndexIVFStats *stats) const;             
            
            void search_alabation(faiss::idx_t n,
                                  const float* x,
                                  faiss::idx_t k,
                                  float* distances,
                                  faiss::idx_t* labels,
                                  const faiss::IVFSearchParameters *params,
                                  faiss::IndexIVFStats *stats,
                                  size_t control    // 【in】0-默认两个剪枝都用，1-只用剪枝1， 2-只用剪枝2
                                  ) const;
            
            void search_statistics(faiss::idx_t n,
                const float* x,
                faiss::idx_t k,
                float* distances,
                faiss::idx_t* labels,
                const faiss::IVFSearchParameters *params,
                faiss::IndexIVFStats *stats) const; 
    
            void save_index(const std::string& bin_path, const std::string& ivf_path) const;

            static std::unique_ptr<IndexHierarchyIVFFlat> load_index(const std::string& bin_path,
                                                                     const std::string& ivf_path,
                                                                     const float* xb,
                                                                     faiss::idx_t nb_);
    };

}