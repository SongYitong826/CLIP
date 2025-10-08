#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

#include "index_ivfflat_sorted.h"

namespace vlsm{
    
    class IVFNode {
        public:
            size_t cluster_id;
            size_t n_sub_cluster;
            float* center_point;
            float lambda;
            std::vector<float> distToCenter;
        
            IVFNode(size_t cluster_id, size_t n_sub_cluster, float* center_point, 
                float lambda = -2.0f, std::vector<float> distToCenter = {})
                : cluster_id(cluster_id), 
                size_t n_sub_cluster(size_t n_sub_cluster), 
                center_point(center_point), 
                lambda(lambda), 
                distToCenter(std::move(distToCenter)) {}
            
            virtual bool isLeaf() const = 0;
            virtual ~IVFNode() = default;
    };
        
    class IVFNonLeafNode : public IVFNode {
        public:
            std::vector<IVFNode*> children;
        
            IVFNonLeafNode(size_t cluster_id, size_t n_sub_cluster, float* center_point, 
                float lambda = -2.0f, std::vector<float> distToCenter = {})
                : IVFNode(cluster_id, n_sub_cluster, center_point, lambda, std::move(distToCenter)) {
                    children = new IVFNode[n_sub_cluster];
                }

            bool isLeaf() const override { return false; }
    };
        
    class IVFLeafNode : public IVFNode {
        public:
            faiss::idx_t* ids;
            float* codes;
        
            IVFLeafNode(size_t cluster_id, size_t n_sub_cluster, float* center_point,
                        float lambda = -2.0f, std::vector<float> distToCenter = {},
                        faiss::idx_t* ids, float* codes)
                : IVFNode(cluster_id, n_sub_cluster, center_point, 
                    lambda, std::move(distToCenter)),
                ids(ids), codes(codes){}
            
            bool isLeaf() const override { return true; } 
    };

    class IndexHierarchyIVFFlat : public faiss::Index {
        public:
            size_t d;
            size_t height;
            int total_vectors;
            std::unique_ptr<IVFNode> root;
            faiss::MetricType faiss_metric_; 

            IndexHierarchyIVFFlat(size_t d, size_t height, faiss::MetricType faiss_metric);

            void buildIndex(std::vector<IndexIVFFlatSorted> ivfs);

            void mergeIndex(size_t n_subIVF, std::vector<IndexHierarchyIVFFlat> ivfs);

            void search(faiss::idx_t n,                    // batch size
                        const float *x,                    // n×d 查询矩阵
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k 距离
                        faiss::idx_t *labels,              // out: n×k 编号
                        const faiss::IVFSearchParameters *params = nullptr,
                        faiss::IndexIVFStats *stats = nullptr) const;
    
            void save_index(const std::string& bin_path) const;

             /* 轻量导入：调用者提供原始向量，按 id 恢复 codes */
            static std::unique_ptr<IndexIVFFlatSorted> load_index(const std::string& bin_path,
                                                                  const float* xb,
                                                                  faiss::idx_t nb_,
                                                                  std::unique_ptr<faiss::IndexFlat>& quantizer_out);

    }
}