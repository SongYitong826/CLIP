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
        int node_id; 
        size_t n_sub_element;
        IVFNode(int node_id, size_t n_sub_element)
                : node_id(node_id), n_sub_element(n_sub_element){}
            
        virtual bool isLeaf() const = 0;
        virtual ~IVFNode() = default;
    };
        
    class IVFNonLeafNode : public IVFNode {
        public:
        std::vector<float> center_point;
        std::vector<float> distToCenter;
        std::vector<IVFNode*> children;
        float lambda = -2.0f;
    
        IVFNonLeafNode(int node_id,
               size_t n_sub_element,
               std::vector<float> center_point = {},
               std::vector<float> distToCenter = {})
             : IVFNode(node_id, n_sub_element),
               center_point(std::move(center_point)),
               distToCenter(std::move(distToCenter))
            {
                children.resize(n_sub_element);
            }
    
        bool isLeaf() const override { return false; }
    };
        
    class IVFRootNode : public IVFNonLeafNode {
        public:
        explicit IVFRootNode(size_t n_sub_element): IVFNonLeafNode(-1, n_sub_element) {}
    };
    
    class IVFLeafNode : public IVFNode {
        public:
            const faiss::idx_t* ids;
            const float* codes;
            float lambda;
            const float* center_point_ptr;
            const float* distToCenter_ptr;
        
            explicit IVFLeafNode(int node_id,
                                size_t n_sub_element,
                                const faiss::idx_t* ids,
                                const float* codes,
                                float lambda,
                                const float* center_point_ptr,
                                const float* distToCenter_ptr)
                : IVFNode(node_id, n_sub_element),
                ids(ids),
                codes(codes),
                lambda(lambda),
                center_point_ptr(center_point_ptr),
                distToCenter_ptr(distToCenter_ptr) {}
    
        bool isLeaf() const override { return true; }
    };

    class IndexHierarchyIVFFlat : public faiss::IndexIVFFlat {
        public:
            size_t d;
            size_t height;
            int total_vectors;
            std::unique_ptr<IVFNode> root;
            faiss::MetricType faiss_metric_; 
            std::vector<IndexIVFFlatSorted*> ivf_indexes; // 防止释放了之后没了

            IndexHierarchyIVFFlat(size_t d, faiss::MetricType faiss_metric);

            void reset() override;

            void buildIndex(std::vector<IndexIVFFlatSorted*> ivfs, faiss::idx_t nq, const float* q);

            void mergeIndex(std::vector<IndexHierarchyIVFFlat*> ivfs);

            float get_nonleaf_lambda(vlsm::IVFNonLeafNode* node, faiss::idx_t nq, const float* q);

            void printStructure() const;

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

    };

}