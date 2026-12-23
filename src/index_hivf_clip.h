#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <vector>
#include <immintrin.h>
#include <faiss/utils/distances.h>

#include "index_ivf_clip.h"
#include "index_ivf_clip2.h"

namespace vlsm{
    
    class IVFNode {
        public:
        int node_id; 
        size_t n_sub_element;
        float* center_point;
        float minDist = -1.f;
        float step = -1.f;
        size_t N = 0; // Number of slices
        bool own_center = false;

        IVFNode(int node_id, size_t n_sub_element)
                : node_id(node_id), n_sub_element(n_sub_element), center_point(nullptr), own_center(false){}

        // Shallow copy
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
                       float* center, // Use deep copy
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
                                const std::vector<float>* lambdas_ptr) // Shallow copy
                : IVFNode(node_id, n_sub_element, center_point_ptr),
                ids(ids),
                codes(codes),
                distToCenter(distToCenter_ptr),
                lambdas(lambdas_ptr) {}
    
        bool isLeaf() const override { return true; }
    };

    class IndexHIVFCLIP : public faiss::IndexIVFFlat {
        public:
            size_t d;
            size_t height;
            size_t nprobe;
            size_t nlist;
            faiss::idx_t ntotal;
            std::unique_ptr<IVFRootNode> root;
            faiss::MetricType faiss_metric_; 
            std::unique_ptr<vlsm::IndexIVFCLIP> src_ivf; // Underlying data clustering
            std::vector<faiss::idx_t> sqid; // Randomly sampled query IDs

            IndexHIVFCLIP(size_t d, faiss::MetricType faiss_metric);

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

            // Refresh leaves after the underlying IVF lambda bins have changed.
            void refresh_leaf_lambda_metadata();

            // Recalibrate existing upper lists without training/reassigning centers.
            // Uses the same child-centroid sampling as buildIndex, at every level.
            void recompute_upper_lambdas(int nq, const float* q,
                                         int n_q, int n_c, int N, float quantile);

            void compute_nonleaf_lambda_by_par(int nq, /*Length of query*/
                                        const float* q, /*Query*/
                                        int n_q, /*Number of random queries*/
                                        int n_c, /*Number of random data points*/
                                        int N_, /*Number of slices*/
                                        float quantile);

            float get_lambda_by_par(IVFNode* node, float coarse_d2) const;

            void printStructure() const;

            void search(faiss::idx_t n,                    // batch size
                        const float *x,                    // n×d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n×k distances
                        faiss::idx_t *labels,              // out: n×k labels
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
                                  size_t control    // [in] 0-default (both prunings), 1- inter-pruning only
                                  ) const;
            
            void search_statistics(faiss::idx_t n,
                const float* x,
                faiss::idx_t k,
                float* distances,
                faiss::idx_t* labels,
                const faiss::IVFSearchParameters *params,
                faiss::IndexIVFStats *stats) const; 
    
            void save_index(const std::string& bin_path, const std::string& ivf_path) const;

            static std::unique_ptr<IndexHIVFCLIP> load_index(const std::string& bin_path,
                                                                     const std::string& ivf_path,
                                                                     const float* xb,
                                                                     faiss::idx_t nb_);
    };

}
