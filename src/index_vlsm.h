#pragma once
#include "buffer.h"
#include "level.h"
#include <vector>
#include <filesystem>
#include <fstream>

namespace vlsm {

using HIVF = vlsm::IndexHierarchyIVFFlat;
using IVFS = vlsm::IndexIVFFlatSorted;   

class VLSMIndex {

    public:
        size_t d;
        faiss::MetricType faiss_metric = faiss::METRIC_L2;
        Buffer buffer;
        size_t buffer_capacity, n_levels;
        size_t src_nlist;
        size_t height = 2;
        size_t n_q = 3000, n_c = 3000, N = 200;
        float quantile = 0.999f;
        size_t n_q2 = 3000, n_c2 = 3000, N2 = 5; 
        float quantile2 = 0.99999f;
        size_t nprobe;
        std::string index_dir = "/storage/vector_data/sift1m/index/VLSMIndex";
        std::vector<std::unique_ptr<Level>> levels;
        std::vector<size_t> level_capacity;

        explicit VLSMIndex(size_t d_,
            const std::string& index_dir_,
            size_t buffer_capacity_,
            size_t n_levels_,
            size_t src_nlist_,
            const std::vector<size_t>& capacities_,
            faiss::MetricType metric = faiss::METRIC_L2)
            : d(d_),
            faiss_metric(metric),
            buffer(d_, buffer_capacity_, metric),
            buffer_capacity(buffer_capacity_),
            n_levels(n_levels_),
            src_nlist(src_nlist_),
            index_dir(index_dir_),
            levels(),
            level_capacity(capacities_)
            {
                if (level_capacity.size() != n_levels) {
                throw std::runtime_error(
                    "VLSMIndex ctor: level_capacity.size() != n_levels: " +
                    std::to_string(level_capacity.size()) + " vs " + std::to_string(n_levels));
                }

                levels.reserve(n_levels);
                std::filesystem::create_directories(index_dir);

                for (size_t i = 0; i < n_levels; ++i) {
                    size_t nlist = (i == n_levels - 1)
                                    ? src_nlist
                                    : static_cast<size_t>(std::sqrt(level_capacity[i]));
                    levels.emplace_back(std::make_unique<Level>(d, i, nlist, level_capacity[i], faiss_metric));
                }
            }
        
        void insert(const float* vec, faiss::idx_t vec_id);

        size_t get_merge_level();
        
        void merge();

        void set_nprobe(int nprobe1, int nprobe2);

        void search(const float* q, int k, 
                    float* distances, faiss::idx_t* labels, 
                    faiss::IndexIVFStats* stats = nullptr) const;

        void search_flatten_impl(const float* query,
                        faiss::idx_t k,
                        float* distances,
                        faiss::idx_t* labels,
                        std::vector<HIVF*> hivfs,
                        std::vector<IVFS*> ivfss,
                        std::vector<faiss::idx_t*> map_ids,
                        faiss::IndexIVFStats *stats) const;

        void search_flatten(const float* q, int k, 
                        float* distances, faiss::idx_t* labels, 
                        faiss::IndexIVFStats* stats) const;

        void save_index() const;

        static std::unique_ptr<VLSMIndex> load_index(const std::string& bin_path,
                                                const float* xb,
                                                faiss::idx_t nb);
};

}  // namespace vlsm