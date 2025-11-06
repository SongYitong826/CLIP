#pragma once
#include "buffer.h"
#include "level.h"
#include <vector>
#include <filesystem>
#include <fstream>

namespace vlsm {

class VLSMIndex {

    public:
        int d;
        faiss::MetricType faiss_metric = faiss::METRIC_L2;
        Buffer buffer;
        int buffer_capacity, level_capacity, n_levels;
        int src_nlist;
        int height = 2;
        int n_q = 3000, n_c = 3000, N = 200;
        float quantile = 0.999f;
        int n_q2 = 3000, n_c2 = 3000, N2 = 5; 
        float quantile2 = 0.99999f;
        std::string index_dir = "/storage/vector_data/sift1m/index/VLSMIndex";
        std::vector<std::unique_ptr<Level>> levels;

        explicit VLSMIndex(int d, std::string index_dir, 
                            int buffer_capacity = 10000, size_t n_levels = 3, 
                            int level_capacity = 5, int src_nlist = 4096, 
                            faiss::MetricType metric = faiss::METRIC_L2): 
            d(d), index_dir(index_dir), buffer_capacity(buffer_capacity), src_nlist(src_nlist),
            buffer(d, buffer_capacity, faiss_metric), 
            n_levels(n_levels), level_capacity(level_capacity), faiss_metric(metric)
            {
                levels.reserve(n_levels);
                std::filesystem::create_directories(index_dir);
                for(int i=0; i<n_levels; i++){
                    levels.emplace_back(std::make_unique<Level>(d, i, level_capacity, faiss_metric));
                }
            };
        
        void insert(const float* vec, faiss::idx_t vec_id);

        size_t get_merge_level();
        
        void merge();

        void set_nprobe(int nprobe1, int nprobe2);

        void search(const float* q, int k, 
                    float* distances, faiss::idx_t* labels, 
                    faiss::IndexIVFStats* stats = nullptr) const;

        void save_index() const;

        static std::unique_ptr<VLSMIndex> load_index(const std::string& bin_path,
                                                const float* xb,
                                                faiss::idx_t nb);
};

}  // namespace vlsm