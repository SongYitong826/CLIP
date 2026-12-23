#pragma once
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexFlat.h>
#include <faiss/MetricType.h>
#include <faiss/utils/distances.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "index_ivf_clip.h"

namespace vlsm {

// Selects the implementation used by the uint8 distance kernels. Auto picks
// the widest instruction set supported by the current CPU at runtime.
enum class SimdMode {
    Auto,
    Scalar,
    AVX2,
    AVX512,
};

struct DiskIVFStats : public MyIVFStats {
    size_t io_pages_read = 0;
};

class IndexIVFCLIPDisk : public faiss::IndexIVFFlat {
public:
    // ---- In-memory metadata ----
    float minDist;
    size_t N;
    float step;
    std::vector<float> lambdas;
    std::vector<std::vector<float>> dists_;

    // ---- Quantizer / centroids ----
    std::unique_ptr<faiss::Index> quantizer_holder;

    // ---- Disk layout ----
    std::string data_path;
    std::vector<size_t> list_sizes;
    std::vector<std::vector<faiss::idx_t>> list_ids;
    size_t page_size;
    size_t vectors_per_page;
    std::vector<uint64_t> list_page_offsets;
    std::vector<size_t> list_page_counts;

    IndexIVFCLIPDisk(std::unique_ptr<faiss::Index> q,
                     size_t d,
                     size_t nlist,
                     const std::string& data_path,
                     size_t page_size = 4096,
                     faiss::MetricType metric = faiss::METRIC_L2,
                     SimdMode simd_mode = SimdMode::Auto);

    // Explicit AVX modes throw std::invalid_argument when unsupported. Auto
    // falls back through AVX2 to the scalar distance kernels.
    void set_simd_mode(SimdMode mode);
    SimdMode simd_mode() const;
    SimdMode effective_simd_mode() const;
    static bool is_simd_mode_supported(SimdMode mode);
    static const char* simd_mode_name(SimdMode mode);

    void train(faiss::idx_t n, const uint8_t* x);
    void reset() override;
    void add(faiss::idx_t n, const uint8_t* x);
    void add(faiss::idx_t n, const float* x) override;

    void compute_lambda_by_par(int nq,
                               const uint8_t* q,
                               int n_q,
                               int n_c,
                               int N_,
                               float quantile);

    void compute_lambda_by_par(int nq,
                               const float* q,
                               int n_q,
                               int n_c,
                               int N_,
                               float quantile);

    float get_lambda_by_par(float coarse_d2) const;

    void search(faiss::idx_t n,
                const uint8_t* x,
                faiss::idx_t k,
                float* distances,
                faiss::idx_t* labels,
                const faiss::IVFSearchParameters* params = nullptr,
                faiss::IndexIVFStats* stats = nullptr) const;

    void search(faiss::idx_t n,
                const float* x,
                faiss::idx_t k,
                float* distances,
                faiss::idx_t* labels,
                const faiss::IVFSearchParameters* params = nullptr,
                faiss::IndexIVFStats* stats = nullptr) const;

    void search_origin(faiss::idx_t n,
                       const uint8_t* x,
                       faiss::idx_t k,
                       float* distances,
                       faiss::idx_t* labels,
                       const faiss::IVFSearchParameters* params = nullptr,
                       faiss::IndexIVFStats* stats = nullptr) const;

    void search_origin(faiss::idx_t n,
                       const float* x,
                       faiss::idx_t k,
                       float* distances,
                       faiss::idx_t* labels,
                       const faiss::IVFSearchParameters* params = nullptr,
                       faiss::IndexIVFStats* stats = nullptr) const;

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

    void save_index(const std::string& meta_path) const;

    static std::unique_ptr<IndexIVFCLIPDisk> load_index(
        const std::string& meta_path,
        const std::string& data_path_override = "");

private:
    SimdMode simd_mode_ = SimdMode::Auto;
    SimdMode effective_simd_mode_ = SimdMode::Scalar;

    void rebuild_offsets();
    void search_preassigned_uint8(faiss::idx_t n,
                                  const uint8_t* x,
                                  faiss::idx_t k,
                                  const faiss::idx_t* keys,
                                  const float* coarse_dis,
                                  float* distances,
                                  faiss::idx_t* labels,
                                  const faiss::IVFSearchParameters* params,
                                  faiss::IndexIVFStats* stats) const;
    void search_preassigned_origin_uint8(faiss::idx_t n,
                                         const uint8_t* x,
                                         faiss::idx_t k,
                                         const faiss::idx_t* keys,
                                         const float* coarse_dis,
                                         float* distances,
                                         faiss::idx_t* labels,
                                         const faiss::IVFSearchParameters* params,
                                         faiss::IndexIVFStats* stats) const;
    void coarse_search(faiss::idx_t n,
                       const uint8_t* x,
                       size_t nprobe,
                       std::vector<float>& coarse_dis,
                       std::vector<faiss::idx_t>& keys) const;
    static uint8_t float_to_byte(float value);
    static std::vector<uint8_t> float_to_bytes(faiss::idx_t n, size_t d, const float* x);
    float byte_vec_l2sqr(const uint8_t* a, const uint8_t* b, size_t d) const;
    float mixed_vec_l2sqr(const float* a, const uint8_t* b, size_t d) const;
    float cos_theta_with_cq_byte(const float* c,
                                 const uint8_t* q,
                                 const uint8_t* v,
                                 const std::vector<float>& cq,
                                 float norm_cq) const;
    void read_list_page(FILE* fp,
                        size_t list_no,
                        size_t page_no,
                        std::vector<uint8_t>& out) const;
    void read_list_vector(FILE* fp,
                          size_t list_no,
                          size_t idx,
                          uint8_t* out) const;
};

} // namespace vlsm
