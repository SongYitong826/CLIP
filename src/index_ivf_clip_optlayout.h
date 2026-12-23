#pragma once

#include <faiss/Index.h>
#include <faiss/IndexIVF.h>
#include <faiss/VectorTransform.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "index_ivf_clip.h"


namespace vlsm {

enum class OptLayoutSimdMode { Auto, Scalar, AVX2, AVX512 };

// Strict uses partial distances only as exact lower bounds. ADSampling applies
// the PDX statistical threshold after a deterministic orthogonal rotation.
enum class OptLayoutPruningMode { Strict, ADSampling };

constexpr int kOptLayoutADSamplingSeed = 6666;

const char* optlayout_simd_mode_name(OptLayoutSimdMode mode);
bool optlayout_simd_mode_supported(OptLayoutSimdMode mode);
OptLayoutSimdMode resolve_optlayout_simd_mode(OptLayoutSimdMode mode);
const char* optlayout_pruning_mode_name(OptLayoutPruningMode mode);

namespace optlayout {

constexpr size_t kHorizontalBlockDimensions = 64;

struct DimensionSplit {
  size_t vertical_dimensions = 0;
  size_t horizontal_dimensions = 0;
};

DimensionSplit get_dimension_split(size_t d);
std::unique_ptr<faiss::LinearTransform> make_pdx_rotation(size_t dimensions, int seed);

// PDX-inspired per-list layout. The vertical prefix is dimension-major; the
// remaining dimensions are stored as vector-major blocks of 64 dimensions.
struct FloatList {
  size_t size = 0;
  size_t dimensions = 0;
  size_t vertical_dimensions = 0;
  std::vector<float> data;
  std::vector<faiss::idx_t> ids;
  std::vector<float> centroid_distances;

  // Zero uses the reference PDX split. An override changes the pruning block
  // boundaries, so ADSampling recall must be measured when tuning it.
  void build(const float* row_major_codes, const faiss::idx_t* source_ids,
             const float* source_centroid_distances, size_t list_size, size_t d,
             size_t vertical_dimensions_override = 0);

  // Computes squared-L2 distances and returns the number of candidates that
  // reached the final dimension block. Candidates failing a pruning threshold
  // stop at a block boundary.
  size_t scan_range(const float* query, size_t begin, size_t end, faiss::idx_t k,
                    float* heap_distances, faiss::idx_t* heap_labels, float* partial_distances,
                    uint32_t* pruning_positions, OptLayoutSimdMode simd_mode,
                    const faiss::IDSelector* selector = nullptr,
                    const float* pruning_ratios = nullptr,
                    size_t* distance_component_evaluations = nullptr,
                    bool vectorized_pruning = true,
                    size_t prefetch_lookahead = 4, bool prefetch_full_block = false) const;
};

std::vector<FloatList> build_lists(const IndexIVFCLIP& source,
                                   const faiss::LinearTransform* rotation = nullptr,
                                   size_t vertical_dimensions_override = 0);
void release_row_major_lists(IndexIVFCLIP& source);

}  // namespace optlayout

class IndexIVFCLIPOptLayout : public faiss::Index {
 public:
  // An override of zero selects a 32-D prefix for ADSampling at d >= 1024,
  // otherwise the reference PDX split. Explicit overrides must be <= d.
  explicit IndexIVFCLIPOptLayout(std::unique_ptr<IndexIVFCLIP> source,
                                 bool release_original_layout = true,
                                 OptLayoutPruningMode pruning_mode = OptLayoutPruningMode::Strict,
                                 float ad_sampling_aggressiveness = 1.5f,
                                 size_t vertical_dimensions_override = 0);

  static std::unique_ptr<IndexIVFCLIPOptLayout> load_index(
      const std::string& ivf_clip_path, const float* xb, faiss::idx_t nb,
      bool release_original_layout = true,
      OptLayoutPruningMode pruning_mode = OptLayoutPruningMode::Strict,
      float ad_sampling_aggressiveness = 1.5f, size_t vertical_dimensions_override = 0);

  void add(faiss::idx_t n, const float* x) override;
  void reset() override;

  void search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
              faiss::idx_t* labels, const faiss::SearchParameters* params = nullptr) const override;

  void search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
              faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
              faiss::IndexIVFStats* stats) const;

  void set_simd_mode(OptLayoutSimdMode mode);
  OptLayoutSimdMode simd_mode() const { return simd_mode_; }
  OptLayoutSimdMode effective_simd_mode() const { return effective_simd_mode_; }
  OptLayoutPruningMode pruning_mode() const { return pruning_mode_; }
  float ad_sampling_aggressiveness() const { return ad_sampling_aggressiveness_; }
  size_t vertical_dimensions() const { return vertical_dimensions_; }
  void set_ad_sampling_aggressiveness(float value);
  void set_clip_enabled(bool value) { clip_enabled_ = value; }
  void set_vectorized_pruning(bool value) { vectorized_pruning_ = value; }
  // Zero disables prefetching; full_block=false restores first-cache-line-only
  // prefetching. These settings do not change candidate order or L2 arithmetic.
  void set_horizontal_prefetch(size_t lookahead, bool full_block) {
    prefetch_lookahead_ = lookahead;
    prefetch_full_block_ = full_block;
  }

  size_t nprobe = 1;

  const IndexIVFCLIP& source_index() const { return *source_; }
  size_t layout_bytes() const;

 private:
  bool clip_enabled_ = true;
  bool vectorized_pruning_ = true;
  size_t prefetch_lookahead_ = 8;
  bool prefetch_full_block_ = true;
  std::unique_ptr<IndexIVFCLIP> source_;
  std::vector<optlayout::FloatList> lists_;
  size_t max_list_size_ = 0;
  OptLayoutSimdMode simd_mode_ = OptLayoutSimdMode::Auto;
  OptLayoutSimdMode effective_simd_mode_ = OptLayoutSimdMode::Scalar;
  OptLayoutPruningMode pruning_mode_ = OptLayoutPruningMode::Strict;
  float ad_sampling_aggressiveness_ = 1.5f;
  size_t vertical_dimensions_ = 0;
  std::unique_ptr<faiss::LinearTransform> rotation_;
  std::vector<float> pruning_ratios_;

  void rebuild_pruning_ratios();
  void search_impl(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                   faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
                   faiss::IndexIVFStats* stats) const;
};

}  // namespace vlsm
