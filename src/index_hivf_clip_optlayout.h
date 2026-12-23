#pragma once

#include <faiss/Index.h>
#include <faiss/IndexIVF.h>

#include <memory>
#include <string>
#include <vector>

#include "index_hivf_clip.h"
#include "index_ivf_clip_optlayout.h"

namespace vlsm {

class IndexHIVFCLIPOptLayout : public faiss::Index {
 public:
  explicit IndexHIVFCLIPOptLayout(std::unique_ptr<IndexHIVFCLIP> source, size_t nprobe = 1,
                                  bool release_original_layout = true,
                                  OptLayoutPruningMode pruning_mode =
                                      OptLayoutPruningMode::Strict,
                                  float ad_sampling_aggressiveness = 1.5f);

  static std::unique_ptr<IndexHIVFCLIPOptLayout> load_index(const std::string& hivf_clip_path,
                                                            const std::string& ivf_clip_path,
                                                            const float* xb, faiss::idx_t nb,
                                                            size_t nprobe = 1,
                                                            bool release_original_layout = true,
                                                            OptLayoutPruningMode pruning_mode =
                                                                OptLayoutPruningMode::Strict,
                                                            float ad_sampling_aggressiveness = 1.5f);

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
  void set_ad_sampling_aggressiveness(float value);

  // For small centroid vocabularies a flat SIMD coarse pass is faster than
  // thousands of hierarchy priority-queue operations. The leaf-level CLIP and
  // AD Sampling scans remain unchanged.
  void set_flat_coarse_fallback(bool enabled) { flat_coarse_fallback_ = enabled; }
  bool flat_coarse_fallback() const { return flat_coarse_fallback_; }

  // Baseline traversal without CLIP node/list pruning. This mirrors the
  // statistics pass used by test_hivf_clip while reading vectors from the
  // optimized layout.
  void search_statistics(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                         faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
                         faiss::IndexIVFStats* stats) const;

  size_t nprobe = 1;

  const IndexHIVFCLIP& source_index() const { return *source_; }
  size_t layout_bytes() const;

 private:
  std::unique_ptr<IndexHIVFCLIP> source_;
  std::vector<optlayout::FloatList> leaf_lists_;
  size_t max_list_size_ = 0;
  OptLayoutSimdMode simd_mode_ = OptLayoutSimdMode::Auto;
  OptLayoutSimdMode effective_simd_mode_ = OptLayoutSimdMode::Scalar;
  OptLayoutPruningMode pruning_mode_ = OptLayoutPruningMode::Strict;
  float ad_sampling_aggressiveness_ = 1.5f;
  std::unique_ptr<faiss::LinearTransform> rotation_;
  std::vector<float> pruning_ratios_;
  bool flat_coarse_fallback_ = false;

  void rebuild_pruning_ratios();
  void search_flat_impl(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                        faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
                        faiss::IndexIVFStats* stats) const;
  void search_impl(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                   faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
                   faiss::IndexIVFStats* stats) const;
};

}  // namespace vlsm
