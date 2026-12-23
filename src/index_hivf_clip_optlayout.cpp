#include "index_hivf_clip_optlayout.h"

#include <faiss/utils/Heap.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "utils/utils.h"

namespace vlsm {

IndexHIVFCLIPOptLayout::IndexHIVFCLIPOptLayout(std::unique_ptr<IndexHIVFCLIP> source,
                                               size_t requested_nprobe,
                                               bool release_original_layout,
                                               OptLayoutPruningMode pruning_mode,
                                               float ad_sampling_aggressiveness)
    : faiss::Index(source ? static_cast<faiss::idx_t>(source->d) : 0,
                   source ? source->faiss_metric_ : faiss::METRIC_L2),
      nprobe(requested_nprobe),
      source_(std::move(source)),
      pruning_mode_(pruning_mode),
      ad_sampling_aggressiveness_(ad_sampling_aggressiveness) {
  if (!source_ || !source_->src_ivf || !source_->root) {
    throw std::invalid_argument("source HIVF-CLIP index is incomplete");
  }
  if (metric_type != faiss::METRIC_L2) {
    throw std::invalid_argument("optimized layout currently supports METRIC_L2 only");
  }

  ntotal = source_->ntotal;
  is_trained = true;
  constexpr size_t kFlatCoarseWorkThreshold = 1U << 20;
  flat_coarse_fallback_ = source_->nlist * static_cast<size_t>(d) <= kFlatCoarseWorkThreshold;
  if (pruning_mode_ == OptLayoutPruningMode::ADSampling) {
    rotation_ =
        optlayout::make_pdx_rotation(static_cast<size_t>(d), kOptLayoutADSamplingSeed);
    rebuild_pruning_ratios();
  }
  leaf_lists_ = optlayout::build_lists(*source_->src_ivf, rotation_.get());
  for (const auto& list : leaf_lists_) {
    max_list_size_ = std::max(max_list_size_, list.size);
  }
  effective_simd_mode_ = resolve_optlayout_simd_mode(simd_mode_);
  if (release_original_layout) {
    optlayout::release_row_major_lists(*source_->src_ivf);
  }
}

void IndexHIVFCLIPOptLayout::set_simd_mode(OptLayoutSimdMode mode) {
  effective_simd_mode_ = resolve_optlayout_simd_mode(mode);
  simd_mode_ = mode;
}

void IndexHIVFCLIPOptLayout::set_ad_sampling_aggressiveness(float value) {
  if (!std::isfinite(value) || value < 0.0f) {
    throw std::invalid_argument("AD Sampling aggressiveness must be finite and non-negative");
  }
  ad_sampling_aggressiveness_ = value;
  if (pruning_mode_ == OptLayoutPruningMode::ADSampling) rebuild_pruning_ratios();
}

void IndexHIVFCLIPOptLayout::rebuild_pruning_ratios() {
  if (!std::isfinite(ad_sampling_aggressiveness_) || ad_sampling_aggressiveness_ < 0.0f) {
    throw std::invalid_argument("AD Sampling aggressiveness must be finite and non-negative");
  }
  pruning_ratios_.assign(static_cast<size_t>(d) + 1, 1.0f);
  for (size_t visited = 1; visited < static_cast<size_t>(d); ++visited) {
    const float correction =
        1.0f + ad_sampling_aggressiveness_ / std::sqrt(static_cast<float>(visited));
    pruning_ratios_[visited] =
        static_cast<float>(visited) / static_cast<float>(d) * correction * correction;
  }
}

std::unique_ptr<IndexHIVFCLIPOptLayout> IndexHIVFCLIPOptLayout::load_index(
    const std::string& hivf_clip_path, const std::string& ivf_clip_path, const float* xb,
    faiss::idx_t nb, size_t nprobe, bool release_original_layout,
    OptLayoutPruningMode pruning_mode, float ad_sampling_aggressiveness) {
  return std::make_unique<IndexHIVFCLIPOptLayout>(
      IndexHIVFCLIP::load_index(hivf_clip_path, ivf_clip_path, xb, nb), nprobe,
      release_original_layout, pruning_mode, ad_sampling_aggressiveness);
}

void IndexHIVFCLIPOptLayout::add(faiss::idx_t, const float*) {
  throw std::runtime_error(
      "IndexHIVFCLIPOptLayout is immutable; build the source HIVF-CLIP index first");
}

void IndexHIVFCLIPOptLayout::reset() {
  leaf_lists_.clear();
  max_list_size_ = 0;
  ntotal = 0;
  if (source_) source_->reset();
}

size_t IndexHIVFCLIPOptLayout::layout_bytes() const {
  size_t bytes = 0;
  for (const auto& list : leaf_lists_) {
    bytes += list.data.size() * sizeof(float);
    bytes += list.ids.size() * sizeof(faiss::idx_t);
    bytes += list.centroid_distances.size() * sizeof(float);
  }
  return bytes;
}

void IndexHIVFCLIPOptLayout::search(faiss::idx_t n, const float* x, faiss::idx_t k,
                                    float* distances, faiss::idx_t* labels,
                                    const faiss::SearchParameters* params) const {
  const auto* ivf_params = dynamic_cast<const faiss::IVFSearchParameters*>(params);
  if (params && !ivf_params) {
    throw std::invalid_argument("expected IVFSearchParameters");
  }
  search_impl(n, x, k, distances, labels, ivf_params, nullptr);
}

void IndexHIVFCLIPOptLayout::search(faiss::idx_t n, const float* x, faiss::idx_t k,
                                    float* distances, faiss::idx_t* labels,
                                    const faiss::IVFSearchParameters* params,
                                    faiss::IndexIVFStats* stats) const {
  search_impl(n, x, k, distances, labels, params, stats);
}

void IndexHIVFCLIPOptLayout::search_statistics(faiss::idx_t n, const float* x, faiss::idx_t k,
                                               float* distances, faiss::idx_t* labels,
                                               const faiss::IVFSearchParameters* params,
                                               faiss::IndexIVFStats* stats) const {
  if (k <= 0) throw std::invalid_argument("k must be positive");
  const size_t probe_count = std::min(params ? params->nprobe : nprobe, source_->nlist);
  if (probe_count == 0) throw std::invalid_argument("nprobe must be positive");
  const faiss::IDSelector* selector = params ? params->sel : nullptr;

  static thread_local std::vector<float> rotated_queries;
  const float* scan_queries = x;
  if (rotation_) {
    rotated_queries.resize(static_cast<size_t>(n) * d);
    rotation_->apply_noalloc(n, x, rotated_queries.data());
    scan_queries = rotated_queries.data();
  }

  faiss::idx_t total_nonleaf = 0;
  faiss::idx_t total_leaf = 0;
  faiss::idx_t total_vectors = 0;
#pragma omp parallel for reduction(+ : total_nonleaf, total_leaf, total_vectors) if (n > 1)
  for (faiss::idx_t query_index = 0; query_index < n; ++query_index) {
    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    const float* query = x + query_index * d;
    const float* scan_query = scan_queries + query_index * d;
    std::vector<float> heap_distances(k, std::numeric_limits<float>::infinity());
    std::vector<faiss::idx_t> heap_labels(k, -1);
    std::vector<float> partial_distances(max_list_size_);
    std::vector<uint32_t> pruning_positions(max_list_size_);
    faiss::heap_heapify<HeapForL2>(k, heap_distances.data(), heap_labels.data());

    utils::MinDistanceHeapWithLB queue;
    queue.emplace(0.0f, source_->root.get(), std::numeric_limits<float>::infinity());
    size_t visited_leaves = 0;
    while (visited_leaves < probe_count && !queue.empty()) {
      const auto current = queue.top();
      queue.pop();
      IVFNode* node = std::get<1>(current);
      if (!node) continue;

      if (node->isLeaf()) {
        ++visited_leaves;
        ++total_leaf;
        const auto* leaf = static_cast<const IVFLeafNode*>(node);
        if (leaf->node_id < 0 || static_cast<size_t>(leaf->node_id) >= leaf_lists_.size()) {
          continue;
        }
        const auto& list = leaf_lists_[static_cast<size_t>(leaf->node_id)];
        total_vectors += static_cast<faiss::idx_t>(list.size);
        list.scan_range(scan_query, 0, list.size, k, heap_distances.data(), heap_labels.data(),
                        partial_distances.data(), pruning_positions.data(), effective_simd_mode_,
                        selector, pruning_ratios_.empty() ? nullptr : pruning_ratios_.data());
        continue;
      }

      ++total_nonleaf;
      const auto* nonleaf = static_cast<const IVFNonLeafNode*>(node);
      if (nonleaf->children.empty()) continue;
      const bool children_are_leaves = nonleaf->children[0]->isLeaf();
      for (IVFNode* child : nonleaf->children) {
        if (!child) continue;
        const float coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, d);
        const float lambda = source_->get_lambda_by_par(child, coarse_d2);
        const float lower_bound = coarse_d2 * (1.0f - lambda * lambda);
        queue.emplace(children_are_leaves ? coarse_d2 : lower_bound, child,
                      children_are_leaves ? lower_bound : coarse_d2);
      }
    }

    faiss::heap_reorder<HeapForL2>(k, heap_distances.data(), heap_labels.data());
    std::memcpy(distances + query_index * k, heap_distances.data(),
                static_cast<size_t>(k) * sizeof(float));
    std::memcpy(labels + query_index * k, heap_labels.data(),
                static_cast<size_t>(k) * sizeof(faiss::idx_t));
  }

  if (stats) {
    auto* extended = reinterpret_cast<MyIVFStats*>(stats);
    extended->total_scan_nonleaf += total_nonleaf;
    extended->total_scan_leaf += total_leaf;
    extended->total_scanobj += total_vectors;
  }
}

void IndexHIVFCLIPOptLayout::search_flat_impl(faiss::idx_t n, const float* x, faiss::idx_t k,
                                              float* distances, faiss::idx_t* labels,
                                              const faiss::IVFSearchParameters* params,
                                              faiss::IndexIVFStats* stats) const {
  if (k <= 0) throw std::invalid_argument("k must be positive");
  const size_t probe_count = std::min(params ? params->nprobe : nprobe, source_->nlist);
  if (probe_count == 0) throw std::invalid_argument("nprobe must be positive");
  const faiss::IDSelector* selector = params ? params->sel : nullptr;

  static thread_local std::vector<faiss::idx_t> keys;
  static thread_local std::vector<float> coarse_distances;
  static thread_local std::vector<float> rotated_queries;
  keys.resize(static_cast<size_t>(n) * probe_count);
  coarse_distances.resize(static_cast<size_t>(n) * probe_count);
  source_->src_ivf->quantizer_holder->search(n, x, probe_count, coarse_distances.data(),
                                              keys.data());
  const faiss::idx_t* const keys_data = keys.data();
  const float* const coarse_data = coarse_distances.data();

  const float* scan_queries = x;
  if (rotation_) {
    rotated_queries.resize(static_cast<size_t>(n) * d);
    rotation_->apply_noalloc(n, x, rotated_queries.data());
    scan_queries = rotated_queries.data();
  }

  faiss::idx_t actual_leaf = 0;
  faiss::idx_t full_distance_vectors = 0;
#pragma omp parallel for reduction(+ : actual_leaf, full_distance_vectors) if (n > 1)
  for (faiss::idx_t query_index = 0; query_index < n; ++query_index) {
    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    static thread_local std::vector<float> heap_distances;
    static thread_local std::vector<faiss::idx_t> heap_labels;
    static thread_local std::vector<float> partial_distances;
    static thread_local std::vector<uint32_t> pruning_positions;
    heap_distances.assign(k, std::numeric_limits<float>::infinity());
    heap_labels.assign(k, -1);
    partial_distances.resize(max_list_size_);
    pruning_positions.resize(max_list_size_);
    faiss::heap_heapify<HeapForL2>(k, heap_distances.data(), heap_labels.data());

    const float* scan_query = scan_queries + query_index * d;
    const faiss::idx_t* query_keys = keys_data + query_index * probe_count;
    const float* query_coarse = coarse_data + query_index * probe_count;
    for (size_t probe = 0; probe < probe_count; ++probe) {
      const faiss::idx_t list_number = query_keys[probe];
      if (list_number < 0) continue;
      const auto& list = leaf_lists_[static_cast<size_t>(list_number)];
      if (list.size == 0) continue;

      const float coarse_d2 = query_coarse[probe];
      const float lambda = source_->src_ivf->get_lambda_by_par(coarse_d2);
      const float lower_bound = coarse_d2 * (1.0f - lambda * lambda);
      // Lambda varies by distance bucket, so lower bounds are not guaranteed
      // to remain sorted even though coarse distances are sorted.
      if (lower_bound > heap_distances[0]) continue;
      if (stats) ++actual_leaf;

      size_t begin = 0;
      size_t end = list.size;
      if (heap_labels[0] != -1) {
        const float remaining = heap_distances[0] - lower_bound;
        if (remaining <= 0.0f) continue;
        const float radius = std::sqrt(remaining);
        const float center = lambda * std::sqrt(coarse_d2);
        const float low = center - radius;
        const float high = center + radius;
        const auto& table = list.centroid_distances;
        begin = low <= 0.0f
                    ? 0
                    : static_cast<size_t>(std::upper_bound(table.begin(), table.end(), low) -
                                          table.begin());
        end = high >= table.back()
                  ? table.size()
                  : static_cast<size_t>(std::upper_bound(table.begin() + begin, table.end(), high) -
                                        table.begin());
      }

      const size_t completed_distances = list.scan_range(
          scan_query, begin, end, k, heap_distances.data(), heap_labels.data(),
          partial_distances.data(), pruning_positions.data(), effective_simd_mode_, selector,
          pruning_ratios_.empty() ? nullptr : pruning_ratios_.data());
      if (stats) full_distance_vectors += static_cast<faiss::idx_t>(completed_distances);
    }

    faiss::heap_reorder<HeapForL2>(k, heap_distances.data(), heap_labels.data());
    std::memcpy(distances + query_index * k, heap_distances.data(),
                static_cast<size_t>(k) * sizeof(float));
    std::memcpy(labels + query_index * k, heap_labels.data(),
                static_cast<size_t>(k) * sizeof(faiss::idx_t));
  }

  if (stats) {
    stats->nq += n;
    stats->nlist += actual_leaf;
    stats->ndis += full_distance_vectors;
    stats->nheap_updates += n * k;
    auto* extended = reinterpret_cast<MyIVFStats*>(stats);
    extended->actual_scan_leaf += actual_leaf;
  }
}

void IndexHIVFCLIPOptLayout::search_impl(faiss::idx_t n, const float* x, faiss::idx_t k,
                                         float* distances, faiss::idx_t* labels,
                                         const faiss::IVFSearchParameters* params,
                                         faiss::IndexIVFStats* stats) const {
  if (flat_coarse_fallback_) {
    search_flat_impl(n, x, k, distances, labels, params, stats);
    return;
  }
  if (k <= 0) throw std::invalid_argument("k must be positive");
  const size_t probe_count = std::min(params ? params->nprobe : nprobe, source_->nlist);
  if (probe_count == 0) throw std::invalid_argument("nprobe must be positive");
  const faiss::IDSelector* selector = params ? params->sel : nullptr;

  static thread_local std::vector<float> rotated_queries;
  const float* scan_queries = x;
  if (rotation_) {
    rotated_queries.resize(static_cast<size_t>(n) * d);
    rotation_->apply_noalloc(n, x, rotated_queries.data());
    scan_queries = rotated_queries.data();
  }

  faiss::idx_t actual_nonleaf = 0;
  faiss::idx_t actual_leaf = 0;
  faiss::idx_t full_distance_vectors = 0;

#pragma omp parallel for reduction(+ : actual_nonleaf, actual_leaf, full_distance_vectors) if (n > 1)
  for (faiss::idx_t query_index = 0; query_index < n; ++query_index) {
    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    const float* query = x + query_index * d;
    const float* scan_query = scan_queries + query_index * d;
    static thread_local std::vector<float> heap_distances;
    static thread_local std::vector<faiss::idx_t> heap_labels;
    static thread_local std::vector<float> leaf_distances;
    static thread_local std::vector<faiss::idx_t> leaf_labels;
    static thread_local std::vector<float> partial_distances;
    static thread_local std::vector<uint32_t> pruning_positions;
    heap_distances.assign(k, std::numeric_limits<float>::infinity());
    heap_labels.assign(k, -1);
    leaf_distances.assign(probe_count, std::numeric_limits<float>::infinity());
    leaf_labels.assign(probe_count, -1);
    partial_distances.resize(max_list_size_);
    pruning_positions.resize(max_list_size_);
    faiss::heap_heapify<HeapForL2>(k, heap_distances.data(), heap_labels.data());
    faiss::heap_heapify<HeapForL2>(probe_count, leaf_distances.data(), leaf_labels.data());

    utils::MinDistanceHeapWithLB queue;
    queue.emplace(0.0f, source_->root.get(), std::numeric_limits<float>::infinity());

    size_t visited_leaves = 0;
    while (visited_leaves < probe_count && !queue.empty()) {
      const auto current = queue.top();
      queue.pop();
      IVFNode* node = std::get<1>(current);
      if (!node) continue;

      if (node->isLeaf()) {
        ++visited_leaves;
        const auto* leaf = static_cast<const IVFLeafNode*>(node);
        if (leaf->node_id < 0 || static_cast<size_t>(leaf->node_id) >= leaf_lists_.size()) {
          continue;
        }
        const auto& list = leaf_lists_[static_cast<size_t>(leaf->node_id)];
        if (list.size == 0) continue;

        const float coarse_d2 = std::get<0>(current);
        const float lower_bound = std::get<2>(current);
        if (lower_bound > heap_distances[0]) continue;
        if (stats) ++actual_leaf;

        const float lambda = source_->get_lambda_by_par(node, coarse_d2);
        size_t begin = 0;
        size_t end = list.size;
        if (heap_labels[0] != -1) {
          const float remaining = heap_distances[0] - lower_bound;
          if (remaining <= 0.0f) continue;
          const float radius = std::sqrt(remaining);
          const float center = lambda * std::sqrt(coarse_d2);
          const float low = center - radius;
          const float high = center + radius;
          const auto& table = list.centroid_distances;
          begin = low <= 0.0f
                      ? 0
                      : static_cast<size_t>(std::upper_bound(table.begin(), table.end(), low) -
                                            table.begin());
          end =
              high >= table.back()
                  ? table.size()
                  : static_cast<size_t>(std::upper_bound(table.begin() + begin, table.end(), high) -
                                        table.begin());
        }

        const size_t completed_distances = list.scan_range(
            scan_query, begin, end, k, heap_distances.data(), heap_labels.data(),
            partial_distances.data(), pruning_positions.data(), effective_simd_mode_, selector,
            pruning_ratios_.empty() ? nullptr : pruning_ratios_.data());
        if (stats) full_distance_vectors += static_cast<faiss::idx_t>(completed_distances);
        continue;
      }

      const float node_lower_bound = std::get<0>(current);
      if (node_lower_bound > leaf_distances[0]) continue;
      if (stats) ++actual_nonleaf;

      const auto* nonleaf = static_cast<const IVFNonLeafNode*>(node);
      const auto& children = nonleaf->children;
      if (children.empty()) continue;
      const size_t child_count = children.size();
      const auto& table = nonleaf->distToCenter;

      size_t begin = 0;
      size_t end = child_count;
      if (heap_labels[0] != -1 && !table.empty()) {
        const float remaining = leaf_distances[0] - node_lower_bound;
        if (remaining <= 0.0f) continue;
        const float radius = std::sqrt(remaining);
        const float coarse_d2 = std::get<2>(current);
        const float lambda = source_->get_lambda_by_par(node, coarse_d2);
        const float center = lambda * std::sqrt(coarse_d2);
        const float low = center - radius;
        const float high = center + radius;
        begin = low <= 0.0f
                    ? 0
                    : static_cast<size_t>(std::upper_bound(table.begin(), table.end(), low) -
                                          table.begin());
        end = high >= table.back()
                  ? table.size()
                  : static_cast<size_t>(std::upper_bound(table.begin() + begin, table.end(), high) -
                                        table.begin());
      }

      const bool children_are_leaves = children[0] && children[0]->isLeaf();
      for (size_t child_index = begin; child_index < end; ++child_index) {
        IVFNode* child = children[child_index];
        if (!child) continue;
        const float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, d);
        const float child_lambda = source_->get_lambda_by_par(child, child_coarse_d2);
        const float child_lower_bound = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
        if (children_are_leaves) {
          queue.emplace(child_coarse_d2, child, child_lower_bound);
          if (child_coarse_d2 < leaf_distances[0]) {
            faiss::heap_replace_top<HeapForL2>(probe_count, leaf_distances.data(),
                                               leaf_labels.data(), child_coarse_d2, child->node_id);
          }
        } else {
          queue.emplace(child_lower_bound, child, child_coarse_d2);
        }
      }
    }

    faiss::heap_reorder<HeapForL2>(k, heap_distances.data(), heap_labels.data());
    std::memcpy(distances + query_index * k, heap_distances.data(),
                static_cast<size_t>(k) * sizeof(float));
    std::memcpy(labels + query_index * k, heap_labels.data(),
                static_cast<size_t>(k) * sizeof(faiss::idx_t));
  }

  if (stats) {
    stats->nq += n;
    stats->nlist += actual_nonleaf + actual_leaf;
    stats->ndis += full_distance_vectors;
    stats->nheap_updates += n * k;
    auto* extended = reinterpret_cast<MyIVFStats*>(stats);
    extended->actual_scan_nonleaf += actual_nonleaf;
    extended->actual_scan_leaf += actual_leaf;
  }
}

}  // namespace vlsm
