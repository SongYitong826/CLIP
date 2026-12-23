#include "index_ivf_clip_optlayout.h"

#include <faiss/utils/Heap.h>
#include <Eigen/Dense>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

#include "utils/utils.h"

namespace vlsm {

namespace {

constexpr size_t kDenseWarmupTargetDivisor = 5;
constexpr size_t kDenseWarmupSteps[] = {16, 16, 32, 32, 32, 32, 64};


std::unique_ptr<faiss::LinearTransform> make_pdx_rotation_impl(size_t dimensions, int seed) {
  std::mt19937 random(seed);
  std::normal_distribution<float> normal;
  Eigen::MatrixXf random_matrix = Eigen::MatrixXf::Zero(dimensions, dimensions);
  for (size_t row = 0; row < dimensions; ++row) {
    for (size_t column = 0; column < dimensions; ++column) {
      random_matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
          normal(random);
    }
  }

  const Eigen::HouseholderQR<Eigen::MatrixXf> qr(random_matrix);
  const Eigen::MatrixXf q = qr.householderQ() * Eigen::MatrixXf::Identity(dimensions, dimensions);
  auto rotation = std::make_unique<faiss::LinearTransform>(dimensions, dimensions, false);
  rotation->A.resize(dimensions * dimensions);
  // PDX stores Q in a row-major matrix and passes it to column-major SGEMM,
  // which applies Q^T. Faiss stores the mathematical output-by-input matrix.
  for (size_t output = 0; output < dimensions; ++output) {
    for (size_t input = 0; input < dimensions; ++input) {
      rotation->A[output * dimensions + input] =
          q(static_cast<Eigen::Index>(input), static_cast<Eigen::Index>(output));
    }
  }
  rotation->is_orthonormal = true;
  rotation->is_trained = true;
  return rotation;
}

#if defined(__GNUC__) || defined(__clang__)
#define VLSM_OPT_TARGET(features) __attribute__((target(features)))
#else
#define VLSM_OPT_TARGET(features)
#endif

bool cpu_supports_avx2() {
#if defined(__x86_64__) || defined(__i386__)
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

bool cpu_supports_avx512() {
#if defined(__x86_64__) || defined(__i386__)
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl");
#else
  return false;
#endif
}

float l2_block_scalar(const float* query, const float* vector, size_t dimensions) {
  float result = 0.0f;
  for (size_t i = 0; i < dimensions; ++i) {
    const float difference = query[i] - vector[i];
    result += difference * difference;
  }
  return result;
}

void dense_vertical_scalar(const float* query, const float* data, size_t total_vectors,
                           size_t begin, size_t count, size_t dimension_begin,
                           size_t dimension_end, float* distances) {
  for (size_t dim = dimension_begin; dim < dimension_end; ++dim) {
    const float query_value = query[dim];
    const float* column = data + dim * total_vectors + begin;
    for (size_t offset = 0; offset < count; ++offset) {
      const float difference = query_value - column[offset];
      distances[offset] += difference * difference;
    }
  }
}

VLSM_OPT_TARGET("avx2,fma")
void dense_vertical_avx2(const float* query, const float* data, size_t total_vectors, size_t begin,
                         size_t count, size_t dimension_begin, size_t dimension_end,
                         float* distances) {
  for (size_t dim = dimension_begin; dim < dimension_end; ++dim) {
    const __m256 query_value = _mm256_set1_ps(query[dim]);
    const float* column = data + dim * total_vectors + begin;
    size_t offset = 0;
    for (; offset + 8 <= count; offset += 8) {
      const __m256 difference = _mm256_sub_ps(query_value, _mm256_loadu_ps(column + offset));
      const __m256 accumulated =
          _mm256_fmadd_ps(difference, difference, _mm256_loadu_ps(distances + offset));
      _mm256_storeu_ps(distances + offset, accumulated);
    }
    for (; offset < count; ++offset) {
      const float difference = query[dim] - column[offset];
      distances[offset] += difference * difference;
    }
  }
}

VLSM_OPT_TARGET("avx512f,avx512dq,avx512vl,fma")
void dense_vertical_avx512(const float* query, const float* data, size_t total_vectors,
                           size_t begin, size_t count, size_t dimension_begin,
                           size_t dimension_end, float* distances) {
  for (size_t dim = dimension_begin; dim < dimension_end; ++dim) {
    const __m512 query_value = _mm512_set1_ps(query[dim]);
    const float* column = data + dim * total_vectors + begin;
    size_t offset = 0;
    for (; offset + 16 <= count; offset += 16) {
      const __m512 difference = _mm512_sub_ps(query_value, _mm512_loadu_ps(column + offset));
      const __m512 accumulated =
          _mm512_fmadd_ps(difference, difference, _mm512_loadu_ps(distances + offset));
      _mm512_storeu_ps(distances + offset, accumulated);
    }
    for (; offset < count; ++offset) {
      const float difference = query[dim] - column[offset];
      distances[offset] += difference * difference;
    }
  }
}

void dense_vertical(const float* query, const float* data, size_t total_vectors, size_t begin,
                    size_t count, size_t dimension_begin, size_t dimension_end, float* distances,
                    OptLayoutSimdMode mode) {
  if (mode == OptLayoutSimdMode::AVX512) {
    dense_vertical_avx512(query, data, total_vectors, begin, count, dimension_begin, dimension_end,
                          distances);
  } else if (mode == OptLayoutSimdMode::AVX2) {
    dense_vertical_avx2(query, data, total_vectors, begin, count, dimension_begin, dimension_end,
                        distances);
  } else {
    dense_vertical_scalar(query, data, total_vectors, begin, count, dimension_begin, dimension_end,
                          distances);
  }
}

inline void prefetch_horizontal_block(const float* data, size_t block_dimensions,
                                     size_t begin, const uint32_t* positions,
                                     size_t count, size_t i, size_t lookahead,
                                     bool full_block) {
  if (lookahead == 0 || lookahead >= count - i) return;
  const float* vector = data + (begin + positions[i + lookahead]) * block_dimensions;
  __builtin_prefetch(vector, 0, 3);
  if (full_block) {
    for (size_t offset = 16; offset < block_dimensions; offset += 16) {
      __builtin_prefetch(vector + offset, 0, 3);
    }
    // std::vector storage need not be cache-line aligned. Include the last
    // element so an unaligned 64-D block's trailing cache line is also fetched.
    __builtin_prefetch(vector + block_dimensions - 1, 0, 3);
  }
}

void horizontal_block_scalar(const float* query, const float* data, size_t block_dimensions,
                             size_t begin, const uint32_t* positions, size_t count,
                             float* distances, size_t lookahead, bool full_block) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_horizontal_block(data, block_dimensions, begin, positions, count, i,
                              lookahead, full_block);
    const uint32_t position = positions[i];
    distances[position] +=
        l2_block_scalar(query, data + (begin + position) * block_dimensions, block_dimensions);
  }
}

VLSM_OPT_TARGET("avx2,fma")
void horizontal_block_avx2(const float* query, const float* data, size_t block_dimensions,
                           size_t begin, const uint32_t* positions, size_t count,
                           float* distances, size_t lookahead, bool full_block) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_horizontal_block(data, block_dimensions, begin, positions, count, i,
                              lookahead, full_block);
    const uint32_t position = positions[i];
    const float* vector = data + (begin + position) * block_dimensions;
    __m256 accumulated = _mm256_setzero_ps();
    size_t dim = 0;
    for (; dim + 8 <= block_dimensions; dim += 8) {
      const __m256 difference =
          _mm256_sub_ps(_mm256_loadu_ps(query + dim), _mm256_loadu_ps(vector + dim));
      accumulated = _mm256_fmadd_ps(difference, difference, accumulated);
    }
    const __m128 low = _mm256_castps256_ps128(accumulated);
    const __m128 high = _mm256_extractf128_ps(accumulated, 1);
    __m128 sum_vec = _mm_add_ps(low, high);
    sum_vec = _mm_hadd_ps(sum_vec, sum_vec);
    sum_vec = _mm_hadd_ps(sum_vec, sum_vec);
    float sum = _mm_cvtss_f32(sum_vec);
    for (; dim < block_dimensions; ++dim) {
      const float difference = query[dim] - vector[dim];
      sum += difference * difference;
    }
    distances[position] += sum;
  }
}

VLSM_OPT_TARGET("avx512f,avx512dq,avx512vl,fma")
void horizontal_block_avx512(const float* query, const float* data, size_t block_dimensions,
                             size_t begin, const uint32_t* positions, size_t count,
                             float* distances, size_t lookahead, bool full_block) {
  for (size_t i = 0; i < count; ++i) {
    prefetch_horizontal_block(data, block_dimensions, begin, positions, count, i,
                              lookahead, full_block);
    const uint32_t position = positions[i];
    const float* vector = data + (begin + position) * block_dimensions;
    __m512 accumulated = _mm512_setzero_ps();
    size_t dim = 0;
    for (; dim + 16 <= block_dimensions; dim += 16) {
      const __m512 difference =
          _mm512_sub_ps(_mm512_loadu_ps(query + dim), _mm512_loadu_ps(vector + dim));
      accumulated = _mm512_fmadd_ps(difference, difference, accumulated);
    }
    float sum = _mm512_reduce_add_ps(accumulated);
    for (; dim < block_dimensions; ++dim) {
      const float difference = query[dim] - vector[dim];
      sum += difference * difference;
    }
    distances[position] += sum;
  }
}

void horizontal_block(const float* query, const float* data, size_t block_dimensions, size_t begin,
                      const uint32_t* positions, size_t count, float* distances,
                      OptLayoutSimdMode mode, size_t lookahead, bool full_block) {
  if (mode == OptLayoutSimdMode::AVX512) {
    horizontal_block_avx512(query, data, block_dimensions, begin, positions, count,
                            distances, lookahead, full_block);
  } else if (mode == OptLayoutSimdMode::AVX2) {
    horizontal_block_avx2(query, data, block_dimensions, begin, positions, count,
                          distances, lookahead, full_block);
  } else {
    horizontal_block_scalar(query, data, block_dimensions, begin, positions, count,
                            distances, lookahead, full_block);
  }
}

VLSM_OPT_TARGET("avx2,fma")
void vertical_gather_avx2(const float* query, const float* data, size_t total_vectors,
                          size_t dimensions, const uint32_t* positions, size_t count,
                          float* distances) {
  for (size_t dim = 0; dim < dimensions; ++dim) {
    const __m256 query_value = _mm256_set1_ps(query[dim]);
    const float* column = data + dim * total_vectors;
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
      const __m256i indices = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(positions + i));
      const __m256 values = _mm256_i32gather_ps(column, indices, 4);
      const __m256 difference = _mm256_sub_ps(query_value, values);
      __m256 accumulated = _mm256_i32gather_ps(distances, indices, 4);
      accumulated = _mm256_fmadd_ps(difference, difference, accumulated);
      alignas(32) float lanes[8];
      alignas(32) uint32_t index_lanes[8];
      _mm256_store_ps(lanes, accumulated);
      _mm256_store_si256(reinterpret_cast<__m256i*>(index_lanes), indices);
      for (size_t lane = 0; lane < 8; ++lane) distances[index_lanes[lane]] = lanes[lane];
    }
    for (; i < count; ++i) {
      const uint32_t position = positions[i];
      const float difference = query[dim] - column[position];
      distances[position] += difference * difference;
    }
  }
}

VLSM_OPT_TARGET("avx512f,avx512dq,avx512vl,fma")
void vertical_gather_avx512(const float* query, const float* data, size_t total_vectors,
                            size_t dimensions, const uint32_t* positions, size_t count,
                            float* distances) {
  for (size_t dim = 0; dim < dimensions; ++dim) {
    const __m512 query_value = _mm512_set1_ps(query[dim]);
    const float* column = data + dim * total_vectors;
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
      const __m512i indices = _mm512_loadu_si512(reinterpret_cast<const void*>(positions + i));
      const __m512 values = _mm512_i32gather_ps(indices, column, 4);
      const __m512 difference = _mm512_sub_ps(query_value, values);
      __m512 accumulated = _mm512_i32gather_ps(indices, distances, 4);
      accumulated = _mm512_fmadd_ps(difference, difference, accumulated);
      _mm512_i32scatter_ps(distances, indices, accumulated, 4);
    }
    for (; i < count; ++i) {
      const uint32_t position = positions[i];
      const float difference = query[dim] - column[position];
      distances[position] += difference * difference;
    }
  }
}

void vertical_gather_scalar(const float* query, const float* data, size_t total_vectors,
                            size_t dimensions, const uint32_t* positions, size_t count,
                            float* distances) {
  for (size_t dim = 0; dim < dimensions; ++dim) {
    const float* column = data + dim * total_vectors;
    for (size_t i = 0; i < count; ++i) {
      const uint32_t position = positions[i];
      const float difference = query[dim] - column[position];
      distances[position] += difference * difference;
    }
  }
}

void vertical_gather(const float* query, const float* data, size_t total_vectors, size_t dimensions,
                     const uint32_t* positions, size_t count, float* distances,
                     OptLayoutSimdMode mode) {
  if (mode == OptLayoutSimdMode::AVX512) {
    vertical_gather_avx512(query, data, total_vectors, dimensions, positions, count, distances);
  } else if (mode == OptLayoutSimdMode::AVX2) {
    vertical_gather_avx2(query, data, total_vectors, dimensions, positions, count, distances);
  } else {
    vertical_gather_scalar(query, data, total_vectors, dimensions, positions, count, distances);
  }
}

// Compact survivors in place, preserving their order and the scalar predicate.
// Every input vector is loaded before its survivors overwrite earlier slots.
VLSM_OPT_TARGET("avx512f,avx512dq,avx512vl,fma")
size_t prune_positions_avx512(uint32_t* positions, size_t count,
                             const float* distances, float threshold) {
  const __m512 limit = _mm512_set1_ps(threshold);
  size_t output = 0;
  size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m512i indices =
        _mm512_loadu_si512(reinterpret_cast<const void*>(positions + i));
    const __m512 values = _mm512_i32gather_ps(indices, distances, 4);
    const __mmask16 keep = _mm512_cmp_ps_mask(values, limit, _CMP_LT_OQ);
    _mm512_mask_compressstoreu_epi32(positions + output, keep, indices);
    output += static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(keep)));
  }
  for (; i < count; ++i) {
    const uint32_t position = positions[i];
    if (distances[position] < threshold) positions[output++] = position;
  }
  return output;
}

}  // namespace

const char* optlayout_simd_mode_name(OptLayoutSimdMode mode) {
  switch (mode) {
    case OptLayoutSimdMode::Auto:
      return "auto";
    case OptLayoutSimdMode::Scalar:
      return "scalar";
    case OptLayoutSimdMode::AVX2:
      return "avx2";
    case OptLayoutSimdMode::AVX512:
      return "avx512";
  }
  return "unknown";
}

bool optlayout_simd_mode_supported(OptLayoutSimdMode mode) {
  if (mode == OptLayoutSimdMode::Auto || mode == OptLayoutSimdMode::Scalar) return true;
  return mode == OptLayoutSimdMode::AVX2 ? cpu_supports_avx2() : cpu_supports_avx512();
}

OptLayoutSimdMode resolve_optlayout_simd_mode(OptLayoutSimdMode mode) {
  if (mode != OptLayoutSimdMode::Auto) {
    if (!optlayout_simd_mode_supported(mode)) {
      throw std::invalid_argument(std::string("unsupported SIMD mode: ") +
                                  optlayout_simd_mode_name(mode));
    }
    return mode;
  }
  if (cpu_supports_avx512()) return OptLayoutSimdMode::AVX512;
  if (cpu_supports_avx2()) return OptLayoutSimdMode::AVX2;
  return OptLayoutSimdMode::Scalar;
}

const char* optlayout_pruning_mode_name(OptLayoutPruningMode mode) {
  switch (mode) {
    case OptLayoutPruningMode::Strict:
      return "strict";
    case OptLayoutPruningMode::ADSampling:
      return "adsampling";
  }
  return "unknown";
}

namespace optlayout {


std::unique_ptr<faiss::LinearTransform> make_pdx_rotation(size_t dimensions, int seed) {
  return make_pdx_rotation_impl(dimensions, seed);
}

DimensionSplit get_dimension_split(size_t d) {
  if (d <= kHorizontalBlockDimensions) return {d, 0};

  const double horizontal_ratio = d <= 128 ? 0.25 : 0.75;
  size_t horizontal = static_cast<size_t>(static_cast<double>(d) * horizontal_ratio);
  horizontal = ((horizontal + kHorizontalBlockDimensions / 2) / kHorizontalBlockDimensions) *
               kHorizontalBlockDimensions;
  if (horizontal >= d) horizontal = kHorizontalBlockDimensions;
  return {d - horizontal, horizontal};
}

void FloatList::build(const float* row_major_codes, const faiss::idx_t* source_ids,
                      const float* source_centroid_distances, size_t list_size, size_t d,
                      size_t vertical_dimensions_override) {
  if (vertical_dimensions_override > d) {
    throw std::invalid_argument("vertical dimensions must not exceed the vector dimension");
  }
  size = list_size;
  dimensions = d;
  vertical_dimensions = vertical_dimensions_override ? vertical_dimensions_override
                                                     : get_dimension_split(d).vertical_dimensions;
  data.resize(size * dimensions);
  ids.assign(source_ids, source_ids + size);
  centroid_distances.assign(source_centroid_distances, source_centroid_distances + size);

  for (size_t dim = 0; dim < vertical_dimensions; ++dim) {
    float* output = data.data() + dim * size;
    for (size_t vector = 0; vector < size; ++vector) {
      output[vector] = row_major_codes[vector * dimensions + dim];
    }
  }

  float* horizontal_output = data.data() + vertical_dimensions * size;
  for (size_t block = vertical_dimensions; block < dimensions;
       block += kHorizontalBlockDimensions) {
    const size_t block_dimensions = std::min(kHorizontalBlockDimensions, dimensions - block);
    for (size_t vector = 0; vector < size; ++vector) {
      std::memcpy(horizontal_output + vector * block_dimensions,
                  row_major_codes + vector * dimensions + block, block_dimensions * sizeof(float));
    }
    horizontal_output += size * block_dimensions;
  }
}

size_t FloatList::scan_range(const float* query, size_t begin, size_t end, faiss::idx_t k,
                             float* heap_distances, faiss::idx_t* heap_labels,
                             float* partial_distances, uint32_t* pruning_positions,
                             OptLayoutSimdMode simd_mode, const faiss::IDSelector* selector,
                             const float* pruning_ratios,
                             size_t* distance_component_evaluations,
                             bool vectorized_pruning, size_t prefetch_lookahead,
                             bool prefetch_full_block) const {
  using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
  begin = std::min(begin, size);
  end = std::min(end, size);
  if (begin >= end) return 0;

  const size_t count = end - begin;
  size_t component_evaluations = 0;
  std::fill(partial_distances, partial_distances + count, 0.0f);

  // Initialize the heap from complete distances before enabling pruning.
  if (heap_labels[0] == -1) {
    dense_vertical(query, data.data(), size, begin, count, 0, vertical_dimensions,
                   partial_distances, simd_mode);
    component_evaluations += count * vertical_dimensions;
    const float* horizontal = data.data() + vertical_dimensions * size;
    size_t full_distance_count = 0;
    for (size_t offset = 0; offset < count; ++offset) {
      const size_t vector = begin + offset;
      if (selector && !selector->is_member(ids[vector])) {
        partial_distances[offset] = std::numeric_limits<float>::infinity();
        continue;
      }
      pruning_positions[full_distance_count++] = static_cast<uint32_t>(offset);
    }
    // Traverse one horizontal block at a time, matching the physical layout.
    // Each vector still accumulates the same blocks in the same order.
    for (size_t query_offset = vertical_dimensions; query_offset < dimensions;
         query_offset += kHorizontalBlockDimensions) {
      const size_t block_dimensions =
          std::min(kHorizontalBlockDimensions, dimensions - query_offset);
      horizontal_block(query + query_offset, horizontal, block_dimensions, begin, pruning_positions,
                       full_distance_count, partial_distances, simd_mode, prefetch_lookahead,
                       prefetch_full_block);
      horizontal += size * block_dimensions;
    }
    component_evaluations += full_distance_count * (dimensions - vertical_dimensions);
    const size_t candidates = std::min<size_t>(k, full_distance_count);
    std::partial_sort(pruning_positions, pruning_positions + candidates,
                      pruning_positions + full_distance_count,
                      [partial_distances](uint32_t lhs, uint32_t rhs) {
                        return partial_distances[lhs] < partial_distances[rhs];
                      });
    for (size_t i = 0; i < candidates; ++i) {
      const size_t offset = pruning_positions[i];
      if (!(partial_distances[offset] < heap_distances[0])) continue;
      faiss::heap_replace_top<HeapForL2>(k, heap_distances, heap_labels, partial_distances[offset],
                                         ids[begin + offset]);
    }
    if (distance_component_evaluations) {
      *distance_component_evaluations += component_evaluations;
    }
    return full_distance_count;
  }

  size_t active_count = 0;
  for (size_t offset = 0; offset < count; ++offset) {
    const size_t vector = begin + offset;
    if (!selector || selector->is_member(ids[vector])) {
      if (offset > std::numeric_limits<uint32_t>::max()) {
        throw std::overflow_error("optimized layout list is too large for SIMD gather offsets");
      }
      pruning_positions[active_count++] = static_cast<uint32_t>(offset);
    }
  }
  if (active_count == 0) return 0;

  auto prune_positions = [&](size_t visited_dimensions) {
    size_t output = 0;
    const float threshold = heap_distances[0] *
                            (pruning_ratios ? pruning_ratios[visited_dimensions] : 1.0f);
    if (vectorized_pruning && simd_mode == OptLayoutSimdMode::AVX512) {
      active_count = prune_positions_avx512(pruning_positions, active_count,
                                           partial_distances, threshold);
      return;
    }
    for (size_t i = 0; i < active_count; ++i) {
      const uint32_t position = pruning_positions[i];
      if (partial_distances[position] < threshold) pruning_positions[output++] = position;
    }
    active_count = output;
  };

  // Dense column scans are substantially cheaper than sparse gathers while most
  // candidates are still alive. Keep extending the dense prefix until at least
  // 80% of the range has been pruned, or the vertical prefix is exhausted.
  // This is an exact optimization: every pruning decision still compares an
  // accumulated lower bound with the current full-distance heap threshold.
  size_t current_vertical = 0;
  size_t full_distance_count = 0;
  size_t warmup_step = 0;
  const size_t sparse_target = std::max<size_t>(1, count / kDenseWarmupTargetDivisor);
  while (active_count > sparse_target && current_vertical < vertical_dimensions) {
    const size_t step = kDenseWarmupSteps[std::min(
        warmup_step, std::size(kDenseWarmupSteps) - size_t{1})];
    const size_t next_vertical = std::min(current_vertical + step, vertical_dimensions);
    if (next_vertical == dimensions) full_distance_count += count;
    dense_vertical(query, data.data(), size, begin, count, current_vertical, next_vertical,
                   partial_distances, simd_mode);
    component_evaluations += count * (next_vertical - current_vertical);
    current_vertical = next_vertical;
    ++warmup_step;
    prune_positions(current_vertical);
  }

  const float* horizontal = data.data() + vertical_dimensions * size;
  size_t query_offset = vertical_dimensions;
  while (active_count && query_offset < dimensions) {
    const size_t block_dimensions = std::min(kHorizontalBlockDimensions, dimensions - query_offset);
    const size_t evaluated_count = active_count;
    horizontal_block(query + query_offset, horizontal, block_dimensions, begin, pruning_positions,
                     active_count, partial_distances, simd_mode,
                     prefetch_lookahead, prefetch_full_block);
    component_evaluations += evaluated_count * block_dimensions;
    horizontal += size * block_dimensions;
    query_offset += block_dimensions;
    if (current_vertical == vertical_dimensions && query_offset == dimensions) {
      full_distance_count += evaluated_count;
    }
    prune_positions(current_vertical + query_offset - vertical_dimensions);
  }

  while (active_count && current_vertical < vertical_dimensions) {
    const size_t next_vertical = std::min(current_vertical + size_t{16}, vertical_dimensions);
    const size_t evaluated_count = active_count;
    vertical_gather(query + current_vertical, data.data() + current_vertical * size + begin, size,
                    next_vertical - current_vertical, pruning_positions, active_count,
                    partial_distances, simd_mode);
    component_evaluations += evaluated_count * (next_vertical - current_vertical);
    current_vertical = next_vertical;
    if (current_vertical == vertical_dimensions) full_distance_count += evaluated_count;
    prune_positions(current_vertical + dimensions - vertical_dimensions);
  }

  for (size_t i = 0; i < active_count; ++i) {
    const uint32_t position = pruning_positions[i];
    const size_t vector = begin + position;
    if (partial_distances[position] < heap_distances[0]) {
      faiss::heap_replace_top<HeapForL2>(k, heap_distances, heap_labels,
                                         partial_distances[position], ids[vector]);
    }
  }
  if (distance_component_evaluations) {
    *distance_component_evaluations += component_evaluations;
  }
  return full_distance_count;
}

std::vector<FloatList> build_lists(const IndexIVFCLIP& source,
                                   const faiss::LinearTransform* rotation,
                                   size_t vertical_dimensions_override) {
  std::vector<FloatList> result(source.nlist);
  if (vertical_dimensions_override > static_cast<size_t>(source.d)) {
    throw std::invalid_argument("vertical dimensions must not exceed the vector dimension");
  }
  std::vector<float> rotated_codes;
  for (size_t list = 0; list < source.nlist; ++list) {
    const size_t list_size = source.invlists->list_size(list);
    if (list_size == 0) continue;
    const float* codes = reinterpret_cast<const float*>(source.invlists->get_codes(list));
    if (rotation) {
      rotated_codes.resize(list_size * source.d);
      rotation->apply_noalloc(static_cast<faiss::idx_t>(list_size), codes, rotated_codes.data());
      codes = rotated_codes.data();
    }
    result[list].build(codes, source.invlists->get_ids(list), source.dists_[list].data(), list_size,
                       source.d, vertical_dimensions_override);
  }
  return result;
}

void release_row_major_lists(IndexIVFCLIP& source) {
  if (auto* arrays = dynamic_cast<faiss::ArrayInvertedLists*>(source.invlists)) {
    for (size_t list = 0; list < arrays->nlist; ++list) {
      arrays->codes[list] = {};
      arrays->ids[list] = {};
    }
  } else {
    source.invlists->reset();
  }
  source.dists_.clear();
  source.dists_.shrink_to_fit();
}

}  // namespace optlayout

IndexIVFCLIPOptLayout::IndexIVFCLIPOptLayout(std::unique_ptr<IndexIVFCLIP> source,
                                             bool release_original_layout,
                                             OptLayoutPruningMode pruning_mode,
                                             float ad_sampling_aggressiveness,
                                             size_t vertical_dimensions_override)
    : faiss::Index(source ? source->d : 0, source ? source->metric_type : faiss::METRIC_L2),
      source_(std::move(source)),
      pruning_mode_(pruning_mode),
      ad_sampling_aggressiveness_(ad_sampling_aggressiveness) {
  if (!source_) throw std::invalid_argument("source IVF-CLIP index is null");
  if (metric_type != faiss::METRIC_L2) {
    throw std::invalid_argument("optimized layout currently supports METRIC_L2 only");
  }
  if (vertical_dimensions_override > static_cast<size_t>(d)) {
    throw std::invalid_argument("vertical dimensions must not exceed the vector dimension");
  }

  // A short dense prefix avoids sparse completion across hundreds of columns
  // for high-dimensional ADSampling searches. Strict searches retain the PDX
  // reference split; callers can explicitly select that split for ADSampling.
  vertical_dimensions_ = optlayout::get_dimension_split(d).vertical_dimensions;
  if (pruning_mode_ == OptLayoutPruningMode::ADSampling && d >= 1024) {
    vertical_dimensions_ = 32;
  }
  if (vertical_dimensions_override) vertical_dimensions_ = vertical_dimensions_override;

  ntotal = source_->ntotal;
  is_trained = source_->is_trained;
  nprobe = source_->nprobe;
  if (pruning_mode_ == OptLayoutPruningMode::ADSampling) {
    rotation_ =
        optlayout::make_pdx_rotation(static_cast<size_t>(d), kOptLayoutADSamplingSeed);
    rebuild_pruning_ratios();
  }
  lists_ = optlayout::build_lists(*source_, rotation_.get(), vertical_dimensions_);
  for (const auto& list : lists_) max_list_size_ = std::max(max_list_size_, list.size);
  effective_simd_mode_ = resolve_optlayout_simd_mode(simd_mode_);
  if (release_original_layout) optlayout::release_row_major_lists(*source_);
}

std::unique_ptr<IndexIVFCLIPOptLayout> IndexIVFCLIPOptLayout::load_index(
    const std::string& ivf_clip_path, const float* xb, faiss::idx_t nb,
    bool release_original_layout, OptLayoutPruningMode pruning_mode,
    float ad_sampling_aggressiveness, size_t vertical_dimensions_override) {
  return std::make_unique<IndexIVFCLIPOptLayout>(
      IndexIVFCLIP::load_index(ivf_clip_path, xb, nb), release_original_layout, pruning_mode,
      ad_sampling_aggressiveness, vertical_dimensions_override);
}

void IndexIVFCLIPOptLayout::add(faiss::idx_t, const float*) {
  throw std::runtime_error(
      "IndexIVFCLIPOptLayout is immutable; build the source IVF-CLIP index first");
}

void IndexIVFCLIPOptLayout::set_simd_mode(OptLayoutSimdMode mode) {
  effective_simd_mode_ = resolve_optlayout_simd_mode(mode);
  simd_mode_ = mode;
}

void IndexIVFCLIPOptLayout::set_ad_sampling_aggressiveness(float value) {
  if (!std::isfinite(value) || value < 0.0f) {
    throw std::invalid_argument("AD Sampling aggressiveness must be finite and non-negative");
  }
  ad_sampling_aggressiveness_ = value;
  if (pruning_mode_ == OptLayoutPruningMode::ADSampling) rebuild_pruning_ratios();
}

void IndexIVFCLIPOptLayout::rebuild_pruning_ratios() {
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

void IndexIVFCLIPOptLayout::reset() {
  lists_.clear();
  max_list_size_ = 0;
  ntotal = 0;
  if (source_) source_->reset();
}

size_t IndexIVFCLIPOptLayout::layout_bytes() const {
  size_t bytes = 0;
  for (const auto& list : lists_) {
    bytes += list.data.size() * sizeof(float);
    bytes += list.ids.size() * sizeof(faiss::idx_t);
    bytes += list.centroid_distances.size() * sizeof(float);
  }
  return bytes;
}

void IndexIVFCLIPOptLayout::search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::SearchParameters* params) const {
  const auto* ivf_params = dynamic_cast<const faiss::IVFSearchParameters*>(params);
  if (params && !ivf_params) {
    throw std::invalid_argument("expected IVFSearchParameters");
  }
  search_impl(n, x, k, distances, labels, ivf_params, nullptr);
}

void IndexIVFCLIPOptLayout::search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                                   faiss::idx_t* labels, const faiss::IVFSearchParameters* params,
                                   faiss::IndexIVFStats* stats) const {
  search_impl(n, x, k, distances, labels, params, stats);
}

void IndexIVFCLIPOptLayout::search_impl(faiss::idx_t n, const float* x, faiss::idx_t k,
                                        float* distances, faiss::idx_t* labels,
                                        const faiss::IVFSearchParameters* params,
                                        faiss::IndexIVFStats* stats) const {
  if (k <= 0) throw std::invalid_argument("k must be positive");
  const size_t probe_count =
      std::min(params ? params->nprobe : nprobe, static_cast<size_t>(source_->nlist));
  if (probe_count == 0) throw std::invalid_argument("nprobe must be positive");
  const faiss::IDSelector* selector = params ? params->sel : nullptr;

  static thread_local std::vector<faiss::idx_t> keys;
  static thread_local std::vector<float> coarse_distances;
  keys.resize(static_cast<size_t>(n) * probe_count);
  coarse_distances.resize(static_cast<size_t>(n) * probe_count);
  const auto coarse_start =
      stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  source_->quantizer_holder->search(n, x, probe_count, coarse_distances.data(), keys.data());
  const double coarse_time_ms =
      stats ? utils::ms_elapsed(coarse_start, std::chrono::steady_clock::now()) : 0.0;
  static thread_local std::vector<float> rotated_queries;
  const float* scan_queries = x;
  if (rotation_) {
    rotated_queries.resize(static_cast<size_t>(n) * d);
    rotation_->apply_noalloc(n, x, rotated_queries.data());
    scan_queries = rotated_queries.data();
  }
  // `keys` and `coarse_distances` are TLS scratch owned by the calling thread.
  // OpenMP workers have different, empty TLS instances, so capture ordinary
  // pointers before entering the parallel region and share those pointers.
  const faiss::idx_t* const keys_data = keys.data();
  const float* const coarse_distances_data = coarse_distances.data();

  faiss::idx_t actual_lists = 0;
  faiss::idx_t total_vectors = 0;
  faiss::idx_t clip_vectors = 0;
  faiss::idx_t full_distance_vectors = 0;
  size_t distance_component_evaluations = 0;
  double exact_distance_time_ms = 0.0;
  double pruning_time_ms = 0.0;
#pragma omp parallel for reduction(+ : actual_lists, total_vectors, clip_vectors, full_distance_vectors, distance_component_evaluations, exact_distance_time_ms, pruning_time_ms) if (n > 1)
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

    const float* query = scan_queries + query_index * d;
    const faiss::idx_t* query_keys = keys_data + query_index * probe_count;
    const float* query_coarse = coarse_distances_data + query_index * probe_count;
    double query_exact_time_ms = 0.0;
    double query_pruning_time_ms = 0.0;

    if (stats) {
      for (size_t probe = 0; probe < probe_count; ++probe) {
        const faiss::idx_t list_number = query_keys[probe];
        if (list_number >= 0) {
          total_vectors +=
              static_cast<faiss::idx_t>(lists_[static_cast<size_t>(list_number)].size);
        }
      }
    }

    for (size_t probe = 0; probe < probe_count; ++probe) {
      const auto pruning_start =
          stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      const faiss::idx_t list_number = query_keys[probe];
      if (list_number < 0) {
        if (stats)
          query_pruning_time_ms +=
              utils::ms_elapsed(pruning_start, std::chrono::steady_clock::now());
        continue;
      }
      const auto& list = lists_[static_cast<size_t>(list_number)];
      if (list.size == 0) {
        if (stats)
          query_pruning_time_ms +=
              utils::ms_elapsed(pruning_start, std::chrono::steady_clock::now());
        continue;
      }

      const float coarse_d2 = query_coarse[probe];
      const float lambda = clip_enabled_ ? source_->get_lambda_by_par(coarse_d2) : 1.0f;
      const float lower_bound = clip_enabled_ ? coarse_d2 * (1.0f - lambda * lambda) : 0.0f;
      if (lower_bound > heap_distances[0]) {
        if (stats)
          query_pruning_time_ms +=
              utils::ms_elapsed(pruning_start, std::chrono::steady_clock::now());
        // Coarse distances are sorted, but lambda varies by distance bucket, so
        // CLIP lower bounds are not necessarily monotonic across probed lists.
        continue;
      }
      if (stats) ++actual_lists;

      size_t begin = 0;
      size_t end = list.size;
      if (clip_enabled_ && heap_labels[0] != -1) {
        const float remaining = heap_distances[0] - lower_bound;
        if (remaining <= 0.0f) {
          if (stats)
            query_pruning_time_ms +=
                utils::ms_elapsed(pruning_start, std::chrono::steady_clock::now());
          continue;
        }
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

      if (stats)
        query_pruning_time_ms += utils::ms_elapsed(pruning_start, std::chrono::steady_clock::now());
      const auto exact_start =
          stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      if (stats) clip_vectors += static_cast<faiss::idx_t>(end - begin);
      size_t list_component_evaluations = 0;
      const size_t completed_distances = list.scan_range(
          query, begin, end, k, heap_distances.data(), heap_labels.data(), partial_distances.data(),
          pruning_positions.data(), effective_simd_mode_, selector,
          pruning_ratios_.empty() ? nullptr : pruning_ratios_.data(),
          stats ? &list_component_evaluations : nullptr, vectorized_pruning_,
          prefetch_lookahead_, prefetch_full_block_);
      if (stats) {
        full_distance_vectors += static_cast<faiss::idx_t>(completed_distances);
        distance_component_evaluations += list_component_evaluations;
      }
      if (stats)
        query_exact_time_ms += utils::ms_elapsed(exact_start, std::chrono::steady_clock::now());
    }

    exact_distance_time_ms += query_exact_time_ms;
    pruning_time_ms += query_pruning_time_ms;

    faiss::heap_reorder<HeapForL2>(k, heap_distances.data(), heap_labels.data());
    std::memcpy(distances + query_index * k, heap_distances.data(),
                static_cast<size_t>(k) * sizeof(float));
    std::memcpy(labels + query_index * k, heap_labels.data(),
                static_cast<size_t>(k) * sizeof(faiss::idx_t));
  }

  if (stats) {
    stats->nq += n;
    stats->nlist += actual_lists;
    stats->ndis += full_distance_vectors;
    stats->nheap_updates += n * k;
    auto* extended = reinterpret_cast<MyIVFStats*>(stats);
    extended->total_scanlist += probe_count * static_cast<size_t>(n);
    extended->total_scanobj += total_vectors;
    extended->clip_scanobj += clip_vectors;
    extended->distance_component_evaluations += distance_component_evaluations;
    extended->coarse_quantization_time_ms += coarse_time_ms;
    extended->exact_distance_time_ms += exact_distance_time_ms;
    extended->pruning_time_ms += pruning_time_ms;
  }
}

}  // namespace vlsm
