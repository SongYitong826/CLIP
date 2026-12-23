#include <faiss/IndexFlat.h>
#include <faiss/utils/Heap.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include "index_hivf_clip_optlayout.h"
#include "index_ivf_clip_optlayout.h"

namespace {

struct TestData {
  std::vector<float> base;
  std::vector<float> queries;
};

TestData make_data(size_t d, size_t nb, size_t nq) {
  std::mt19937 random(12345 + static_cast<unsigned>(d));
  std::uniform_real_distribution<float> values(-10.0f, 10.0f);
  TestData data;
  data.base.resize(nb * d);
  data.queries.resize(nq * d);
  for (float& value : data.base) value = values(random);
  for (float& value : data.queries) value = values(random);
  return data;
}

std::unique_ptr<vlsm::IndexIVFCLIP> make_ivf(size_t d, const std::vector<float>& base) {
  auto quantizer = std::make_unique<faiss::IndexFlatL2>(d);
  std::vector<float> centroid(d, 0.0f);
  quantizer->add(1, centroid.data());
  auto index = std::make_unique<vlsm::IndexIVFCLIP>(std::move(quantizer), d, 1, faiss::METRIC_L2);
  index->is_trained = true;
  index->nprobe = 1;
  index->N = 1;
  index->minDist = 0.0f;
  index->step = 1.0e30f;
  index->lambdas.assign(1, 1.0f);
  index->add(static_cast<faiss::idx_t>(base.size() / d), base.data());
  return index;
}

std::unique_ptr<vlsm::IndexHIVFCLIP> make_hivf(size_t d, const std::vector<float>& base) {
  auto hierarchy = std::make_unique<vlsm::IndexHIVFCLIP>(d, faiss::METRIC_L2);
  hierarchy->nlist = 1;
  hierarchy->nprobe = 1;
  hierarchy->ntotal = static_cast<faiss::idx_t>(base.size() / d);
  hierarchy->height = 1;
  hierarchy->src_ivf = make_ivf(d, base);
  hierarchy->root = std::make_unique<vlsm::IVFRootNode>(1, d);

  const auto* quantizer =
      dynamic_cast<const faiss::IndexFlat*>(hierarchy->src_ivf->quantizer_holder.get());
  const size_t list_size = hierarchy->src_ivf->invlists->list_size(0);
  auto* leaf = new vlsm::IVFLeafNode(
      0, list_size, quantizer->get_xb(), hierarchy->src_ivf->invlists->get_ids(0),
      reinterpret_cast<const float*>(hierarchy->src_ivf->invlists->get_codes(0)),
      hierarchy->src_ivf->dists_[0].data(), &hierarchy->src_ivf->lambdas);
  leaf->minDist = hierarchy->src_ivf->minDist;
  leaf->step = hierarchy->src_ivf->step;
  leaf->N = hierarchy->src_ivf->N;
  hierarchy->root->children[0] = leaf;
  hierarchy->root->distToCenter[0] = 0.0f;
  return hierarchy;
}

void compare_results(const std::vector<float>& expected_distances,
                     const std::vector<faiss::idx_t>& expected_labels,
                     const std::vector<float>& actual_distances,
                     const std::vector<faiss::idx_t>& actual_labels, const char* name) {
  if (expected_labels != actual_labels) {
    throw std::runtime_error(std::string(name) + ": labels differ");
  }
  for (size_t i = 0; i < expected_distances.size(); ++i) {
    const float tolerance = 1.0e-4f * std::max(1.0f, expected_distances[i]);
    if (std::abs(expected_distances[i] - actual_distances[i]) > tolerance) {
      throw std::runtime_error(std::string(name) + ": distances differ");
    }
  }
}

void test_ivf(size_t d, vlsm::OptLayoutSimdMode simd_mode) {
  constexpr size_t nb = 257;
  constexpr size_t nq = 9;
  constexpr faiss::idx_t k = 10;
  const TestData data = make_data(d, nb, nq);
  auto source = make_ivf(d, data.base);
  auto* source_view = source.get();
  vlsm::IndexIVFCLIPOptLayout optimized(std::move(source), false);
  optimized.set_simd_mode(simd_mode);

  std::vector<float> expected_distances(nq * k);
  std::vector<float> actual_distances(nq * k);
  std::vector<faiss::idx_t> expected_labels(nq * k);
  std::vector<faiss::idx_t> actual_labels(nq * k);
  for (size_t query = 0; query < nq; ++query) {
    source_view->search(1, data.queries.data() + query * d, k,
                        expected_distances.data() + query * k, expected_labels.data() + query * k);
  }
  optimized.search(nq, data.queries.data(), k, actual_distances.data(), actual_labels.data());
  compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                  "IVF optimized layout");

  auto released_source = make_ivf(d, data.base);
  vlsm::IndexIVFCLIPOptLayout released(std::move(released_source), true);
  released.set_simd_mode(simd_mode);
  released.search(nq, data.queries.data(), k, actual_distances.data(), actual_labels.data());
  compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                  "IVF released source layout");
}

void test_hivf(size_t d, vlsm::OptLayoutSimdMode simd_mode) {
  constexpr size_t nb = 257;
  constexpr size_t nq = 9;
  constexpr faiss::idx_t k = 10;
  const TestData data = make_data(d, nb, nq);
  auto hierarchy = make_hivf(d, data.base);

  auto* source_view = hierarchy.get();
  vlsm::IndexHIVFCLIPOptLayout optimized(std::move(hierarchy), 1, false);
  optimized.set_simd_mode(simd_mode);
  std::vector<float> expected_distances(nq * k);
  std::vector<float> actual_distances(nq * k);
  std::vector<faiss::idx_t> expected_labels(nq * k);
  std::vector<faiss::idx_t> actual_labels(nq * k);
  source_view->search(nq, data.queries.data(), k, expected_distances.data(),
                      expected_labels.data());
  optimized.search(nq, data.queries.data(), k, actual_distances.data(), actual_labels.data());
  compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                  "HIVF optimized layout");
  optimized.set_flat_coarse_fallback(false);
  optimized.search(nq, data.queries.data(), k, actual_distances.data(), actual_labels.data());
  compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                  "HIVF hierarchy traversal");

  auto released_hierarchy = make_hivf(d, data.base);
  vlsm::IndexHIVFCLIPOptLayout released(std::move(released_hierarchy), 1, true);
  released.set_simd_mode(simd_mode);
  released.search(nq, data.queries.data(), k, actual_distances.data(), actual_labels.data());
  compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                  "HIVF released source layout");
}

void test_ad_sampling_batch() {
  constexpr size_t d = 128;
  constexpr size_t nb = 257;
  constexpr size_t nq = 9;
  constexpr faiss::idx_t k = 10;
  const TestData data = make_data(d, nb, nq);

  auto ivf_source = make_ivf(d, data.base);
  vlsm::IndexIVFCLIPOptLayout ivf(std::move(ivf_source), true,
                                  vlsm::OptLayoutPruningMode::ADSampling);
  std::vector<float> batch_distances(nq * k);
  std::vector<float> sequential_distances(nq * k);
  std::vector<faiss::idx_t> batch_labels(nq * k);
  std::vector<faiss::idx_t> sequential_labels(nq * k);
  ivf.search(nq, data.queries.data(), k, batch_distances.data(), batch_labels.data());
  for (size_t query = 0; query < nq; ++query) {
    ivf.search(1, data.queries.data() + query * d, k,
               sequential_distances.data() + query * k, sequential_labels.data() + query * k);
  }
  compare_results(sequential_distances, sequential_labels, batch_distances, batch_labels,
                  "IVF AD Sampling batch");

  auto hivf_source = make_hivf(d, data.base);
  vlsm::IndexHIVFCLIPOptLayout hivf(std::move(hivf_source), 1, true,
                                    vlsm::OptLayoutPruningMode::ADSampling);
  hivf.search(nq, data.queries.data(), k, batch_distances.data(), batch_labels.data());
  for (size_t query = 0; query < nq; ++query) {
    hivf.search(1, data.queries.data() + query * d, k,
                sequential_distances.data() + query * k, sequential_labels.data() + query * k);
  }
  compare_results(sequential_distances, sequential_labels, batch_distances, batch_labels,
                  "HIVF AD Sampling batch");
}

void test_pruning_compaction() {
  if (!vlsm::optlayout_simd_mode_supported(vlsm::OptLayoutSimdMode::AVX512)) return;
  constexpr size_t nb = 257;
  constexpr faiss::idx_t k = 10;
  for (size_t d : {64, 100, 256, 1536}) {
    const TestData data = make_data(d, nb, 3);
    std::vector<faiss::idx_t> ids(nb);
    std::vector<float> radial_distances(nb, 0.0f);
    for (size_t i = 0; i < nb; ++i) ids[i] = static_cast<faiss::idx_t>(i);
    vlsm::optlayout::FloatList list;
    list.build(data.base.data(), ids.data(), radial_distances.data(), nb, d);
    std::vector<float> ratios(d + 1, 1.0f);
    for (size_t i = 1; i < d; ++i) {
      const float correction = 1.0f + 1.5f / std::sqrt(static_cast<float>(i));
      ratios[i] = static_cast<float>(i) / d * correction * correction;
    }
    for (size_t begin : {size_t{0}, size_t{3}, size_t{17}}) {
      for (size_t query = 0; query < 3; ++query) {
        std::vector<float> distances[2] = {
            std::vector<float>(k, 75.0f * d), std::vector<float>(k, 75.0f * d)};
        std::vector<faiss::idx_t> labels[2] = {
            std::vector<faiss::idx_t>(k, nb), std::vector<faiss::idx_t>(k, nb)};
        size_t components[2] = {};
        size_t completed[2] = {};
        for (size_t mode = 0; mode < 2; ++mode) {
          std::vector<float> partial(nb);
          std::vector<uint32_t> positions(nb);
          completed[mode] = list.scan_range(
              data.queries.data() + query * d, begin, nb - 5, k, distances[mode].data(),
              labels[mode].data(), partial.data(), positions.data(),
              vlsm::OptLayoutSimdMode::AVX512, nullptr, ratios.data(), &components[mode],
              mode == 1);
          faiss::heap_reorder<faiss::CMax<float, faiss::idx_t>>(
              k, distances[mode].data(), labels[mode].data());
        }
        compare_results(distances[0], labels[0], distances[1], labels[1], "pruning compaction");
        if (components[0] != components[1] || completed[0] != completed[1]) {
          throw std::runtime_error("SIMD compaction changed pruning work");
        }
      }
    }
  }
}

void test_prefetch_modes() {
  constexpr size_t nb = 257;
  constexpr faiss::idx_t k = 10;
  for (size_t d : {64, 100, 256, 1536}) {
    const TestData data = make_data(d, nb, 3);
    std::vector<faiss::idx_t> ids(nb);
    std::vector<float> radial(nb, 0.0f);
    for (size_t i = 0; i < nb; ++i) ids[i] = static_cast<faiss::idx_t>(i);
    vlsm::optlayout::FloatList list;
    list.build(data.base.data(), ids.data(), radial.data(), nb, d);
    std::vector<float> ratios(d + 1, 1.0f);
    for (size_t i = 1; i < d; ++i) {
      const float correction = 1.0f + 1.5f / std::sqrt(static_cast<float>(i));
      ratios[i] = static_cast<float>(i) / d * correction * correction;
    }
    for (auto simd : {vlsm::OptLayoutSimdMode::Scalar, vlsm::OptLayoutSimdMode::AVX2,
                      vlsm::OptLayoutSimdMode::AVX512}) {
      if (!vlsm::optlayout_simd_mode_supported(simd)) continue;
      for (size_t begin : {size_t{0}, size_t{3}, size_t{17}}) {
        for (size_t count : {size_t{1}, size_t{7}, size_t{16}, size_t{17}, size_t{64}, size_t{235}}) {
          for (size_t query = 0; query < 3; ++query) {
            std::vector<float> expected_distances;
            std::vector<faiss::idx_t> expected_labels;
            size_t expected_components = 0;
            size_t expected_completed = 0;
            const size_t lookaheads[] = {4, 0, 4, 8, 16};
            for (size_t mode = 0; mode < 5; ++mode) {
              std::vector<float> distances(k, 75.0f * d);
              std::vector<faiss::idx_t> labels(k, static_cast<faiss::idx_t>(nb));
              std::vector<float> partial(nb);
              std::vector<uint32_t> positions(nb);
              size_t components = 0;
              const size_t completed = list.scan_range(
                  data.queries.data() + query * d, begin, begin + count, k,
                  distances.data(), labels.data(), partial.data(), positions.data(),
                  simd, nullptr, ratios.data(), &components, true,
                  lookaheads[mode], mode != 0);
              faiss::heap_reorder<faiss::CMax<float, faiss::idx_t>>(
                  k, distances.data(), labels.data());
              if (mode == 0) {
                expected_distances = distances;
                expected_labels = labels;
                expected_components = components;
                expected_completed = completed;
              } else if (distances != expected_distances || labels != expected_labels ||
                         components != expected_components || completed != expected_completed) {
                throw std::runtime_error("Prefetch changed distances, labels or pruning work");
              }
            }
          }
        }
      }
    }
  }
}

void test_layout_overrides() {
  constexpr size_t nb = 257;
  constexpr faiss::idx_t k = 10;
  for (size_t d : {100, 256, 1536}) {
    const TestData data = make_data(d, nb, 3);
    faiss::IndexFlatL2 reference(d);
    reference.add(nb, data.base.data());
    std::vector<float> expected_distances(3 * k);
    std::vector<faiss::idx_t> expected_labels(3 * k);
    reference.search(3, data.queries.data(), k, expected_distances.data(), expected_labels.data());
    std::vector<faiss::idx_t> ids(nb);
    std::vector<float> radial(nb, 0.0f);
    for (size_t i = 0; i < nb; ++i) ids[i] = static_cast<faiss::idx_t>(i);
    for (size_t vertical : {size_t{16}, size_t{32}, d % 64 + size_t{64}, d - size_t{64}, d}) {
      vlsm::optlayout::FloatList list;
      list.build(data.base.data(), ids.data(), radial.data(), nb, d, vertical);
      if (list.vertical_dimensions != vertical || list.data.size() != nb * d) {
        throw std::runtime_error("Layout override changed dimensions or storage size");
      }
      for (const auto mode : {vlsm::OptLayoutSimdMode::Scalar, vlsm::OptLayoutSimdMode::AVX2,
                              vlsm::OptLayoutSimdMode::AVX512}) {
        if (!vlsm::optlayout_simd_mode_supported(mode)) continue;
        for (bool initialized : {false, true}) {
          std::vector<float> actual_distances(3 * k, INFINITY);
          std::vector<faiss::idx_t> actual_labels(3 * k, initialized ? nb : -1);
          for (size_t query = 0; query < 3; ++query) {
            std::vector<float> partial(nb);
            std::vector<uint32_t> positions(nb);
            list.scan_range(data.queries.data() + query * d, 0, nb, k,
                            actual_distances.data() + query * k, actual_labels.data() + query * k,
                            partial.data(), positions.data(), mode);
            faiss::heap_reorder<faiss::CMax<float, faiss::idx_t>>(
                k, actual_distances.data() + query * k, actual_labels.data() + query * k);
          }
          compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                          "Vertical dimension override");
        }
      }
    }
    for (size_t invalid : {d + size_t{1}, d + size_t{64}}) {
      vlsm::optlayout::FloatList list;
      bool rejected = false;
      try {
        list.build(data.base.data(), ids.data(), radial.data(), nb, d, invalid);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected) throw std::runtime_error("Invalid vertical dimension override accepted");
    }
  }
}

void test_layout_selectors() {
  constexpr size_t d = 1536;
  constexpr size_t nb = 257;
  constexpr faiss::idx_t k = 10;
  const TestData data = make_data(d, nb, 3);
  faiss::IndexFlatL2 reference(d);
  reference.add(nb, data.base.data());
  std::vector<faiss::idx_t> ids(nb);
  std::vector<float> radial(nb, 0.0f);
  for (size_t i = 0; i < nb; ++i) ids[i] = static_cast<faiss::idx_t>(i);
  for (size_t selected_count : {size_t{0}, size_t{3}, size_t{70}}) {
    std::vector<faiss::idx_t> selected;
    for (size_t i = 0; i < selected_count; ++i) selected.push_back(17 + i * 3);
    faiss::IDSelectorBatch selector(selected.size(), selected.data());
    faiss::SearchParameters parameters;
    parameters.sel = &selector;
    std::vector<float> expected_distances(3 * k);
    std::vector<faiss::idx_t> expected_labels(3 * k);
    reference.search(3, data.queries.data(), k, expected_distances.data(), expected_labels.data(),
                     &parameters);
    for (size_t vertical : {size_t{16}, size_t{32}, size_t{64}, size_t{384}}) {
      vlsm::optlayout::FloatList list;
      list.build(data.base.data(), ids.data(), radial.data(), nb, d, vertical);
      for (const auto mode : {vlsm::OptLayoutSimdMode::Scalar, vlsm::OptLayoutSimdMode::AVX2,
                              vlsm::OptLayoutSimdMode::AVX512}) {
        if (!vlsm::optlayout_simd_mode_supported(mode)) continue;
        std::vector<float> actual_distances(3 * k, INFINITY);
        std::vector<faiss::idx_t> actual_labels(3 * k, -1);
        for (size_t query = 0; query < 3; ++query) {
          std::vector<float> partial(nb);
          std::vector<uint32_t> positions(nb);
          list.scan_range(data.queries.data() + query * d, 17, nb - 5, k,
                          actual_distances.data() + query * k, actual_labels.data() + query * k,
                          partial.data(), positions.data(), mode, &selector);
          faiss::heap_reorder<faiss::CMax<float, faiss::idx_t>>(
              k, actual_distances.data() + query * k, actual_labels.data() + query * k);
        }
        compare_results(expected_distances, expected_labels, actual_distances, actual_labels,
                        "Layout selectors and nonzero range");
      }
    }
  }
}

}  // namespace

int main() {
  std::vector<vlsm::OptLayoutSimdMode> modes = {vlsm::OptLayoutSimdMode::Scalar};
  if (vlsm::optlayout_simd_mode_supported(vlsm::OptLayoutSimdMode::AVX2)) {
    modes.push_back(vlsm::OptLayoutSimdMode::AVX2);
  }
  if (vlsm::optlayout_simd_mode_supported(vlsm::OptLayoutSimdMode::AVX512)) {
    modes.push_back(vlsm::OptLayoutSimdMode::AVX512);
  }
  for (size_t d : {32, 64, 100, 128, 256, 1536}) {
    for (const auto mode : modes) {
      test_ivf(d, mode);
      test_hivf(d, mode);
      std::cout << "optimized layout d=" << d << " SIMD=" << vlsm::optlayout_simd_mode_name(mode)
                << " OK\n";
    }
  }
  test_ad_sampling_batch();
  test_pruning_compaction();
  test_prefetch_modes();
  test_layout_overrides();
  test_layout_selectors();
  std::cout << "Layout selectors: nonzero ranges and fewer than k matches OK\n";
  std::cout << "Vertical dimension overrides: exact search and validation OK\n";
  std::cout << "Prefetch modes: exact distances, labels and work counts OK\n";
  std::cout << "Scalar/SIMD pruning compaction and work counts OK\n";
  std::cout << "AD Sampling rotation and batch search OK\n";
  return 0;
}
