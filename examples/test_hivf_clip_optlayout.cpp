#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "clip_benchmark_config.h"
#include "index_hivf_clip_optlayout.h"
#include "utils/io.h"
#include "utils/utils.h"

namespace {

size_t read_proc_status_kb(const std::string& key) {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind(key, 0) == 0) {
      try {
        return static_cast<size_t>(std::stoull(line.substr(key.size())));
      } catch (const std::exception&) {
        return 0;
      }
    }
  }
  return 0;
}

double kb_to_mb(size_t kb) { return static_cast<double>(kb) / 1024.0; }

}  // namespace

// Same arguments as test_hivf_clip.
// ./release/test_hivf_clip_optlayout <data_dir> <nlist> <height> <quantile1> <quantile2>
int main(int argc, char* argv[]) {
  if (argc != 6) {
    std::cerr << "usage: ./test_hivf_clip_optlayout <data_dir> <nlist> <height> "
                 "<quantile1> <quantile2>\n"
              << "example: ./test_hivf_clip_optlayout ./data/sift1m 4096 2 "
                 "0.999 0.99999\n";
    return 1;
  }

  std::string dir = argv[1];
  const int nlist = std::stoi(argv[2]);
  const int height = std::stoi(argv[3]);
  const float quantile = std::stof(argv[4]);
  const float quantile_2 = std::stof(argv[5]);
  constexpr auto simd_mode = vlsm::OptLayoutSimdMode::Auto;
  constexpr auto pruning_mode = vlsm::OptLayoutPruningMode::ADSampling;
  constexpr float ad_sampling_aggressiveness = 1.5f;
  if (!dir.empty() && dir.back() == '/') dir.pop_back();

  const std::string dataset_name = std::filesystem::path(dir).filename().string();
  const std::string prefix = dir + "/" + dataset_name + "_";
  const std::string hivf_stem = dir + "/index/HIVFCLIP_nlist" + std::to_string(nlist) + "_N" +
                                std::to_string(kHivfHierarchyBins) + "_quantile" +
                                std::to_string(quantile_2);
  const std::string height_path = hivf_stem + "_height" + std::to_string(height) + ".bin";
  const std::string legacy_path = hivf_stem + ".bin";
  // Prefer the standard builder output over the height sweep cache.
  const std::string hivf_path = std::filesystem::exists(legacy_path) ? legacy_path : height_path;
  const std::string ivf_path = dir + "/index/IVFCLIP_nlist" + std::to_string(nlist) + "_N" +
                               std::to_string(kHivfLeafBins) + "_quantile" + std::to_string(quantile) +
                               ".bin";

  std::vector<float> xb;
  std::vector<float> xq;
  std::vector<int32_t> gt;
  size_t nb = 0;
  size_t nq = 0;
  size_t ngt = 0;
  int d = 0;
  int query_d = 0;
  int kgt = 0;
  if (!vlsm::utils::read_fvecs_flat(prefix + "base.fvecs", xb, nb, d) ||
      !vlsm::utils::read_fvecs_flat(prefix + "query.fvecs", xq, nq, query_d) ||
      !vlsm::utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || query_d != d ||
      ngt != nq) {
    std::cerr << "failed to read matching base/query/groundtruth files from " << dir << '\n';
    return 1;
  }
  if (!std::filesystem::exists(hivf_path) || !std::filesystem::exists(ivf_path)) {
    std::cerr << "required HIVF-CLIP index files do not exist:\n"
              << hivf_path << '\n'
              << ivf_path << "\nBuild them first with test_hivf_clip using the same arguments.\n";
    return 1;
  }

  std::cout << "===== Dataset: " << dataset_name << " =====\n"
            << "nb = " << nb << "  nq = " << nq << "  d = " << d << '\n'
            << "loading and converting indexes\n";
  auto index = vlsm::IndexHIVFCLIPOptLayout::load_index(
      hivf_path, ivf_path, xb.data(), nb, 1, true, pruning_mode, ad_sampling_aggressiveness);
  index->set_simd_mode(simd_mode);
  std::cout << "optimized layout size: " << index->layout_bytes() / (1024.0 * 1024.0)
            << " MB, SIMD: " << vlsm::optlayout_simd_mode_name(index->effective_simd_mode())
            << ", pruning: " << vlsm::optlayout_pruning_mode_name(index->pruning_mode())
            << ", AD aggressiveness: " << index->ad_sampling_aggressiveness()
            << ", coarse traversal: "
            << (index->flat_coarse_fallback() ? "flat SIMD fallback" : "hierarchy") << "\n";

  const std::vector<int> nprobes = clip_benchmark_nprobes(dataset_name, nlist);
  const int k_query = std::min(kgt, 10);
  const size_t query_count = std::min<size_t>(500, nq);
  std::vector<faiss::idx_t> labels(k_query);
  std::vector<float> distances(k_query);

  std::filesystem::create_directories("results");
  const std::string result_path = "results/QPSRecall_" + dataset_name + "_HIVFCLIPOptLayout_k" +
                                  std::to_string(k_query) + ".csv";
  std::ofstream result_file(result_path, std::ios::app);
  if (!result_file) {
    std::cerr << "Failed to open result file: " << result_path << '\n';
    return 1;
  }
  if (result_file.tellp() == 0) {
    result_file << "QPS, Recall, Origin DC, Actual DC, Pruning_ratio, Origin Nonleaf, "
                   "Actual Nonleaf, Origin Leaf, Actual Leaf, nprobe, PeakRSSMB, "
                   "PeakRSSDeltaMB\n";
  }
  result_file << hivf_path << '\n' << ivf_path << '\n';

  for (int requested_nprobe : nprobes) {
    index->nprobe = static_cast<size_t>(requested_nprobe);
    const size_t warmup_queries = std::min<size_t>(20, query_count);
    for (size_t qi = 0; qi < warmup_queries; ++qi) {
      index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data());
    }

    double total_recall = 0.0;
    double total_nonleaf = 0.0;
    double actual_nonleaf = 0.0;
    double total_leaf = 0.0;
    double actual_leaf = 0.0;
    double total_scanobj = 0.0;
    double actual_scanobj = 0.0;
    const size_t rss_before_kb = read_proc_status_kb("VmRSS:");
    size_t peak_rss_kb = rss_before_kb;

    for (size_t qi = 0; qi < query_count; ++qi) {
      vlsm::MyIVFStats stats{};
      index->search_statistics(1, xq.data() + qi * d, k_query, distances.data(), labels.data(),
                               nullptr, &stats.base);

      index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data(), nullptr,
                    &stats.base);
      total_recall += vlsm::utils::recall_at_k(gt.data() + qi * kgt, labels.data(), k_query);
      total_nonleaf += stats.total_scan_nonleaf;
      actual_nonleaf += stats.actual_scan_nonleaf;
      total_leaf += stats.total_scan_leaf;
      actual_leaf += stats.actual_scan_leaf;
      total_scanobj += stats.total_scanobj;
      actual_scanobj += stats.base.ndis;
      peak_rss_kb = std::max(peak_rss_kb, read_proc_status_kb("VmRSS:"));
    }

    std::vector<double> run_seconds;
    run_seconds.reserve(3);
    for (size_t run = 0; run < 3; ++run) {
      const auto start = std::chrono::steady_clock::now();
      for (size_t qi = 0; qi < query_count; ++qi) {
        index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data());
      }
      run_seconds.push_back(
          vlsm::utils::ms_elapsed(start, std::chrono::steady_clock::now()) / 1000.0);
    }
    std::sort(run_seconds.begin(), run_seconds.end());
    const double seconds = run_seconds[run_seconds.size() / 2];
    const double qps = query_count / seconds;
    const double avg_ms = 1000.0 * seconds / query_count;
    const double recall = total_recall / query_count;
    const double avg_total_dc = total_scanobj / query_count;
    const double avg_actual_dc = actual_scanobj / query_count;
    const double pruning_ratio = total_scanobj == 0.0 ? 0.0 : 1.0 - actual_scanobj / total_scanobj;
    const double avg_total_nonleaf = total_nonleaf / query_count;
    const double avg_actual_nonleaf = actual_nonleaf / query_count;
    const double avg_total_leaf = total_leaf / query_count;
    const double avg_actual_leaf = actual_leaf / query_count;
    const double peak_rss_mb = kb_to_mb(peak_rss_kb);
    const double peak_delta_mb = kb_to_mb(peak_rss_kb - rss_before_kb);

    std::cout << "k = " << k_query << " nprobe = " << requested_nprobe << '\n'
              << "Average query time: " << avg_ms << " ms\n"
              << "QPS: " << qps << '\n'
              << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << recall
              << '\n'
              << "Origin Visited Non-Leaf Node: " << avg_total_nonleaf << '\n'
              << "Actual Visited Non-Leaf Node: " << avg_actual_nonleaf << '\n'
              << "Origin Visited Leaf Node: " << avg_total_leaf << '\n'
              << "Actual Visited Leaf Node: " << avg_actual_leaf << '\n'
              << "Origin ScanObj: " << avg_total_dc << '\n'
              << "Actual ScanObj: " << avg_actual_dc << '\n'
              << "Pruning ratio: " << pruning_ratio << '\n';

    result_file << qps << ',' << recall << ',' << avg_total_dc << ',' << avg_actual_dc << ','
                << pruning_ratio << ',' << avg_total_nonleaf << ',' << avg_actual_nonleaf << ','
                << avg_total_leaf << ',' << avg_actual_leaf << ',' << requested_nprobe << ','
                << peak_rss_mb << ',' << peak_delta_mb << '\n';
  }

  std::cout << "results written to " << result_path << '\n';
  return 0;
}
