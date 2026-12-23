#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "clip_benchmark_config.h"
#include "index_ivf_clip_optlayout.h"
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

void benchmark_ablation(vlsm::IndexIVFCLIPOptLayout& index, const std::vector<float>& queries,
                        const std::vector<int32_t>& truth, int d, int kgt, int k,
                        size_t query_count, size_t measure_runs,
                        const std::vector<int>& nprobes, const std::string& output_path,
                        bool prefetch_ablation, size_t prefetch_lookahead,
                        bool prefetch_full_block) {
  struct Measurement {
    const char* name;
    bool clip;
    bool vectorized;
    size_t lookahead;
    bool full_block;
    double recall = 0;
    vlsm::MyIVFStats stats{};
    std::vector<double> seconds;
    std::vector<faiss::idx_t> reference_labels;
    std::vector<float> reference_distances;
  };
  const auto parent = std::filesystem::path(output_path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  if (std::filesystem::exists(output_path)) {
    throw std::runtime_error("Ablation output already exists; choose a new --output path");
  }
  std::ofstream output(output_path);
  if (!output) throw std::runtime_error("Cannot open ablation output");
  output << "Mode,nprobe,QPS,Recall,MinQPS,MaxQPS,DC,ClipCandidates,Actual_DC,"
            "CLIPPruningRatio,DimensionWorkRatio,CoarseQuantTimeMs,ScanTimeMs,PruningTimeMs,Queries,Runs\n";
  output << std::setprecision(12);
  std::vector<float> distances(k);
  std::vector<faiss::idx_t> labels(k);
  for (int probe : nprobes) {
    index.nprobe = static_cast<size_t>(probe);
    std::vector<Measurement> measurements = {
        {"CLIP_scalar_compaction", true, false, prefetch_lookahead, prefetch_full_block},
        {"CLIP_SIMD_compaction", true, true, prefetch_lookahead, prefetch_full_block},
        {"no_CLIP_SIMD_compaction", false, true, prefetch_lookahead, prefetch_full_block},
    };
    if (prefetch_ablation) {
      measurements = {
          {"baseline_line_prefetch4", true, true, 4, false},
          {"full_block_prefetch4", true, true, 4, true},
          {"full_block_prefetch8", true, true, 8, true},
          {"full_block_prefetch16", true, true, 16, true},
      };
    }
    for (auto& measurement : measurements) {
      index.set_clip_enabled(measurement.clip);
      index.set_vectorized_pruning(measurement.vectorized);
      index.set_horizontal_prefetch(measurement.lookahead, measurement.full_block);
      for (size_t qi = 0; qi < query_count; ++qi) {
        vlsm::MyIVFStats stats{};
        index.search(1, queries.data() + qi * d, k, distances.data(), labels.data(), nullptr,
                     &stats.base);
        measurement.recall += vlsm::utils::recall_at_k(truth.data() + qi * kgt, labels.data(), k);
        measurement.stats.total_scanobj += stats.total_scanobj;
        measurement.stats.clip_scanobj += stats.clip_scanobj;
        measurement.stats.base.ndis += stats.base.ndis;
        measurement.stats.distance_component_evaluations += stats.distance_component_evaluations;
        measurement.stats.coarse_quantization_time_ms += stats.coarse_quantization_time_ms;
        measurement.stats.exact_distance_time_ms += stats.exact_distance_time_ms;
        measurement.stats.pruning_time_ms += stats.pruning_time_ms;
        measurement.reference_labels.insert(measurement.reference_labels.end(), labels.begin(), labels.end());
        measurement.reference_distances.insert(measurement.reference_distances.end(), distances.begin(), distances.end());
      }
    }
    const size_t verified_modes = prefetch_ablation ? measurements.size() : size_t{2};
    for (size_t mode = 1; mode < verified_modes; ++mode) {
      const auto& reference = measurements[0];
      const auto& actual = measurements[mode];
      if (reference.reference_labels != actual.reference_labels ||
          reference.reference_distances != actual.reference_distances ||
          reference.stats.total_scanobj != actual.stats.total_scanobj ||
          reference.stats.clip_scanobj != actual.stats.clip_scanobj ||
          reference.stats.base.ndis != actual.stats.base.ndis ||
          reference.stats.distance_component_evaluations != actual.stats.distance_component_evaluations) {
        throw std::runtime_error("Optimized kernels changed search results or pruning work");
      }
    }
    // Rotate the order across repetitions to reduce systematic cache/load bias.
    for (size_t run = 0; run < measure_runs; ++run) {
      for (size_t offset = 0; offset < measurements.size(); ++offset) {
        auto& measurement = measurements[(run + offset) % measurements.size()];
        index.set_clip_enabled(measurement.clip);
        index.set_vectorized_pruning(measurement.vectorized);
        index.set_horizontal_prefetch(measurement.lookahead, measurement.full_block);
        for (size_t qi = 0; qi < std::min<size_t>(20, query_count); ++qi) {
          index.search(1, queries.data() + qi * d, k, distances.data(), labels.data());
        }
        const auto start = std::chrono::steady_clock::now();
        for (size_t qi = 0; qi < query_count; ++qi) {
          index.search(1, queries.data() + qi * d, k, distances.data(), labels.data());
        }
        measurement.seconds.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      }
    }
    for (auto& measurement : measurements) {
      std::sort(measurement.seconds.begin(), measurement.seconds.end());
      const auto& stats = measurement.stats;
      const double dc = static_cast<double>(stats.total_scanobj);
      const double qps = query_count / measurement.seconds[measure_runs / 2];
      output << measurement.name << ',' << probe << ',' << qps << ','
             << measurement.recall / query_count << ','
             << query_count / measurement.seconds.back() << ','
             << query_count / measurement.seconds.front() << ','
             << dc / query_count << ',' << double(stats.clip_scanobj) / query_count << ','
             << double(stats.base.ndis) / query_count << ','
             << (dc ? 1.0 - stats.clip_scanobj / dc : 0.0) << ','
             << (dc ? stats.distance_component_evaluations / (dc * d) : 0.0) << ','
             << stats.coarse_quantization_time_ms / query_count << ','
             << stats.exact_distance_time_ms / query_count << ','
             << stats.pruning_time_ms / query_count << ',' << query_count << ',' << measure_runs << '\n';
      std::cout << measurement.name << " nprobe=" << probe << " QPS=" << qps
                << " Recall=" << measurement.recall / query_count << '\n';
    }
    output.flush();
    if (!output) throw std::runtime_error("Failed to write ablation results");
  }
}

}  // namespace

// Same arguments as test_ivf_clip.
// ./release/test_ivf_clip_optlayout <data_dir> <nlist> <N> <quantile>
int main(int argc, char* argv[]) {
  if (argc < 5) {
    std::cerr
        << "usage: ./test_ivf_clip_optlayout <data_dir> <nlist> <N> <quantile>\n"
        << "example: ./test_ivf_clip_optlayout ./data/sift1m 4096 4 "
           "0.999\n"
        << "options: --ablation | --prefetch-ablation --nprobes 80,100,300 --queries 500 --runs 5 "
           "--simd auto|avx2|avx512|scalar --prefetch-lookahead <int> "
           "--vertical-dimensions <int> "
           "--prefetch-full-block on|off --output <csv>\n";
    return 1;
  }

  std::string dir = argv[1];
  const int nlist = std::stoi(argv[2]);
  const int N = std::stoi(argv[3]);
  const float quantile = std::stof(argv[4]);
  bool ablation = false;
  bool prefetch_ablation = false;
  size_t prefetch_lookahead = 8;
  bool prefetch_full_block = true;
  size_t requested_queries = 500;
  size_t measure_runs = 3;
  size_t vertical_dimensions_override = 0;
  std::vector<int> custom_nprobes;
  std::string custom_output;
  auto simd_mode = vlsm::OptLayoutSimdMode::Auto;
  for (int argument = 5; argument < argc; ++argument) {
    const std::string option = argv[argument];
    if (option == "--ablation") {
      ablation = true;
      continue;
    }
    if (option == "--prefetch-ablation") {
      ablation = true;
      prefetch_ablation = true;
      continue;
    }
    if (++argument >= argc) throw std::invalid_argument("Missing value for " + option);
    const std::string value = argv[argument];
    if (option == "--queries" || option == "--runs") {
      const int parsed = std::stoi(value);
      if (parsed <= 0) throw std::invalid_argument(option + " must be positive");
      (option == "--queries" ? requested_queries : measure_runs) = static_cast<size_t>(parsed);
    } else if (option == "--nprobes") {
      std::istringstream items(value);
      std::string item;
      while (std::getline(items, item, ',')) {
        const int probe = std::stoi(item);
        if (probe <= 0 || probe > nlist) throw std::invalid_argument("nprobe out of range");
        custom_nprobes.push_back(probe);
      }
      if (custom_nprobes.empty()) throw std::invalid_argument("Empty nprobe list");
    } else if (option == "--output") {
      custom_output = value;
    } else if (option == "--vertical-dimensions") {
      const int parsed = std::stoi(value);
      if (parsed < 0) throw std::invalid_argument("--vertical-dimensions must be non-negative");
      vertical_dimensions_override = static_cast<size_t>(parsed);
    } else if (option == "--prefetch-lookahead") {
      const int parsed = std::stoi(value);
      if (parsed < 0 || parsed > 64) {
        throw std::invalid_argument("--prefetch-lookahead must be between 0 and 64");
      }
      prefetch_lookahead = static_cast<size_t>(parsed);
    } else if (option == "--prefetch-full-block") {
      if (value != "on" && value != "off") {
        throw std::invalid_argument("--prefetch-full-block must be on or off");
      }
      prefetch_full_block = value == "on";
    } else if (option == "--simd") {
      if (value == "auto") simd_mode = vlsm::OptLayoutSimdMode::Auto;
      else if (value == "avx2") simd_mode = vlsm::OptLayoutSimdMode::AVX2;
      else if (value == "avx512") simd_mode = vlsm::OptLayoutSimdMode::AVX512;
      else if (value == "scalar") simd_mode = vlsm::OptLayoutSimdMode::Scalar;
      else throw std::invalid_argument("Unknown SIMD mode: " + value);
    } else {
      throw std::invalid_argument("Unknown option: " + option);
    }
  }
  // Use the same thread configuration for warmup, statistics and timing.
  omp_set_dynamic(0);
  omp_set_num_threads(1);
  constexpr auto pruning_mode = vlsm::OptLayoutPruningMode::ADSampling;
  constexpr float ad_sampling_aggressiveness = 1.5f;
  if (!dir.empty() && dir.back() == '/') dir.pop_back();

  const std::string dataset_name = std::filesystem::path(dir).filename().string();
  const std::string prefix = dir + "/" + dataset_name + "_";
  const std::string index_path = dir + "/index/IVFCLIP_nlist" + std::to_string(nlist) + "_N" +
                                 std::to_string(N) + "_quantile" + std::to_string(quantile) +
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
  if (!std::filesystem::exists(index_path)) {
    std::cerr << "IVF-CLIP index does not exist: " << index_path
              << "\nBuild it first with test_ivf_clip using the same arguments.\n";
    return 1;
  }

  std::cout << "===== Dataset: " << dataset_name << " =====\n"
            << "nb = " << nb << "  nq = " << nq << "  d = " << d << '\n'
            << "loading and converting index from " << index_path << '\n';
  auto index = vlsm::IndexIVFCLIPOptLayout::load_index(index_path, xb.data(), nb, true,
                                                       pruning_mode, ad_sampling_aggressiveness,
                                                       vertical_dimensions_override);
  // The converted index owns all codes; the base vectors are no longer needed.
  std::vector<float>().swap(xb);
  index->set_simd_mode(simd_mode);
  index->set_horizontal_prefetch(prefetch_lookahead, prefetch_full_block);
  std::cout << "optimized layout size: " << index->layout_bytes() / (1024.0 * 1024.0)
            << " MB, SIMD: " << vlsm::optlayout_simd_mode_name(index->effective_simd_mode())
            << ", pruning: " << vlsm::optlayout_pruning_mode_name(index->pruning_mode())
            << ", AD aggressiveness: " << index->ad_sampling_aggressiveness()
            << ", vertical dimensions: " << index->vertical_dimensions()
            << ", prefetch lookahead/full-block: " << prefetch_lookahead << '/'
            << prefetch_full_block << "\n";

  const std::vector<int> nprobes = custom_nprobes.empty()
      ? clip_benchmark_nprobes(dataset_name, nlist) : custom_nprobes;

  const int k_query = std::min(kgt, 10);
  const size_t query_count = std::min(requested_queries, nq);
  if (ablation) {
    const std::string output_path = custom_output.empty()
        ? "results/QPSRecall_" + dataset_name + (prefetch_ablation ? "_OptLayout_prefetch_ablation.csv"
                                                               : "_OptLayout_ablation.csv") : custom_output;
    benchmark_ablation(*index, xq, gt, d, kgt, k_query, query_count, measure_runs, nprobes,
                       output_path, prefetch_ablation, prefetch_lookahead, prefetch_full_block);
    std::cout << "results written to " << output_path << '\n';
    return 0;
  }
  std::vector<faiss::idx_t> labels(k_query);
  std::vector<float> distances(k_query);

  std::filesystem::create_directories("results");
  const std::string result_path = custom_output.empty()
      ? "results/QPSRecall_" + dataset_name + "_IVFCLIPOptLayout_k" + std::to_string(k_query) + ".csv"
      : custom_output;
  const auto result_parent = std::filesystem::path(result_path).parent_path();
  if (!result_parent.empty()) std::filesystem::create_directories(result_parent);
  std::ofstream result_file(result_path, std::ios::app);
  if (!result_file) {
    std::cerr << "Failed to open result file: " << result_path << '\n';
    return 1;
  }
  if (result_file.tellp() == 0) {
    result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe, "
                   "CoarseQuantTimeMs, ExactDistTimeMs, PruningTimeMs, PeakRSSMB, "
                   "PeakRSSDeltaMB\n";
  }
  result_file << index_path << '\n';

  for (int requested_nprobe : nprobes) {
    index->nprobe = static_cast<size_t>(requested_nprobe);
    const size_t warmup_queries = std::min<size_t>(20, query_count);
    for (size_t qi = 0; qi < warmup_queries; ++qi) {
      index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data());
    }

    double total_recall = 0.0;
    double total_scanlist = 0.0;
    double actual_scanlist = 0.0;
    double total_scanobj = 0.0;
    double clip_scanobj = 0.0;
    double actual_scanobj = 0.0;
    double distance_component_evaluations = 0.0;
    double coarse_ms = 0.0;
    double exact_ms = 0.0;
    double pruning_ms = 0.0;
    const size_t rss_before_kb = read_proc_status_kb("VmRSS:");
    size_t peak_rss_kb = rss_before_kb;

    // Untimed pass: collect recall and search statistics separately from QPS measurement.
    for (size_t qi = 0; qi < query_count; ++qi) {
      vlsm::MyIVFStats stats{};
      index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data(), nullptr,
                    &stats.base);
      total_recall += vlsm::utils::recall_at_k(gt.data() + qi * kgt, labels.data(), k_query);
      total_scanlist += stats.total_scanlist;
      actual_scanlist += stats.base.nlist;
      total_scanobj += stats.total_scanobj;
      clip_scanobj += stats.clip_scanobj;
      actual_scanobj += stats.base.ndis;
      distance_component_evaluations += stats.distance_component_evaluations;
      coarse_ms += stats.coarse_quantization_time_ms;
      exact_ms += stats.exact_distance_time_ms;
      pruning_ms += stats.pruning_time_ms;
      peak_rss_kb = std::max(peak_rss_kb, read_proc_status_kb("VmRSS:"));
    }

    std::vector<double> run_seconds;
    run_seconds.reserve(measure_runs);
    omp_set_dynamic(0);
    omp_set_num_threads(1);
    for (size_t run = 0; run < measure_runs; ++run) {
      const auto start = std::chrono::steady_clock::now();
      for (size_t qi = 0; qi < query_count; ++qi) {
        index->search(1, xq.data() + qi * d, k_query, distances.data(), labels.data());
      }
      run_seconds.push_back(vlsm::utils::ms_elapsed(start, std::chrono::steady_clock::now()) /
                            1000.0);
    }
    std::sort(run_seconds.begin(), run_seconds.end());
    const double seconds = run_seconds[run_seconds.size() / 2];

    const double qps = query_count / seconds;
    const double avg_ms = 1000.0 * seconds / query_count;
    const double recall = total_recall / query_count;
    const double avg_total_dc = total_scanobj / query_count;
    const double avg_actual_dc = actual_scanobj / query_count;
    const double avg_clip_dc = clip_scanobj / query_count;
    const double pruning_ratio = total_scanobj == 0.0 ? 0.0 : 1.0 - actual_scanobj / total_scanobj;
    const double clip_pruning_ratio =
        total_scanobj == 0.0 ? 0.0 : 1.0 - clip_scanobj / total_scanobj;
    const double dimension_work_ratio =
        total_scanobj == 0.0
            ? 0.0
            : distance_component_evaluations / (total_scanobj * static_cast<double>(d));
    const double avg_actual_nprobe = actual_scanlist / query_count;
    const double peak_rss_mb = kb_to_mb(peak_rss_kb);
    const double peak_delta_mb = kb_to_mb(peak_rss_kb - rss_before_kb);

    std::cout << "k = " << k_query << " nprobe = " << requested_nprobe << '\n'
              << "Average query time: " << avg_ms << " ms\n"
              << "QPS: " << qps << '\n'
              << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << recall
              << '\n'
              << "total_scan_nlist: " << total_scanlist / query_count << '\n'
              << "actual_scan_nlist: " << avg_actual_nprobe << '\n'
              << "total_scanobj: " << avg_total_dc << '\n'
              << "clip_scanobj: " << avg_clip_dc << '\n'
              << "actual_scanobj: " << avg_actual_dc << '\n'
              << "CLIP pruning ratio: " << clip_pruning_ratio << '\n'
              << "Dimension work ratio: " << dimension_work_ratio << '\n'
              << "Pruning ratio: " << pruning_ratio << '\n';

    result_file << qps << ',' << recall << ',' << avg_total_dc << ',' << avg_actual_dc << ','
                << pruning_ratio << ',' << requested_nprobe << ',' << avg_actual_nprobe << ','
                << coarse_ms / query_count << ',' << exact_ms / query_count << ','
                << pruning_ms / query_count << ',' << peak_rss_mb << ',' << peak_delta_mb << '\n';
  }

  std::cout << "results written to " << result_path << '\n';
  return 0;
}
