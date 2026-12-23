#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <omp.h>
#include <optional>
#include <stdexcept>
#include <string>

#include "index_ivf_clip_disk.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

namespace {

size_t read_proc_status_kb(const std::string& key) {
    std::ifstream status("/proc/self/status");
    if (!status.is_open()) {
        return 0;
    }

    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind(key, 0) == 0) {
            std::string value_part = line.substr(key.size());
            try {
                return static_cast<size_t>(std::stoull(value_part));
            } catch (const std::exception&) {
                return 0;
            }
        }
    }
    return 0;
}

double kb_to_mb(size_t kb) {
    return static_cast<double>(kb) / 1024.0;
}

SimdMode parse_simd_mode(const std::string& value) {
    if (value == "auto") return SimdMode::Auto;
    if (value == "scalar") return SimdMode::Scalar;
    if (value == "avx2") return SimdMode::AVX2;
    if (value == "avx512") return SimdMode::AVX512;
    throw std::invalid_argument(
        "invalid simd_mode '" + value +
        "' (expected auto, scalar, avx2, or avx512)");
}

} // namespace

// Run command: ./release/test_ivf_clip_disk <data_dir> <nlist> <N> <quantile> [enable_prune] [simd_mode]
// ./release/test_ivf_clip_disk ./data/bytes 4096 200 0.9999 1 avx512
int main(int argc, char* argv[]) {
    if (argc < 5 || argc > 7) {
        std::cerr << "usage: ./test_ivf_clip_disk <data_dir> <nlist> <N> <quantile> "
                     "[enable_prune] [simd_mode]\n"
                  << "  simd_mode: auto (default), scalar, avx2, avx512\n"
                  << "example: ./test_ivf_clip_disk ./data/bytes 4096 100 0.9999 1 avx512\n";
        return 1;
    }

    std::string dir   = argv[1];
    int nlist = std::stoi(argv[2]);
    int N = std::stof(argv[3]);
    float quantile = std::stof(argv[4]);
    size_t page_kb = 4;
    bool enable_prune = (argc >= 6) ? (std::stoi(argv[5]) != 0) : true;
    const SimdMode simd_mode = (argc >= 7) ? parse_simd_mode(argv[6]) : SimdMode::Auto;
    if (!IndexIVFCLIPDisk::is_simd_mode_supported(simd_mode)) {
        throw std::invalid_argument(
            std::string("requested SIMD mode '") +
            IndexIVFCLIPDisk::simd_mode_name(simd_mode) +
            "' is not supported by this CPU/build");
    }
    size_t page_size = page_kb * 1024;
    int n_q = 3000;
    int n_v = 200;

    std::vector<int> nprobes;
    if (nlist <= 2000) {
        nprobes = {5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200};
        n_v = 1000;
    } else {
        nprobes = {5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500};
        n_v = 200;
    }

    if (!dir.empty() && dir.back() == '/') dir.pop_back();
    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    std::vector<uint8_t> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base.bvecs";
    if (!utils::read_bvecs_flat(data_path, xb, nb, d)) {
        std::cerr << "read base failed: " << prefix << "base.bvecs\n";
        return 1;
    }

    std::vector<uint8_t> xq;
    size_t nq;
    if (!utils::read_bvecs_flat(prefix + "query.bvecs", xq, nq, d)) {
        std::cerr << "read query failed: " << prefix << "query.bvecs\n";
        return 1;
    }

    std::vector<int32_t> gt;
    size_t ngt; int kgt;
    if (!utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || ngt != nq) {
        std::cerr << "read groundtruth failed: " << prefix << "groundtruth.ivecs\n";
        return 1;
    }
    const int lambda_nq = static_cast<int>(std::min<size_t>(nq, 1000));

    std::cout << "===== Dataset: " << dataset_name << " =====" << std::endl;
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << std::endl;
    std::cout << "page_kb = " << page_kb << std::endl;
    std::cout << "enable_prune = " << (enable_prune ? 1 : 0) << std::endl;
    std::cout << "requested SIMD mode = "
              << IndexIVFCLIPDisk::simd_mode_name(simd_mode) << std::endl;

    std::string index_path = dir + "/index/IVFCLIPDisk_u8_nlist" + std::to_string(nlist) +
                             "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) +
                             "_page" + std::to_string(page_kb) + "kb.bin";
    std::string trained_path = dir + "/index/trained_IVFCLIPDisk_u8_nlist" + std::to_string(nlist) + ".bin";
    std::string disk_path = dir + "/index/IVFCLIPDisk_u8_nlist" + std::to_string(nlist) +
                            "_page" + std::to_string(page_kb) + "kb.data";
    const std::string buildtime_path = dir + "/index/buildTime.csv";
    std::filesystem::create_directories(std::filesystem::path(index_path).parent_path());
    bool load = std::filesystem::exists(index_path);

    std::unique_ptr<faiss::IndexFlat> quantizer;
    std::unique_ptr<vlsm::IndexIVFCLIPDisk> index;

    auto print_lambda_values = [](const vlsm::IndexIVFCLIPDisk& idx, const char* tag) {
        std::cout << tag << " lambda stats: minDist=" << idx.minDist
                  << ", step=" << idx.step
                  << ", N=" << idx.N << std::endl;
        std::cout << tag << " lambdas: ";
        for (size_t i = 0; i < idx.lambdas.size(); ++i) {
            std::cout << std::fixed << std::setprecision(6) << idx.lambdas[i];
            if (i + 1 != idx.lambdas.size()) std::cout << ", ";
        }
        std::cout << std::endl;
    };

    if (!load) {
        omp_set_num_threads(64);
        const std::string index_dir  = dir + "/index";
        const std::string index_prefix = "IVFCLIPDisk_u8_nlist" + std::to_string(nlist);
        std::optional<std::string> opt_existing = vlsm::utils::find_index_by_prefix(index_dir, index_prefix);
        if (opt_existing) {
            const std::string& candidate = *opt_existing;
            if (candidate.size() < 4 || candidate.substr(candidate.size() - 4) != ".bin") {
                std::cout << "Skipping non-meta index candidate: " << candidate << std::endl;
                opt_existing.reset();
            }
        }

        if (opt_existing) {
            const std::string& index_file = *opt_existing;
            std::cout << "Existing index detected, loading: " << index_file << std::endl;

            index = vlsm::IndexIVFCLIPDisk::load_index(index_file);
            index->set_simd_mode(simd_mode);
            const size_t loaded_page_kb = index->page_size / 1024;
            if (loaded_page_kb == page_kb) {
                std::cout << "Recalculating lambda ..." << std::endl;
                auto start = std::chrono::high_resolution_clock::now();
                // index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
                index->compute_lambda_by_par(lambda_nq, xq.data(), n_q, n_v, N, quantile);
                auto end = std::chrono::high_resolution_clock::now();
                (void)start;
                (void)end;

                std::cout << "Lambda updated, saving to: " << index_path << std::endl;
                index->save_index(index_path);
            } else {
                std::cout << "Existing index uses " << loaded_page_kb
                          << " KB pages, but requested page size is "
                          << page_kb
                          << " KB. Rebuilding index and regenerating disk data."
                          << std::endl;
                index.reset();
            }
        }

        if (!index) {
            auto start = std::chrono::high_resolution_clock::now();

            if (!std::filesystem::exists(trained_path)) {
                const std::string legacy_prefix = "trained_IVFCLIPDisk_u8_nlist" + std::to_string(nlist);
                std::optional<std::string> opt_trained_legacy = vlsm::utils::find_index_by_prefix(dir + "/index", legacy_prefix);
                if (opt_trained_legacy) {
                    std::cout << "Renaming legacy trained coarse quantizer: " << *opt_trained_legacy
                              << " -> " << trained_path << std::endl;
                    std::filesystem::rename(*opt_trained_legacy, trained_path);
                }
            }

            if (std::filesystem::exists(trained_path)) {
                std::cout << "Loading trained coarse quantizer from: " << trained_path << std::endl;
                auto trained_index = vlsm::IndexIVFCLIPDisk::load_index(trained_path);
                const auto* trained_quantizer = dynamic_cast<const faiss::IndexFlat*>(trained_index->quantizer_holder.get());
                if (!trained_quantizer) {
                    throw std::runtime_error("trained coarse quantizer is not IndexFlat");
                }

                auto rebuilt_quantizer = std::make_unique<faiss::IndexFlatL2>(d);
                rebuilt_quantizer->add(nlist, trained_quantizer->get_xb());
                index = std::make_unique<vlsm::IndexIVFCLIPDisk>(std::move(rebuilt_quantizer), d, nlist, disk_path, page_size);
                index->is_trained = true;
                index->set_simd_mode(simd_mode);
            } else {
                quantizer = std::make_unique<faiss::IndexFlatL2>(d);
                index = std::make_unique<vlsm::IndexIVFCLIPDisk>(std::move(quantizer), d, nlist, disk_path, page_size);
                index->set_simd_mode(simd_mode);
                index->cp.max_points_per_centroid = 256;
                index->cp.min_points_per_centroid = 1;
                index->cp.niter = 20;
                index->cp.seed = 6666;

                std::cout << "Training index ..." << std::endl;
                index->train(nb, xb.data());

                std::cout << "Saving trained coarse quantizer to: " << trained_path << std::endl;
                index->save_index(trained_path);
            }

            std::cout << "Adding data ..." << std::endl;
            index->add(nb, xb.data());
            std::cout << "Computing lambda ..." << std::endl;
            // index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
            index->compute_lambda_by_par(lambda_nq, xq.data(), n_q, n_v, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
            std::cout << "Index built, nlist=" << nlist << std::endl;
            index->save_index(index_path);

            std::chrono::duration<double> training_time = end - start;
            std::filesystem::path index_file_path(index_path);
            std::uintmax_t ivf_size_bytes = std::filesystem::file_size(index_path);
            std::uintmax_t data_size_bytes = std::filesystem::file_size(disk_path);
            double ivf_size_mb = static_cast<double>(ivf_size_bytes) / (1024 * 1024);
            double data_size_mb = static_cast<double>(data_size_bytes) / (1024 * 1024);
            double index_size_mb = ivf_size_mb + data_size_mb;

            std::ofstream buildtime_file(buildtime_path, std::ios::app);
            if (buildtime_file.is_open()) {
                buildtime_file << index_path << std::endl;
                buildtime_file << "Training time: " << training_time.count() << " seconds" << std::endl;
                buildtime_file << "IVF structure size: " << ivf_size_mb << " MB" << std::endl;
                buildtime_file << "Data size: " << data_size_mb << " MB" << std::endl;
                buildtime_file << "Index size: " << index_size_mb << " MB" << std::endl;
            } else {
                std::cerr << "Failed to open buildtime file: " << buildtime_path << std::endl;
            }
        }
    } else {
        std::cout << "loading index from " << index_path << '\n';
        index = vlsm::IndexIVFCLIPDisk::load_index(index_path, disk_path);
        print_lambda_values(*index, "Loaded");
    }

    index->set_simd_mode(simd_mode);
    std::cout << "effective SIMD mode = "
              << IndexIVFCLIPDisk::simd_mode_name(index->effective_simd_mode())
              << std::endl;

    std::cout << "\n===== Query Test =====" << std::endl;
    const int k_query = std::min(kgt, 10);

    std::vector<faiss::idx_t> I(k_query);
    std::vector<float> D(k_query);

    std::string result_path = "results/QPSRecall_" + dataset_name + "_IVFCLIPDisk_k" +
                              std::to_string(k_query) + "_page" + std::to_string(page_kb) + "kb.csv";
    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe, "
                    << "IO_pages, PeakRSSMB, PeakRSSDeltaMB\n";
    }

    result_file << index_path << "\n";

    for (size_t i = 0; i < nprobes.size(); i++) {
        size_t nprobe = nprobes[i];
        index->nprobe = nprobe;

        std::cout << "k = " << k_query << " nprobe = " << nprobe << std::endl;

        double total_ms = 0.0;
        double total_recall = 0.0;
        double total_scanlist = 0.0;
        double actual_scanlist = 0.0;
        double total_scanobj = 0.0;
        double actual_scanobj = 0.0;
        double total_io_pages = 0.0;
        const size_t query_rss_before_kb = read_proc_status_kb("VmRSS:");
        size_t query_peak_rss_kb = query_rss_before_kb;

        nq = std::min<size_t>(500, nq);
        for (size_t qi = 0; qi < nq; ++qi) {
            DiskIVFStats my_stats;

            auto t0 = std::chrono::steady_clock::now();
            if (enable_prune) {
                index->search(1, xq.data() + qi * d, k_query,
                              D.data(), I.data(), nullptr, &my_stats.base);
            } else {
                index->search_origin(1, xq.data() + qi * d, k_query,
                                     D.data(), I.data(), nullptr, &my_stats.base);
            }
            auto t1 = std::chrono::steady_clock::now();

            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            total_recall += recall;

            total_scanlist += my_stats.total_scanlist;
            actual_scanlist += my_stats.base.nlist;
            total_scanobj += my_stats.total_scanobj;
            actual_scanobj += my_stats.base.ndis;
            total_io_pages += my_stats.io_pages_read;
            query_peak_rss_kb = std::max(query_peak_rss_kb, read_proc_status_kb("VmRSS:"));
        }

        double avg_ms = total_ms / nq;
        double qps    = 1000.0 / avg_ms;
        double avg_recall = total_recall / nq;

        double avg_totallist = total_scanlist / nq;
        double avg_actuallist = actual_scanlist / nq;
        double avg_totalscanobj = total_scanobj / nq;
        double avg_actualscanobj = actual_scanobj / nq;
        double ratio_pruning = (total_scanobj > 0.0) ? (1 - actual_scanobj / total_scanobj) : 0.0;
        double avg_io_pages = total_io_pages / nq;
        double query_peak_rss_mb = kb_to_mb(query_peak_rss_kb);
        double query_peak_rss_delta_mb = kb_to_mb(query_peak_rss_kb - query_rss_before_kb);

        std::cout << "Average query time: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "total_scan_nlist: " << std::fixed << std::setprecision(3) << avg_totallist << std::endl;
        std::cout << "actual_scan_nlist: " << std::fixed << std::setprecision(3) << avg_actuallist << std::endl;
        std::cout << "total_scanobj: " << std::fixed << std::setprecision(3) << avg_totalscanobj << std::endl;
        std::cout << "actual_scanobj: " << std::fixed << std::setprecision(3) << avg_actualscanobj << std::endl;
        std::cout << "Pruning ratio: " << std::fixed << std::setprecision(3) << ratio_pruning << std::endl;
        std::cout << "IO pages: " << std::fixed << std::setprecision(3) << avg_io_pages << std::endl;
        std::cout << "Peak RSS during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_mb << " MB" << std::endl;
        std::cout << "Peak RSS delta during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_delta_mb << " MB" << std::endl;

        result_file << qps << ","
                    << avg_recall << ","
                    << avg_totalscanobj << ","
                    << avg_actualscanobj << ","
                    << ratio_pruning << ","
                    << nprobe << ","
                    << avg_actuallist << ","
                    << avg_io_pages << ","
                    << query_peak_rss_mb << ","
                    << query_peak_rss_delta_mb << "\n";

        if (result_file.fail()) {
            std::cerr << "Failed to write to result file: " << result_path << std::endl;
        }
    }

    return 0;
}
