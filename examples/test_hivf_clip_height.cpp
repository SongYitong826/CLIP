#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <chrono>
#include <optional>
#include <omp.h>

#include "clip_benchmark_config.h"
#include "index_hivf_clip.h"
#include "index_ivf_clip.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

// Run command:
// ./release/test_hivf_clip_height <data_dir> <nlist> <height> <quantile1> <quantile2>
int main(int argc, char* argv[]) {
    if (argc != 6) {
        std::cerr << "usage: ./release/test_hivf_clip_height <data_dir> <nlist> <height> <quantile1> <quantile2>\n";
        return 1;
    }

    std::string dir = argv[1];
    int nlist = std::stoi(argv[2]);
    int height = std::stoi(argv[3]);
    float quantile = std::stof(argv[4]);
    float quantile_2 = std::stof(argv[5]);

    std::vector<float> nprobes;

    // nprobes = {40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500}; // sift, deep
    // nprobes = {50, 60, 70, 80, 100, 120, 150, 180}; // sift1m
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 550, 650}; // glove
        // nprobes = {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // tiny
        // nprobes = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60}; // msong
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500}; // gist
        nprobes = {60,80,100,150};
        //  nprobes = {100,180,250,400};

    const int N = kHivfLeafBins;
    int n_q = 3000;
    int n_v = 3000;

    const int N_2 = kHivfHierarchyBins;
    int n_q_2 = 30000;
    int n_v_2 = 500;

    if (!dir.empty() && dir.back() == '/') dir.pop_back();
    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    std::vector<float> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base.fvecs";
    if (!utils::read_fvecs_flat(data_path, xb, nb, d)) {
        std::cerr << "read base failed: " << data_path << "\n";
        return 1;
    }

    std::vector<float> xq;
    size_t nq;
    if (!utils::read_fvecs_flat(prefix + "query.fvecs", xq, nq, d)) {
        std::cerr << "read query failed: " << prefix << "query.fvecs\n";
        return 1;
    }

    std::vector<int32_t> gt;
    size_t ngt; int kgt;
    if (!utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || ngt != nq) {
        std::cerr << "read groundtruth failed: " << prefix << "groundtruth.ivecs\n";
        return 1;
    }

    std::cout << "===== Dataset: " << dataset_name << " =====\n";
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << "\n";

    const std::string index_dir = dir + "/index";
    std::filesystem::create_directories(index_dir);

    std::string result_path = "results/QPSRecall_" + dataset_name + "_HIVFHeight_k" +
                              std::to_string(std::min(kgt, 10)) + ".csv";
    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }
    if (result_file.tellp() == 0) {
        result_file << "height, nprobe, Actual_nlist, QPS, Recall, Origin DC, Actual DC, Pruning_ratio\n";
    }

    const int k_query = std::min(kgt, 10);
    std::vector<faiss::idx_t> I(k_query);
    std::vector<float> D(k_query);

    nq = std::min<size_t>(500, nq);

    std::unique_ptr<vlsm::IndexIVFCLIP> ivf_index;
    std::unique_ptr<vlsm::IndexHIVFCLIP> hivf_index;
    std::string ivf_path = index_dir + "/IVFCLIP_nlist" + std::to_string(nlist) +
                           "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) +
                           ".bin";
    std::string hivf_path;
    if (height == 1) {
        if (std::filesystem::exists(ivf_path)) {
            std::cout << "Loading IVFCLIP index from: " << ivf_path << std::endl;
            ivf_index = vlsm::IndexIVFCLIP::load_index(ivf_path, xb.data(), nb);
        }
        else{
            const std::string index_prefix = "IVFCLIP_nlist" + std::to_string(nlist);
            std::optional<std::string> opt_existing = vlsm::utils::find_index_by_prefix(index_dir, index_prefix);

            omp_set_num_threads(64);
            if (opt_existing) {                      // ---- Case A: Read existing index ----
                const std::string& index_file = *opt_existing;
                std::cout << "Existing index detected, loading: " << index_file << std::endl;

                ivf_index = vlsm::IndexIVFCLIP::load_index(index_file, xb.data(), nb);  // Load structure + old lambda

                std::cout << "Recalculating lambda ..." << std::endl;
                auto start = std::chrono::high_resolution_clock::now();
                ivf_index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
                auto end = std::chrono::high_resolution_clock::now();

                std::cout << "Lambda updated, saving to: " << ivf_path << std::endl;
                ivf_index->save_index(ivf_path);
            }
            else {
                std::cout << "Building IVFCLIP index and saving to: " << ivf_path << std::endl;
                auto quantizer = std::make_unique<faiss::IndexFlatL2>(d);
                ivf_index = std::make_unique<vlsm::IndexIVFCLIP>(std::move(quantizer), d, nlist);
                ivf_index->train(nb, xb.data());
                ivf_index->add(nb, xb.data());
                ivf_index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
                ivf_index->save_index(ivf_path);
            }
        }
    }
    else {
        hivf_path = index_dir + "/HIVFCLIP_nlist" + std::to_string(nlist) +
                                "_N" + std::to_string(N_2) + "_quantile" + std::to_string(quantile_2) +
                                "_height" + std::to_string(height) + ".bin";
        if (std::filesystem::exists(hivf_path)) {
            std::cout << "Loading HIVFCLIP index from: " << hivf_path << std::endl;
            hivf_index = vlsm::IndexHIVFCLIP::load_index(hivf_path, ivf_path, xb.data(), nb);
        } else {
            std::cout << "Building HIVFCLIP index and saving to: " << hivf_path << std::endl;
            hivf_index = std::make_unique<vlsm::IndexHIVFCLIP>(d, faiss::METRIC_L2);
            hivf_index->buildIndex(index_dir, ivf_path, nlist,
                                   height, nb, xb.data(),
                                   n_q, n_v, N, quantile,
                                   n_q_2, n_v_2, N_2, quantile_2);
            hivf_index->save_index(hivf_path, ivf_path);
        }
    }

    result_file << ivf_path << "\n";
    if(height > 1)
        result_file << hivf_path << "\n";

    for (size_t pi = 0; pi < nprobes.size(); ++pi) {
        int nprobe = static_cast<int>(nprobes[pi]);

        double total_ms = 0.0;
        double total_recall = 0.0;

        double total_scanobj = 0.0;
        double actual_scanobj = 0.0;
        double actual_scanlist = 0.0;

        for (size_t qi = 0; qi < nq; ++qi) {
            if (height == 1) {
                MyIVFStats my_stats;
                auto t0 = std::chrono::steady_clock::now();
                ivf_index->nprobe = nprobe;
                ivf_index->search(1, xq.data() + qi * d, k_query,
                                  D.data(), I.data(), nullptr, &my_stats.base);
                auto t1 = std::chrono::steady_clock::now();
                total_ms += vlsm::utils::ms_elapsed(t0, t1);

                total_scanobj += my_stats.total_scanobj;
                actual_scanobj += my_stats.base.ndis;
                actual_scanlist += my_stats.base.nlist;
            } else {
                MyIVFStats my_stats;
                hivf_index->search_statistics(1, xq.data() + qi * d, k_query,
                                              D.data(), I.data(), nullptr, &my_stats.base);
                auto t0 = std::chrono::steady_clock::now();
                hivf_index->nprobe = nprobe;
                hivf_index->search(1, xq.data() + qi * d, k_query,
                                   D.data(), I.data(), nullptr, &my_stats.base);
                auto t1 = std::chrono::steady_clock::now();
                total_ms += vlsm::utils::ms_elapsed(t0, t1);

                total_scanobj += my_stats.total_scanobj;
                actual_scanobj += my_stats.base.ndis;
                actual_scanlist += my_stats.base.nlist;
            }
            total_recall += vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
        }

        double avg_ms = total_ms / nq;
        double qps = 1000.0 / avg_ms;
        double avg_recall = total_recall / nq;

        double avg_totalscanobj = total_scanobj / nq;
        double avg_actualscanobj = actual_scanobj / nq;
        double ratio_pruning = (total_scanobj > 0.0) ? (1.0 - actual_scanobj / total_scanobj) : 0.0;
        double avg_actualscanlist = actual_scanlist / nq;

        std::cout << "height=" << height
                  << " nprobe=" << nprobe
                  << " actual_nlist=" << std::fixed << std::setprecision(3) << avg_actualscanlist
                  << " QPS=" << qps
                  << " Recall@" << k_query << "=" << std::fixed << std::setprecision(6) << avg_recall
                  << " OriginDC=" << std::fixed << std::setprecision(3) << avg_totalscanobj
                  << " ActualDC=" << std::fixed << std::setprecision(3) << avg_actualscanobj
                  << " Pruning=" << std::fixed << std::setprecision(3) << ratio_pruning
                  << std::endl;

        result_file << height << ","
                    << nprobe << ","
                    << avg_actualscanlist << ","
                    << qps << ","
                    << avg_recall << ","
                    << avg_totalscanobj << ","
                    << avg_actualscanobj << ","
                    << ratio_pruning << "\n";
    }

    return 0;
}
