#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <iostream>
#include <vector>
#include <limits>
#include <iomanip>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <chrono>
#include <optional>
#include <numeric>

#include "index_hivf_clip.h"
#include "index_ivf_clip.h"
#include "utils/io.h"
#include "utils/utils.h"
#include "index_vlsm.h"

using namespace vlsm;

namespace {

struct EvalResult {
    int data_num = 0;
    double avg_query_ms = 0.0;
    double avg_add_ms = 0.0;
    double recall = 0.0;
};

std::optional<std::string> resolve_groundtruth_path(const std::string& dir,
                                                    const std::string& dataset_name,
                                                    int data_num_k) {
    const std::string base = dir + "/" + dataset_name + "_groundtruth_" + std::to_string(data_num_k) + "k";
    if (std::filesystem::exists(base)) {
        return base;
    }
    if (std::filesystem::exists(base + ".ivecs")) {
        return base + ".ivecs";
    }
    return std::nullopt;
}

std::optional<EvalResult> evaluate_checkpoint(VLSMIndex* vlsm,
                                              const std::string& dir,
                                              const std::string& dataset_name,
                                              const float* xq,
                                              size_t nq,
                                              int d,
                                              int k_query,
                                              int data_num,
                                              double avg_add_ms) {
    const int data_num_k = data_num / 1000;
    const auto gt_path = resolve_groundtruth_path(dir, dataset_name, data_num_k);
    if (!gt_path.has_value()) {
        std::cerr << "groundtruth file not found for " << data_num_k << "k under " << dir << "\n";
        return std::nullopt;
    }

    std::vector<int32_t> gt;
    size_t ngt = 0;
    int kgt = 0;
    if (!utils::read_ivecs_flat(*gt_path, gt, ngt, kgt) || ngt < nq) {
        std::cerr << "read groundtruth failed: " << *gt_path << "\n";
        return std::nullopt;
    }
    if (kgt < k_query) {
        std::cerr << "groundtruth width " << kgt << " is smaller than k_query " << k_query
                  << " in " << *gt_path << "\n";
        return std::nullopt;
    }

    std::vector<faiss::idx_t> I(k_query);
    std::vector<float> D(k_query);

    MyIVFStats my_stats;
    double total_recall = 0.0;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (size_t qi = 0; qi < nq; ++qi) {
        vlsm->search_flatten(xq + qi * d, k_query, D.data(), I.data(), &my_stats.base);
        total_recall += utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    EvalResult result;
    result.data_num = data_num;
    result.avg_query_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(nq);
    result.avg_add_ms = avg_add_ms;
    result.recall = total_recall / static_cast<double>(nq);
    return result;
}

}  // namespace

// Run command:
// ./release/test_vlsm2 ./data/sift 4096 0.991 0.999
int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "usage: ./release/test_vlsm2 <data_dir> <nlist> <quantile1> <quantile2>\n"
                  << "example: ./release/test_vlsm2 ./data/sift 4096 0.999 0.999\n";
        return 1;
    }

    std::string dir = argv[1];
    size_t nlist = std::stoi(argv[2]);
    float quantile = std::stof(argv[3]);
    float quantile_2 = std::stof(argv[4]);
    // std::vector<float> nprobes;
    
    float nn = 0.8;
    int start_num = nn * 1000000;
    std::string suffix = utils::format_with_m(nn);
    const int k_query = 10;
    const int eval_step = 25000;
    const int eval_end_num = 1050000;
    
    float nprobe = 400;

    size_t buffer_capacity = 10000;
    size_t n_levels = 3;
    std::vector<size_t> capacities = {100000, 1000000, 10000000};

    if (!dir.empty() && dir.back() == '/') dir.pop_back();

    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    // === 1. Read data ===
    std::vector<float> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base_1050k.fvecs";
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

    std::cout << "===== Dataset: " << dataset_name << " =====\n";
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << "\n";
    nq = std::min(size_t(100), nq);


    std::cout << "\n===== Insert and Query Test =====" << std::endl;
    
    std::string index_dir = dir + "/index_"+ suffix + "/VLSMIndex";
    std::string index_path = index_dir + "/VLSM_BC" + std::to_string(buffer_capacity) + 
                                    "_NL" + std::to_string(n_levels) + 
                                    "_LC";
    for (size_t v : capacities) index_path += std::to_string(v) + "_";
    index_path += ".bin";

    std::cout << "Index path: " << index_path << std::endl;
  
    std::unique_ptr<VLSMIndex> vlsm;
    bool idx_exist = std::filesystem::exists(index_path);
    if (idx_exist) {   
        vlsm = vlsm::VLSMIndex::load_index(index_path, xb.data(), nb);
        std::cout << "-------------Current VLSM-----------------" << std::endl;
        std::cout << "Buffer has " << vlsm->buffer.count << " data" << std::endl;
        std::cout << "Level 0 has " << vlsm->levels[0]->ntotal << " data, nlist = " << vlsm->levels[0]->nlist << std::endl;
        std::cout << "Level 1 has " << vlsm->levels[1]->ntotal << " data, nlist = " << vlsm->levels[1]->nlist << std::endl;
        std::cout << "Level 2 has " << vlsm->levels[2]->ntotal << " data, nlist = " << vlsm->levels[2]->nlist << std::endl;
        std::cout << "------------------------------------------" << std::endl;
    }
    else {
        vlsm = std::make_unique<VLSMIndex>(d, index_dir, buffer_capacity, n_levels, nlist, capacities);
        vlsm->quantile = quantile;
        vlsm->quantile2 = quantile_2;
        for(int i=0; i<start_num; i++){
            vlsm->buffer.add(xb.data() + i * d, i);
            if(vlsm->buffer.full()){
                vlsm->merge();
            }
        }
        vlsm->save_index();
        std::cout << "Pre-inserted " << start_num << " vectors into VLSM." << std::endl;
    }

    vlsm->set_nprobe(nprobe, nprobe);

    std::vector<EvalResult> eval_results;
    const int max_eval_num = std::min<int>(static_cast<int>(nb), eval_end_num);
    const size_t eval_slots =
        max_eval_num >= start_num ? static_cast<size_t>((max_eval_num - start_num) / eval_step + 1) : 0;
    eval_results.reserve(eval_slots);

    std::cout << "\nStarting insertion and periodic query/recall measurement...\n";

    if (const auto result = evaluate_checkpoint(
            vlsm.get(), dir, dataset_name, xq.data(), nq, d, k_query, start_num, 0.0)) {
        eval_results.push_back(*result);
        std::cout << "Data " << start_num
                  << ", Avg Query Time: " << std::setprecision(6) << result->avg_query_ms
                  << " ms, Avg Add Time: " << result->avg_add_ms
                  << " ms, Recall@" << k_query << ": " << std::fixed << std::setprecision(6)
                  << result->recall << std::defaultfloat << std::endl;
    } else {
        return 1;
    }

    int next_eval_num = start_num + eval_step;
    double interval_add_ms = 0.0;
    int interval_add_count = 0;

    for (int i = start_num; i < nb && next_eval_num <= max_eval_num; ++i) {
        auto a0 = std::chrono::high_resolution_clock::now();
        vlsm->buffer.add(xb.data() + i * d, static_cast<faiss::idx_t>(i));
        auto a1 = std::chrono::high_resolution_clock::now();
        interval_add_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
        ++interval_add_count;

        if (vlsm->buffer.full()) {
            vlsm->merge();
        }

        const int current_num = i + 1;
        if (current_num == next_eval_num) {
            const double avg_add_ms =
                interval_add_count > 0 ? interval_add_ms / static_cast<double>(interval_add_count) : 0.0;
            if (const auto result = evaluate_checkpoint(
                    vlsm.get(), dir, dataset_name, xq.data(), nq, d, k_query, current_num, avg_add_ms)) {
                eval_results.push_back(*result);
                std::cout << "Data " << current_num
                          << ", Avg Query Time: " << std::setprecision(6) << result->avg_query_ms
                          << " ms, Avg Add Time: " << result->avg_add_ms
                          << " ms, Recall@" << k_query << ": " << std::fixed << std::setprecision(6)
                          << result->recall << std::defaultfloat << std::endl;
            } else {
                return 1;
            }
            interval_add_ms = 0.0;
            interval_add_count = 0;
            next_eval_num += eval_step;
        }
    }

    // Write CSV
    const std::string result_path = "results/Latency_" + dataset_name + "_VLSM_k" + std::to_string(k_query) + ".csv";

    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file) {
        std::cerr << "Failed to open result file: " << result_path << "\n";
        return 1;
    }

    result_file << "IndexDir: " << index_dir << "\n";
    result_file << "DataCount,AvgQueryTime_ms,AvgAddTime_ms,Recall\n";
    for (const auto& result : eval_results) {
        result_file << result.data_num << ","
                    << std::setprecision(6) << result.avg_query_ms << ","
                    << std::setprecision(8) << result.avg_add_ms << ","
                    << std::setprecision(6) << result.recall << "\n";
    }
    
    return 0;
}
