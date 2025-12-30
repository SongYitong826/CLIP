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

// Run command:
// ./release/test_vlsm /storage/vector_data/msong 4096 0.991 0.999
int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "usage: ./release/test_vlsm <data_dir> <nlist> <quantile1> <quantile2>\n"
                  << "example: ./release/test_vlsm /storage/vector_data/msong 4096 0.999 0.999\n";
        return 1;
    }

    std::string dir = argv[1];
    size_t nlist = std::stoi(argv[2]);
    float quantile = std::stof(argv[3]);
    float quantile_2 = std::stof(argv[4]);
    std::vector<float> nprobes;
    
    // float nn = 0.2;
    // int limit = nn * 1000000;
    // std::string suffix = utils::format_with_m(nn);
    
    nprobes = {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500}; // sift, deep
        // nprobes = {100, 120, 150, 180, 200, 250, 300, 350, 400, 500, 600, 700, 800, 900, 1000}; // glove
        // nprobes = {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // tiny
        // nprobes = {5, 8, 10, 12, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60, 70}; // msong
        // nprobes = {20, 30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // gist
        // nprobes = {600};

    size_t buffer_capacity = 10000;
    size_t n_levels = 3;
    std::vector<size_t> capacities = {100000, 1000000, 10000000};

    if (!dir.empty() && dir.back() == '/') dir.pop_back();

    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    // === 1. Read data ===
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
    // std::string gt_name = prefix + "groundtruth_" + suffix + ".ivecs";
    // if (!utils::read_ivecs_flat(gt_name, gt, ngt, kgt) || ngt != nq) {
    if (!utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || ngt != nq) {
        std::cerr << "read groundtruth failed: " << prefix << "groundtruth.ivecs\n";
        // std::cerr << "read groundtruth failed: " << gt_name << "\n";
        return 1;
    }

    std::cout << "===== Dataset: " << dataset_name << " =====\n";
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << "\n";


    std::cout << "\n===== Build Test =====" << std::endl;
    
    // std::string index_dir = dir + "/index_"+ suffix + "/VLSMIndex";
    std::string index_dir = dir + "/index/VLSMIndex";
    std::string index_path = index_dir + "/VLSM_BC" + std::to_string(buffer_capacity) + 
                                    "_NL" + std::to_string(n_levels) + 
                                    "_LC";
    for (size_t v : capacities) index_path += std::to_string(v) + "_";
    index_path += ".bin";

    const std::string buildtime_path = dir + "/index/VLSMIndex/buildTime.csv"; 
    std::filesystem::create_directories(std::filesystem::path(buildtime_path).parent_path());
    
    // Build index, statistics, export
    std::unique_ptr<VLSMIndex> vlsm;
    bool load = std::filesystem::exists(index_path);
    if (!load) {   
        vlsm = std::make_unique<VLSMIndex>(d, index_dir, buffer_capacity, n_levels, nlist, capacities);
        vlsm->quantile = quantile;
        vlsm->quantile2 = quantile_2;
        std::chrono::duration<double> total_add_time(0.0);
        std::vector<std::chrono::duration<double>> merge_times;
        merge_times.reserve(100);

        auto start = std::chrono::high_resolution_clock::now();
        // for(int i=0; i<limit; i++){
        for(int i=0; i<nb; i++){
            auto t0 = std::chrono::high_resolution_clock::now();
            vlsm->buffer.add(xb.data() + i * d, i);
            auto t1 = std::chrono::high_resolution_clock::now();
            total_add_time += (t1 - t0);

            if(vlsm->buffer.full()){
                auto t2 = std::chrono::high_resolution_clock::now();
                vlsm->merge();
                auto t3 = std::chrono::high_resolution_clock::now();
                merge_times.push_back(t3 - t2);
            }
        }
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> total_build_time = end - start;

        vlsm->save_index();

        /* ---------- Calculate merge statistics ---------- */
        double merge_max = 0.0, merge_min = 0.0, merge_avg = 0.0;
        if (!merge_times.empty()) {
            auto minmax = std::minmax_element(merge_times.begin(), merge_times.end());
            merge_max = minmax.second->count();
            merge_min = minmax.first->count();
            merge_avg = std::accumulate(merge_times.begin(), merge_times.end(),
                                        std::chrono::duration<double>(0.0)).count() / merge_times.size();
        }

        /* ---------- Write CSV ---------- */
        std::ofstream buildtime_file(buildtime_path, std::ios::app);
        if (buildtime_file.is_open()) {
            buildtime_file << index_dir << '\n';
            buildtime_file << "Total build time: " << total_build_time.count() << " seconds\n";
            buildtime_file << "Average add time: " << (total_add_time.count() * 1000.0 / nb) << " ms\n";
            buildtime_file << "Max merge time: " << merge_max << " seconds\n";
            buildtime_file << "Min merge time: " << merge_min << " seconds\n";
            buildtime_file << "Average merge time: " << merge_avg << " seconds\n";
             // ---- Append: export detailed time for each merge (seconds) ----
             buildtime_file << "Merge count: " << merge_times.size() << "\n";
             buildtime_file << "Merge times (seconds):\n";
             for (size_t k = 0; k < merge_times.size(); ++k) {
                 buildtime_file << "merge_" << k << ": " << merge_times[k].count() << "\n";
             }
             buildtime_file << "----------------------------------------\n";
            buildtime_file.flush();
        } else {
            std::cerr << "Failed to open buildtime file: " << buildtime_path << '\n';
        }
    }else{
        // Load index directly
        std::cout << "loading index\n";
        vlsm = vlsm::VLSMIndex::load_index(index_path, xb.data(), nb);
        std::cout << "-------------Current VLSM-----------------" << std::endl;
        std::cout << "Buffer has " << vlsm->buffer.count << " data" << std::endl;
        std::cout << "Level 0 has " << vlsm->levels[0]->ntotal << " data, nlist = " << vlsm->levels[0]->nlist << std::endl;
        std::cout << "Level 1 has " << vlsm->levels[1]->ntotal << " data, nlist = " << vlsm->levels[1]->nlist << std::endl;
        std::cout << "Level 2 has " << vlsm->levels[2]->ntotal << " data, nlist = " << vlsm->levels[2]->nlist << std::endl;
        std::cout << "------------------------------------------" << std::endl;
    }


    // std::cout << "\n===== Query Test =====" << std::endl;
    // const int k_query = std::min(kgt, 10);

    // std::vector<faiss::idx_t> I(k_query);
    // std::vector<float> D(k_query);

    // // Open result file in append mode
    // const std::string result_path = "results/QPSRecall_" + dataset_name + "_VLSM_k" + std::to_string(k_query) + ".csv";
    // // const std::string result_path = "results/Scalability_" + dataset_name + "_VLSM_k" + std::to_string(k_query) + ".csv";
    // std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    // if (!result_file.is_open()) {
    //     std::cerr << "Failed to open result file: " << result_path << std::endl;
    //     return 1;
    // }

    // // Write header (if file is empty)
    // if (result_file.tellp() == 0) {
    //     result_file << "QPS, Recall, DC, nprobe \n";
    //     // result_file << "QPS, Recall, DC, nprobe, Scale \n";
    // }

    // for (size_t i = 0; i < nprobes.size(); i++) {
        
    //     int nprobe = nprobes[i];
    //     vlsm->set_nprobe(nprobe, nprobe);
        
    //     std::cout << "k = " << k_query << " nprobe = " << nprobe << std::endl;
        
    //     double total_ms = 0.0;
    //     double total_recall = 0.0;

    //     nq = std::min(size_t(500), nq);

    //     MyIVFStats my_stats; 
    //     for (size_t qi = 0; qi < nq; ++qi) {
    //         auto t0 = std::chrono::steady_clock::now();
    //         // vlsm->search(xq.data() + qi * d, k_query, D.data(), I.data(), &my_stats.base);
    //         vlsm->search_flatten(xq.data() + qi * d, k_query, D.data(), I.data(), &my_stats.base);
    //         auto t1 = std::chrono::steady_clock::now();

    //         total_ms += vlsm::utils::ms_elapsed(t0, t1);
    //         double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
    //         // std::cout << "True Dist: " ;
    //         // for(int ki=0; ki<k_query; ki++){
    //         //     int* gt_ptr = gt.data() + qi * kgt;
    //         //     float dis = faiss::fvec_L2sqr(xq.data() + qi * d, xb.data() + gt_ptr[ki] * d, d);
    //         //     std::cout << dis << ", ";
    //         // }
    //         // std::cout << std::endl;
    //         // std::cout << "Query " << qi << " recall: " << recall << std::endl;  
    //         total_recall += recall;
    //     }

    //     double avg_ms = total_ms / nq;
    //     double qps    = 1000.0 / avg_ms;
    //     double avg_recall = total_recall / nq;
    //     double avg_dc = my_stats.base.ndis / nq;

    //     std::cout << "Average query time: " << avg_ms << " ms" << std::endl;
    //     std::cout << "QPS: " << qps << std::endl;
    //     std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
    //     std::cout << "DC:" << std::fixed << std::setprecision(6) << avg_dc << std::endl;
        
    //     // Write results
    //     result_file << qps << ","
    //                 << avg_recall << ","
    //                 << avg_dc << ","
    //                 << nprobe << "\n";                 
    //     // result_file << qps << ","
    //     //             << avg_recall << ","
    //     //             << avg_dc << ","
    //     //             << nprobe << ","
    //     //             << suffix << "\n";     
    // }

    return 0;
}