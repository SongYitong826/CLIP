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
// ./release/test_vlsm2 /storage/vector_data/sift 4096 0.991 0.999
int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "usage: ./release/test_vlsm2 <data_dir> <nlist> <quantile1> <quantile2>\n"
                  << "example: ./release/test_vlsm2 /storage/vector_data/sift 4096 0.999 0.999\n";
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

    std::vector<faiss::idx_t> I(k_query);
    std::vector<float> D(k_query);  

    std::vector<int> data_count;
    std::vector<double> avg_query_ms;
    data_count.reserve((nb - start_num) / 5000 + 3);
    avg_query_ms.reserve((nb - start_num) / 5000 + 3);

    double total_add_ms = 0.0;

    std::cout << "\nStarting insertion and periodic query latency measurement...\n";
    for(int i=start_num; i<nb; i++){
        int check_i = i - start_num;
        if((check_i + 1) % 10000 == 0 || check_i % 10000 == 0){
            // std::cout << "Inserted " << i << " vectors. Performing query latency test..." << std::endl;
            auto t0 = std::chrono::high_resolution_clock::now();
            MyIVFStats my_stats;
            for (size_t qi = 0; qi < nq; ++qi) {
                vlsm->search_flatten(xq.data() + qi * d, k_query, D.data(), I.data(), &my_stats.base);
            }
            auto t1 = std::chrono::high_resolution_clock::now();
            double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            double avg_ms = total_ms / static_cast<double>(nq);
            data_count.emplace_back(i);
            avg_query_ms.emplace_back(avg_ms);
            std::cout << "Inserted " << i << " vectors, Avg Query Time: " << std::setprecision(6) << avg_ms << " ms" << std::endl;
        }

        auto a0 = std::chrono::high_resolution_clock::now();
        vlsm->buffer.add(xb.data() + i * d, static_cast<faiss::idx_t>(i));
        auto a1 = std::chrono::high_resolution_clock::now();
        total_add_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();

        if(vlsm->buffer.full()){
            vlsm->merge();
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    MyIVFStats my_stats;
    for (size_t qi = 0; qi < nq; ++qi) {
        vlsm->search_flatten(xq.data() + qi * d, k_query, D.data(), I.data(), &my_stats.base);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avg_ms = total_ms / static_cast<double>(nq);
    data_count.emplace_back(nb);
    avg_query_ms.emplace_back(avg_ms);
    std::cout << "Inserted " << nb << " vectors, Avg Query Time: " << std::setprecision(6) << avg_ms << " ms" << std::endl;

    // Write CSV
    const std::string result_path = "results/Latency_" + dataset_name + "_VLSM_k" + std::to_string(k_query) + ".csv";

    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file) {
        std::cerr << "Failed to open result file: " << result_path << "\n";
        return 1;
    }

    result_file << "IndexDir: " << index_dir << "\n";
    result_file << "(InsertedCount, AvgQueryTime_ms)\n";
    for (size_t j = 0; j < data_count.size(); ++j) {
        result_file << data_count[j] << "," << std::setprecision(6) << avg_query_ms[j] << "\n";
    }

    size_t num_add = nb - start_num;
    double avg_add_ms = total_add_ms / static_cast<double>(num_add);
    result_file << "AvgAddTime_ms: " << std::setprecision(8) << avg_add_ms << "\n";
    
    
    return 0;
}