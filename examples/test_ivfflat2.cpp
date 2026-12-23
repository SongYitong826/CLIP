#include <stdexcept>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVF.h> 
#include <faiss/index_io.h>
#include <faiss/Clustering.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdio> 
#include <filesystem>
#include <fstream>
#include <omp.h>
#include <string>
// #include <mkl.h>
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

} // namespace

// Run command: ./release/test_ivfflat2 <data_dir> <nlist>, e.g. ./release/test_ivfflat2 ./data/sift1m 4096
int main(int argc, char* argv[]) {
    std::cout << FAISS_VERSION_MAJOR << "." 
          << FAISS_VERSION_MINOR << "." 
          << FAISS_VERSION_PATCH << std::endl;
    // mkl_set_num_threads(1);
    if (argc != 3) {
        std::cerr << "usage: ./test_ivfflat2 <data_dir> <nlist>\n"
                  << "example: ./test_ivfflat2 ./data/sift1m 4096\n";
        return 1;
    }

    std::string dir   = argv[1];
    int nlist = std::stoi(argv[2]);

    std::vector<int> nprobes;
    if(nlist < 1500)
        nprobes = {5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150};
    else
        nprobes = {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400}; // sift, deep
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 550, 650}; // glove
        // nprobes = {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // tiny
        // nprobes = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60}; // msong
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500, 600}; // gist
        // nprobes = {60};

    /* 0. Extract dataset prefix from user input */
    if (!dir.empty() && dir.back() == '/') dir.pop_back(); /* Remove trailing slash */
    std::string dataset_name = std::filesystem::path(dir).filename().string(); /* Use last directory name as prefix */
    const std::string prefix = dir + "/" + dataset_name + "_";

    /* 1. Read data */
    std::vector<float> xb;
    size_t nb; int d;
    if (!utils::read_fvecs_flat(prefix + "base.fvecs", xb, nb, d)) {
        std::cerr << "read base failed: " << prefix << "base.fvecs\n";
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

    /* 2. Build index */
    std::cout << "===== Dataset: " << dataset_name << " =====" << std::endl;
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << std::endl;

    const std::string idxpath = dir + "/index/ivfflat_nlist"
                              + std::to_string(nlist) + ".faissindex";
    const std::string buildtime_path = dir + "/index/buildTime.csv";
    std::filesystem::create_directories(std::filesystem::path(idxpath).parent_path()); // Create directory if not exists
    bool load = std::filesystem::exists(idxpath);

    faiss::IndexIVFFlat* index = nullptr;
    if (!load) {  // ===== First time: train + add + save =====
        omp_set_num_threads(64);   // OpenMP threads
        auto quantizer = new faiss::IndexFlatL2(d);
        index = new faiss::IndexIVFFlat(quantizer, d, nlist);
        std::cout << "training IVFFlat, nlist=" << nlist << " ...\n";
        auto start = std::chrono::high_resolution_clock::now();
        index->cp.max_points_per_centroid = 500;
        index->cp.min_points_per_centroid = 30;
        index->cp.niter = 30;
        index->cp.seed = 6666;
        index->train(nb, xb.data());
        std::cout << "adding vectors ...\n";
        index->add(nb, xb.data());
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> training_time = end - start;
        std::cout << "saving -> " << idxpath << '\n';
        faiss::write_index(index, idxpath.c_str());

        // Get index file size and convert to MB
        std::filesystem::path index_file_path(idxpath);
        std::uintmax_t index_size_bytes = std::filesystem::file_size(idxpath);
        double index_size_mb = static_cast<double>(index_size_bytes) / (1024 * 1024);

        // Write to CSV file
        std::ofstream buildtime_file(buildtime_path, std::ios::app);
        if (buildtime_file.is_open()) {
            buildtime_file << idxpath << std::endl;
            buildtime_file << "Training time: " << training_time.count() << " seconds" << std::endl;
            buildtime_file << "Index size: " << index_size_mb << " MB" << std::endl;
        } else {
            std::cerr << "Failed to open buildtime file: " << buildtime_path << std::endl;
        }
    } else {  // ===== Existing: load from disk =====
        std::cout << "loading index from " << idxpath << '\n';
        faiss::Index* loaded = faiss::read_index(idxpath.c_str());
        index = dynamic_cast<faiss::IndexIVFFlat*>(loaded);
        if (!index) { std::cerr << "file exists but not IVFFlat\n"; return 1; }
    }

    /* 3. Query timing + recall accumulation */
    std::cout << "\n===== Query Test =====" << std::endl;
    const int k_query = std::min(kgt, 10); 
    
    // Open result file in append mode
    const std::string result_path = "results/QPSRecall_" + dataset_name +
                                    "_IVFFlat_k" + std::to_string(k_query) + ".csv";
    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    // Write header (if file is empty)
    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, PeakRSSMB, PeakRSSDeltaMB\n";
    }

    result_file << idxpath << "\n";

    nq = std::min(size_t(500), nq);
    for (size_t i = 0; i < nprobes.size(); i++) {
        size_t nprobe = nprobes[i];
        index->nprobe = nprobe;
        std::cout << "k = " << k_query << " nprobe = " << nprobe << std::endl;
        double total_ms = 0.0;
        double total_recall = 0.0;
        double total_scan = 0.0;
        const size_t query_rss_before_kb = read_proc_status_kb("VmRSS:");
        size_t query_peak_rss_kb = query_rss_before_kb;
        
        for (size_t qi = 0; qi < nq; ++qi) {

            faiss::IndexIVFStats stats;
            faiss::IVFSearchParameters params;
            params.nprobe = nprobe;
            std::vector<faiss::idx_t> keys(nprobe);
            std::vector<float> coarse_dis(nprobe);
            std::vector<faiss::idx_t> I(k_query);
            std::vector<float> D(k_query); 
            
            auto t0 = std::chrono::steady_clock::now();
            // index->search(1, xq.data() + qi * d, k_query, D.data(), I.data());
            index->quantizer->search(1, xq.data() + qi * d, nprobe,
                                    coarse_dis.data(), keys.data());

            index->search_preassigned(1, xq.data() + qi * d, k_query,
                                    keys.data(), coarse_dis.data(),
                                    D.data(), I.data(),
                                    false,        // store_pairs
                                    &params,      // use member nprobe/max_codes
                                    &stats);   // statistics

            auto t1 = std::chrono::steady_clock::now();

            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            float recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            total_recall += recall;
            // std::cout << "qi: " << qi << ", recall: " << recall <<std::endl;
            total_scan += stats.ndis;
            query_peak_rss_kb = std::max(query_peak_rss_kb, read_proc_status_kb("VmRSS:"));
            
        }

        double avg_ms = total_ms / nq;
        double qps    = 1000.0 / avg_ms;
        double avg_recall = total_recall / nq;
        double avg_scan = total_scan / nq; 
        double query_peak_rss_mb = kb_to_mb(query_peak_rss_kb);
        double query_peak_rss_delta_mb = kb_to_mb(query_peak_rss_kb - query_rss_before_kb);

        std::cout << "Average query time: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "Avg_scan: " << std::fixed << std::setprecision(3) << avg_scan << std::endl;
        std::cout << "Peak RSS during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_mb << " MB" << std::endl;
        std::cout << "Peak RSS delta during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_delta_mb << " MB" << std::endl;

        // Write results
        result_file << qps << ","
                    << avg_recall << ","
                    << avg_scan << ","
                    << avg_scan << ","
                    << 0.0 << ","
                    << nprobe << ","
                    << query_peak_rss_mb << ","
                    << query_peak_rss_delta_mb << "\n";

        if (result_file.fail()) {
            std::cerr << "Failed to write to result file: " << result_path << std::endl;
        }
    }
    return 0;

}
