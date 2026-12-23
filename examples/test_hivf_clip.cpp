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
#include <string>

#include "clip_benchmark_config.h"
#include "index_hivf_clip.h"
#include "index_ivf_clip.h"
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

// Run command:
// ./release/test_hivf_clip ./data/sift1m 4096 2 0.999 0.99999
int main(int argc, char* argv[]) {
    if (argc != 6) {
        std::cerr << "usage: ./release/test_hivf_clip <data_dir> <nlist> <height> <quantile1> <quantile2>\n"
                  << "example: ./release/test_hivf_clip ./data/deep1m 4096 2 0.999 0.99999\n";
        return 1;
    }

    std::string dir = argv[1];
    int nlist = std::stoi(argv[2]);
    int height = std::stoi(argv[3]);
    float quantile = std::stof(argv[4]);
    float quantile_2 = std::stof(argv[5]);
    size_t control = 0;
    const int N = kHivfLeafBins;
    // const float quantile = 0.999f;          // For lambda calculation
    int n_q = 3000;
    int n_v = 3000;

    const int N_2 = kHivfHierarchyBins;
    // float quantile_2 = 0.99999f;
    int n_q_2 = 30000;
    int n_v_2 = 500;

    // float nn = 10;
    // int limit = nn * 1000000;
    // std::string suffix = utils::format_with_m(nn);

    if (!dir.empty() && dir.back() == '/') dir.pop_back();

    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";
    const std::vector<int> nprobes = clip_benchmark_nprobes(dataset_name, nlist);

    // === 1. Read data ===
    std::vector<float> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base.fvecs";
    // if (!utils::read_fvecs_flat_limit(data_path, xb, nb, d, limit)) {
    if (!utils::read_fvecs_flat(data_path, xb, nb, d)) {
        std::cerr << "read base failed: " << data_path << "\n";
        return 1;
    }
    std::uintmax_t data_size_bytes = std::filesystem::file_size(data_path);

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

    // const int nsplit = 10;                  // Number of shards
    // const size_t chunk_size = nb / nsplit;
    // nlist = std::ceil(nlist * 1.0f / nsplit);

    // // === 2. Shard build or load IndexIVFCLIP ===
    // std::vector<std::shared_ptr<faiss::IndexFlat>> quantizers;
    // quantizers.reserve(nsplit);
    // std::vector<std::shared_ptr<vlsm::IndexIVFCLIP2>> sub_indexes;
    // sub_indexes.reserve(nsplit);

    // std::chrono::duration<double> dur(0.0);
    // const std::string sub_index_dir = dir + "/index/HierarchyIVFFlat";
    // std::filesystem::create_directories(sub_index_dir);

    // for (int i = 0; i < nsplit; ++i) {
    //     size_t start = i * chunk_size;
    //     size_t end   = (i == nsplit - 1) ? nb : (i + 1) * chunk_size;
    //     size_t local_size = end - start;
    //     const float* xb_chunk = xb.data() + start * d;

    //     std::string idx_path = sub_index_dir + "/IVFCLIP2_nlist" + std::to_string(nlist) + 
    //                             "_N" + std::to_string(N_2) + "_quantile" + std::to_string(quantile_2) +
    //                              "_" + std::to_string(i) + ".bin";
        
    //     const std::string index_prefix = "IVFCLIP2_nlist" + std::to_string(nlist);

    //     // Use shared_ptr to manage quantizer lifecycle
    //     auto quant = std::make_shared<faiss::IndexFlatL2>(d);
    //     std::shared_ptr<IndexIVFCLIP2> sub_index;

    //     if (std::filesystem::exists(idx_path)) {       
    //         std::cout << "🟢 Loading existing sub-index: " << idx_path << std::endl;
    //         {
    //             std::unique_ptr<faiss::IndexFlat> quant_u = std::make_unique<faiss::IndexFlatL2>(d);
    //             std::unique_ptr<IndexIVFCLIP2> up = IndexIVFCLIP2::load_index(idx_path, xb_chunk, local_size, quant_u);
    //             quantizers.push_back(std::shared_ptr<faiss::IndexFlat>(quant_u.release()));
    //             sub_index = std::shared_ptr<IndexIVFCLIP2>(up.release());  
    //         }
    //     } else {
    //         // If an index with the same prefix and suffix is detected, read it directly
    //         auto find_index_by_prefix = [&](const std::string& folder,
    //                                         const std::string& prefix,
    //                                         const std::string& suffix) -> std::optional<std::string> {
    //             if (!std::filesystem::exists(folder) ||
    //                 !std::filesystem::is_directory(folder))
    //                 return std::nullopt;

    //             for (const auto& entry : std::filesystem::directory_iterator(folder)) {
    //                 if (!entry.is_regular_file()) continue;
    //                 const std::string fname = entry.path().filename().string();
    //                 // C++20 starts_with; below C++20 use rfind
    //         #if __cpp_lib_string_starts_ends_with >= 201711L
    //                 if (fname.starts_with(prefix) && fname.ends_with(suffix))
    //         #else
    //                 if (fname.rfind(prefix, 0) == 0 && fname.size() >= suffix.size() && fname.substr(fname.size() - suffix.size()) == suffix)
    //         #endif
    //                 {
    //                     return entry.path().string();  // Return full path
    //                 }
    //             }
    //             return std::nullopt;
    //         };

    //         std::string suffix = "_" + std::to_string(i) + ".bin";
    //         std::optional<std::string> opt_existing = find_index_by_prefix(sub_index_dir, index_prefix, suffix);

    //         if (opt_existing) {                      // ---- Case A: Read old index ----
    //             const std::string& index_file = *opt_existing;
    //             std::cout << "Old index detected, reading: " << index_file << std::endl;
            
    //             std::unique_ptr<faiss::IndexFlat> quant_u = std::make_unique<faiss::IndexFlatL2>(d);
    //             std::unique_ptr<IndexIVFCLIP2> up = vlsm::IndexIVFCLIP2::load_index(index_file, xb_chunk, local_size, quant_u);  // Load structure + old lambda
    //             quantizers.push_back(std::shared_ptr<faiss::IndexFlat>(quant_u.release()));
    //             sub_index = std::shared_ptr<IndexIVFCLIP2>(up.release());  
            
    //             std::cout << "Starting lambda recalculation ..." << std::endl;
    //             auto start = std::chrono::high_resolution_clock::now();
    //             sub_index->compute_lambda_by_par(nb, xb.data(), n_q_2, n_v_2, N_2, quantile_2);
    //             auto end = std::chrono::high_resolution_clock::now();
            
    //             std::cout << "Lambda update complete, writing back: " << idx_path << std::endl;
    //             sub_index->save_index(idx_path); 
    //         }else{

    //             std::cout << "🟡 Building sub-index: " << idx_path << std::endl;
    //             sub_index = std::make_shared<IndexIVFCLIP2>(quant.get(), d, nlist);
    //             auto t0 = std::chrono::high_resolution_clock::now();
    //             sub_index->train(local_size, xb_chunk);
    //             sub_index->add(local_size, xb_chunk);
    //             sub_index->compute_lambda_by_par(nb, xb.data(), n_q_2, n_v_2, N_2, quantile_2);
    //             auto t1 = std::chrono::high_resolution_clock::now();
    //             sub_index->save_index(idx_path);
    //             std::chrono::duration<double> time = t1 - t0;
    //             dur += time;
    //             std::cout << "✅ Sub-index " << i << " build complete (" << time.count() << "s)\n";
    //             // Save quantizer to extend its lifecycle
    //             quantizers.push_back(quant);
    //         }

    //     }

    //     // Finally add sub-index to container (warn and skip if sub_index is null)
    //     if (sub_index) {
    //         sub_indexes.push_back(sub_index);
    //     } else {
    //         std::cerr << "[WARN] sub_index is null for slice " << i << ". skipping.\n";
    //     }
    // } // end for

    // std::vector<vlsm::IndexIVFCLIP2*> ivf_ptrs;
    // ivf_ptrs.reserve(sub_indexes.size());
    // for (auto& p : sub_indexes) {
    //     ivf_ptrs.push_back(p.get());
    // }
    // IndexHIVFCLIP hierarchy_index(d, faiss::METRIC_L2);
    // hierarchy_index.buildIndex(ivf_ptrs, nb, xb.data(), n_q, n_v, N, quantile);

    // === 3. Build hierarchical index IndexHIVFCLIP ===
    std::cout << "\n===== Building Hierarchical Index IndexHIVFCLIP =====\n";
    
    auto hierarchy_index = std::make_unique<vlsm::IndexHIVFCLIP>(d, faiss::METRIC_L2);
    
    std::string hivf_path = dir + "/index/HIVFCLIP_nlist" + std::to_string(nlist) +
                                "_N" + std::to_string(N_2) + "_quantile" + std::to_string(quantile_2) +".bin";
    std::string ivf_path = dir + "/index/IVFCLIP_nlist" + std::to_string(nlist) + 
                            "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin"; 
    
    // std::string hivf_path = dir + "/index/HIVFFlat_" + suffix + "_nlist" + std::to_string(nlist) + 
    //                         "_height" + std::to_string(height) +".bin";
    // std::string ivf_path = dir + "/index/IVFCLIP_" + suffix + "_nlist" + std::to_string(nlist) + 
    //                         "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin"; 
    
    
    const std::string buildtime_path = dir + "/index/buildTime.csv"; 
    std::filesystem::create_directories(std::filesystem::path(hivf_path).parent_path());
   
    bool load = std::filesystem::exists(hivf_path);
    if(!load){
        std::cout << "Start building HIVFFlat...."  << "\n";
        auto t0 = std::chrono::high_resolution_clock::now();
        hierarchy_index->buildIndex(dir + "/index", ivf_path, nlist, 
                                    height, nb, xb.data(), 
                                    n_q, n_v, N, quantile,
                                    n_q_2, n_v_2, N_2, quantile_2);
        auto t1 = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double> time = t1 - t0;
        std::cout << "HIVFFlat build time: " << time.count() << "s\n";
        hierarchy_index->save_index(hivf_path, ivf_path);
        std::cout << "HIVFFlat has been saved to" << hivf_path << "\n";
        
        // Get index file size and convert to MB
        std::uintmax_t hivf_size_bytes = std::filesystem::file_size(hivf_path);
        std::uintmax_t ivf_size_bytes = std::filesystem::file_size(ivf_path);
        double hivf_size_mb = static_cast<double>(hivf_size_bytes) / (1024 * 1024);
        double ivf_size_mb = static_cast<double>(ivf_size_bytes) / (1024 * 1024);
        double data_size_mb = static_cast<double>(data_size_bytes) / (1024 * 1024);
        double index_size_mb = hivf_size_mb + ivf_size_mb + data_size_mb;

        // Write to CSV file
        std::ofstream buildtime_file(buildtime_path, std::ios::app);
        if (buildtime_file.is_open()) {
            buildtime_file << hivf_path << std::endl;
            buildtime_file << "Training time: " << time.count() << " seconds" << std::endl;
            buildtime_file << "IVF structure size: " << (hivf_size_mb + ivf_size_mb) << " MB" << std::endl;
            buildtime_file << "Data size: " << data_size_mb << " MB" << std::endl;
            buildtime_file << "Index size: " << index_size_mb << " MB" << std::endl;
        } else {
            std::cerr << "Failed to open buildtime file: " << buildtime_path << std::endl;
        }

    }else{
        hierarchy_index = vlsm::IndexHIVFCLIP::load_index(hivf_path, ivf_path, xb.data(), nb);
    }

    std::cout << "\n✅ Hierarchical index build complete.\n";


    std::cout << "\n===== Hierarchical Index Structure Information =====\n";
    hierarchy_index->printStructure();


    std::cout << "\n===== Query Test =====" << std::endl;
    const int k_query = std::min(kgt, 10);

    std::vector<faiss::idx_t> I(k_query);      // single result
    std::vector<float> D(k_query);      // single distance

    // Open result file in append mode
    std::string result_path;
    if(control == 0)
        result_path = "results/QPSRecall_" + dataset_name + "_HIVFFlat_k" + std::to_string(k_query) + ".csv";
        // result_path = "results/Scalability_" + dataset_name + "_HIVFFlat_k" + std::to_string(k_query) + ".csv";
    else
        result_path = "results/QPSRecall_" + dataset_name + "_HIVFFlat_k" + std::to_string(k_query) 
                       +"_control" + std::to_string(control) + ".csv";

    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    // Write header (if file is empty)
    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, Origin DC, Actual DC, Pruning_ratio, Origin Nonleaf, Actual Nonleaf, "
                    << "Origin Leaf, Actual Leaf, nprobe, PeakRSSMB, PeakRSSDeltaMB\n";
        // result_file << "QPS, Recall, Origin DC, Actual DC, Pruning_ratio, Origin Nonleaf, Actual Nonleaf, Origin Leaf, Actual Leaf, nprobe, Scale\n";
    }

    // std::string index_path = sub_index_dir + "/HIVFCLIP_nlist" + std::to_string(nlist) +
    //                             "_N" + std::to_string(N_2) + "_quantile" + std::to_string(quantile) + ".bin";
        
    result_file << hivf_path << "\n";
    result_file << ivf_path << "\n";

    for (size_t i = 0; i < nprobes.size(); i++) {
        
        int nprobe = nprobes[i];
        hierarchy_index->nprobe = nprobe;
        
        std::cout << "k = " << k_query << " nprobe = " << nprobe << std::endl;
        
        double total_ms = 0.0;
        double total_recall = 0.0;

        double total_scan_nonleaf = 0.0;
        double actual_scan_nonleaf = 0.0;

        double total_scan_leaf = 0.0;
        double actual_scan_leaf = 0.0;

        double total_scanobj = 0.0;
        double actual_scanobj = 0.0;

        double total_wrongLB = 0.0;
        const size_t query_rss_before_kb = read_proc_status_kb("VmRSS:");
        size_t query_peak_rss_kb = query_rss_before_kb;

        nq = std::min(size_t(500), nq);

        // MyIVFStats my_stats; 
        // std::vector<faiss::idx_t> I_batch(k_query * nq); 
        // std::vector<float> D_batch(k_query * nq); 
        // auto t0 = std::chrono::steady_clock::now();
        // hierarchy_index->search_batch(nq, xq.data()+, k_query, D_batch.data(), 
        //                                 I_batch.data(), nullptr, &my_stats.base, kgt, gt.data());
        // auto t1 = std::chrono::steady_clock::now();
        // total_ms += vlsm::utils::ms_elapsed(t0, t1);

        for (size_t qi = 0; qi < nq; ++qi) {
            MyIVFStats my_stats; 
            // Statistics
            hierarchy_index->search_statistics(1, xq.data() + qi * d, k_query,
                                    D.data(), I.data(), nullptr, &my_stats.base);
            // std::cout << "finish search_statistics" << std::endl;

            auto t0 = std::chrono::steady_clock::now();
            // hierarchy_index->search(1, xq.data() + qi * d, k_query,
            //                         D.data(), I.data(), nullptr, &my_stats.base);
            hierarchy_index->search_alabation(1, xq.data() + qi * d, k_query,
                                            D.data(), I.data(), nullptr, &my_stats.base, control);                       
            auto t1 = std::chrono::steady_clock::now();
            // std::cout << "finish search" << std::endl;

            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            // std::cout << "qi: " << qi << ", recall: " << recall <<std::endl;
            total_recall += recall;

            total_scan_nonleaf += my_stats.total_scan_nonleaf;
            actual_scan_nonleaf += my_stats.actual_scan_nonleaf;
            total_scan_leaf += my_stats.total_scan_leaf;
            actual_scan_leaf += my_stats.actual_scan_leaf;
            total_scanobj += my_stats.total_scanobj;
            actual_scanobj += my_stats.base.ndis;
            query_peak_rss_kb = std::max(query_peak_rss_kb, read_proc_status_kb("VmRSS:"));
            
            // total_wrongLB += my_stats.total_wrongLB;
            // std::cout << "actual_nlist: " << my_stats.base.nlist << ", recall: " << recall <<std::endl;
            
            // std::cout << "GT dist: " << std::endl;
            // for (size_t ik=0; ik < k_query; ik++){
            //     faiss::idx_t id = gt[qi * kgt + ik];
            //     float exact_dis = faiss::fvec_L2sqr(xq.data() + qi * d, xb.data() + id * d, d);
            //     std::cout << "(" << exact_dis << ", " << id << ")" << std::endl;
            // }
            // std::cout << std::endl;
            
            // std::cout << "My dist: ";
            // for (size_t ik=0; ik < k_query; ik++){
            //     std::cout << D[ik] << ", ";
            // }
            // std::cout << std::endl;
        }

        double avg_ms = total_ms / nq;
        double qps    = 1000.0 / avg_ms;
        double avg_recall = total_recall / nq;

        double avg_total_nonleaf = total_scan_nonleaf / nq;
        double avg_actual_nonleaf = actual_scan_nonleaf / nq;

        double avg_total_leaf = total_scan_leaf / nq;
        double avg_actual_leaf = actual_scan_leaf / nq;

        double avg_totalscanonj = total_scanobj / nq; 
        double avg_actualscanonj = actual_scanobj / nq; 

        double ratio_pruning = 1 - actual_scanobj/total_scanobj;
        double query_peak_rss_mb = kb_to_mb(query_peak_rss_kb);
        double query_peak_rss_delta_mb = kb_to_mb(query_peak_rss_kb - query_rss_before_kb);

        // double avg_wrongLB = total_wrongLB / nq;
        // double ratio_wrong = avg_wrongLB / avg_scan;

        std::cout << "Average query time: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "Origin Visited Non-Leaf Node: " << std::fixed << std::setprecision(3) << avg_total_nonleaf << std::endl;
        std::cout << "Actual Visited Non-Leaf Node: " << std::fixed << std::setprecision(3) << avg_actual_nonleaf << std::endl;
        std::cout << "Origin Visited Leaf Node: " << std::fixed << std::setprecision(3) << avg_total_leaf << std::endl;
        std::cout << "Actual Visited Leaf Node: " << std::fixed << std::setprecision(3) << avg_actual_leaf << std::endl;
        std::cout << "Origin ScanObj: " << std::fixed << std::setprecision(3) << avg_totalscanonj << std::endl;
        std::cout << "Actual ScanObj: " << std::fixed << std::setprecision(3) << avg_actualscanonj << std::endl;
        std::cout << "Pruning ratio: " << std::fixed << std::setprecision(3) << ratio_pruning << std::endl;
        std::cout << "Peak RSS during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_mb << " MB" << std::endl;
        std::cout << "Peak RSS delta during queries: " << std::fixed << std::setprecision(3)
                  << query_peak_rss_delta_mb << " MB" << std::endl;
        // std::cout << "Wrong LB: " << std::fixed << std::setprecision(3) << avg_wrongLB << std::endl;
        // std::cout << "Wrong LB ratio: " << std::fixed << std::setprecision(6) << ratio_wrong << std::endl;

        // Write results
        result_file << qps << ","
                    << avg_recall << ","
                    << avg_totalscanonj << ","
                    << avg_actualscanonj << ","
                    << ratio_pruning << ","
                    << avg_total_nonleaf << ","
                    << avg_actual_nonleaf << ","
                    << avg_total_leaf << ","
                    << avg_actual_leaf << ","
                    << nprobe << ","
                    << query_peak_rss_mb << ","
                    << query_peak_rss_delta_mb << "\n";

        // result_file << qps << ","
        //             << avg_recall << ","
        //             << avg_totalscanonj << ","
        //             << avg_actualscanonj << ","
        //             << ratio_pruning << ","
        //             << avg_total_nonleaf << ","
        //             << avg_actual_nonleaf << ","
        //             << avg_total_leaf << ","
        //             << avg_actual_leaf << ","
        //             << nprobe << ","
        //             << suffix << "\n";

        if (result_file.fail()) {
            std::cerr << "Failed to write to result file: " << result_path << std::endl;
        }
    }

    return 0;
}
