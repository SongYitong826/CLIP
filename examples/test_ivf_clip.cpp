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
#include <cstdlib>
#include <string>

#include "clip_benchmark_config.h"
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

// Run command: ./release/test_ivf_clip <data_dir> <nlist> <N> <quantile>
// ./release/test_ivf_clip ./data/deep1m 4096 200 0.9999
int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "usage: ./test_ivf_clip <data_dir> <nlist> <N> <quantile>\n"
                  << "example: ./test_ivf_clip ./data/sift1m 4096 100 0.9999\n";
        return 1;
    }

    std::string dir   = argv[1];
    int nlist = std::stoi(argv[2]);
    // float lambda = std::stof(argv[3]);
    size_t control = 0;
    int N = std::stof(argv[3]);
    float quantile = std::stof(argv[4]);
    int n_q = 1000;
    int n_v = 200;

    // float nn = 10;
    // int limit = nn * 1000000;
    // std::string suffix = utils::format_with_m(nn);

    if(nlist <= 2000){
        n_v = 1000;
    }
    else{
        n_v = 200;
    }

    /* 0. Extract dataset prefix from user input */
    if (!dir.empty() && dir.back() == '/') dir.pop_back(); /* Remove trailing slash */
    std::string dataset_name = std::filesystem::path(dir).filename().string(); /* Use last directory name as file prefix */
    const std::string prefix = dir + "/" + dataset_name + "_";
    const std::vector<int> nprobes = clip_benchmark_nprobes(dataset_name, nlist);

    /* 1. Read data */
    std::vector<float> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base.fvecs";
    // if (!utils::read_fvecs_flat_limit(data_path, xb, nb, d, limit)) {
    if (!utils::read_fvecs_flat(data_path, xb, nb, d)) {
        std::cerr << "read base failed: " << prefix << "base.fvecs\n";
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

    /* 2. Build index */
    std::cout << "===== Dataset: " << dataset_name << " =====" << std::endl;
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << std::endl;

    /* Export: only write ids+dists, not original vectors */
    std::string index_path = dir + "/index/IVFCLIP_nlist" + std::to_string(nlist) + 
                            "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin";
    // std::string index_path = dir + "/index/IVFCLIP_" + suffix + "_nlist" + std::to_string(nlist) + 
    //                         "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin";
    const std::string buildtime_path = dir + "/index/buildTime.csv";
    std::filesystem::create_directories(std::filesystem::path(index_path).parent_path()); // Create directory if not exists
    bool load = std::filesystem::exists(index_path);

    std::unique_ptr<faiss::IndexFlat> quantizer;
    std::unique_ptr<vlsm::IndexIVFCLIP> index;

    if (!load) {      
        omp_set_num_threads(64);
        // If an index with the same prefix is detected, read it directly
        const std::string index_dir  = dir + "/index";
        const std::string index_prefix = "IVFCLIP_nlist" + std::to_string(nlist);
        // const std::string index_prefix = "IVFCLIP_" + suffix + "_nlist" + std::to_string(nlist);

        std::optional<std::string> opt_existing = vlsm::utils::find_index_by_prefix(index_dir, index_prefix);

        if (opt_existing) {                      // ---- Case A: Read existing index ----
            const std::string& index_file = *opt_existing;
            std::cout << "Existing index detected, loading: " << index_file << std::endl;
        
            index = vlsm::IndexIVFCLIP::load_index(index_file, xb.data(), nb);  // Load structure + old lambda
        
            std::cout << "Recalculating lambda ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
        
            std::cout << "Lambda updated, saving to: " << index_path << std::endl;
            index->save_index(index_path); 
        }else{
            quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            index     = std::make_unique<vlsm::IndexIVFCLIP>(std::move(quantizer), d, nlist);
            // index->cp.max_points_per_centroid = 500;
            // index->cp.min_points_per_centroid = 30;
            // index->cp.niter = 30;
            // index->cp.seed = 6666;
            std::cout << "Training index ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            index->train(nb, xb.data());
            std::cout << "Adding data ..." << std::endl;
            index->add(nb, xb.data());
            std::cout << "Computing lambda ..." << std::endl;
            // index->compute_lambda(1000, xq.data());
            // index->compute_lambda_rand(5000);
            index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
            std::cout << "Index built, nlist=" << nlist << std::endl;
            std::chrono::duration<double> training_time = end - start;
            index->save_index(index_path);

            // Get index file size and convert to MB
            std::filesystem::path index_file_path(index_path);
            std::uintmax_t ivf_size_bytes = std::filesystem::file_size(index_path);
            double ivf_size_mb = static_cast<double>(ivf_size_bytes) / (1024 * 1024);
            double data_size_mb = static_cast<double>(data_size_bytes) / (1024 * 1024);
            double index_size_mb = ivf_size_mb + data_size_mb;

            // Write to CSV file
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

    } 
    else {  // ===== Existing: Load from disk =====
        std::cout << "loading index from " << index_path << '\n';
        index = vlsm::IndexIVFCLIP::load_index(index_path, xb.data(), nb);
    }

    // printf("lambdas: ");
    // for (size_t i = 0; i < index->lambdas.size(); ++i)
    //     printf("%.3f ", index->lambdas[i]);
    // if (index->lambdas.size() > 20) printf("... total %zu items\n", index->lambdas.size());
    // else printf("\n");


    // /* IVF statistics */      
    // printf("----- IVF  Summary -----\n");
    // printf("ntotal          : %zd\n", index->ntotal);
    // printf("nlist           : %zd\n", index->nlist);
    // printf("nprobe(default) : %ld\n", index->nprobe);
    
    // int tot = 0, max = 0, empty = 0;
    // for (int i = 0; i < index->nlist; ++i) {
    //     int sz = index->invlists->list_size(i);
    //     tot += sz; max = std::max(max, sz); empty += (sz == 0);
        
    //     // std::vector<float> dists = index->get_dists(i);
    //     // printf("list %d len : %d, dists len: %zd\n", i, sz, dists.size());
    // }

    // printf("total size    : %d\n", tot);
    // printf("avg list len    : %.1f\n", double(tot) / (index->nlist - empty));
    // printf("max list len    : %d\n", max);
    // printf("empty lists     : %d / %zd (%.1f %%)\n",
    //         empty, index->nlist, 100.0 * empty / index->nlist);
    
    // printf("----- Verify distance records in list -----\n");
    
    // int list_no = 3;
    
    // auto* flat = dynamic_cast<faiss::IndexFlat*>(index->quantizer);
    // const float* xb_ptr = reinterpret_cast<const float*>(flat->get_xb());
    // const float* cen = xb_ptr + list_no * d;

    // size_t list_sz = index->invlists->list_size(list_no);
    // const faiss::idx_t* ids = index->invlists->get_ids(list_no);
    // const float* codes =
    //     reinterpret_cast<const float*>(index->invlists->get_codes(list_no));
    // std::vector<float> dists_saved = index->get_dists(list_no);

    // printf("list %d centroid first 5 dims: [", list_no);
    // for (int i = 0; i < std::min(5, d); ++i) printf("%.3f ", cen[i]);
    // printf("]   vector count=%zd\n", list_sz);

    // double max_diff = 0.0;
    // for (size_t j = 0; j < list_sz; ++j) {
    //     float computed = faiss::fvec_L2sqr(cen, codes + j * d, d);
    //     float diff = std::abs(computed - dists_saved[j]);
    //     max_diff = std::max(max_diff, double(diff));
    //     if (j < 20)      // only print first 5
    //         printf("  vec %3zd: id=%ld   computed=%.3f  saved=%.3f  diff=%.3f\n",
    //                 j, ids[j], computed, dists_saved[j], diff);
    // }
    // printf("Max absolute diff = %.6f  %s\n", max_diff,
    //         max_diff < 1e-5 ? "✔️ Consistent" : "❌ Inconsistent");


    /* 3. Query timing + recall accumulation */
    std::cout << "\n===== Query Test =====" << std::endl;
    const int k_query = std::min(kgt, 10);
    if (const char* value = std::getenv("CLIP_PREFETCH_STEP")) {
        const std::string setting(value);
        size_t end = 0;
        const auto step = std::stoull(setting, &end);
        if (setting.empty() || setting[0] == '-' || end != setting.size() || step > 4096)
            throw std::invalid_argument("CLIP_PREFETCH_STEP must be in [0, 4096]");
        index->scan_prefetch_step = step;
    }
    std::cout << "Look-ahead prefetch step: " << index->scan_prefetch_step << std::endl;

    std::vector<faiss::idx_t> I(k_query);      // single result
    std::vector<float> D(k_query);      // single distance

    // Open result file in append mode
    std::string result_path;
    if(control == 0)
        result_path = "results/QPSRecall_" + dataset_name + "_IVFCLIP_k" + std::to_string(k_query) + ".csv";
        // result_path = "results/Parameter_" + dataset_name + "_IVFCLIP_k" + std::to_string(k_query) + ".csv";
        // result_path = "results/Scalability_" + dataset_name + "_IVFCLIP_k" + std::to_string(k_query) + ".csv";
    else
        result_path = "results/QPSRecall_" + dataset_name + "_IVFCLIP_k" + std::to_string(k_query) + 
                      "_control" + std::to_string(control) + ".csv";

    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    // Write header (if file is empty)
    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe, "
                    << "CoarseQuantTimeMs, ExactDistTimeMs, PruningTimeMs, PeakRSSMB, PeakRSSDeltaMB\n";
        // result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe, Scale\n";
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

        double total_wrongLB = 0.0;
        double total_coarse_quantization_time_ms = 0.0;
        double total_exact_distance_time_ms = 0.0;
        double total_pruning_time_ms = 0.0;
        const size_t query_rss_before_kb = read_proc_status_kb("VmRSS:");
        size_t query_peak_rss_kb = query_rss_before_kb;

        nq = std::min(size_t(500), nq);
        for (size_t qi = 0; qi < nq; ++qi) {
            MyIVFStats my_stats; 
            
            auto t0 = std::chrono::steady_clock::now();
            // index->search(1, xq.data() + qi * d, k_query,
            //                 D.data(), I.data(), nullptr, &my_stats.base);
            index->search_alabation(1, xq.data() + qi * d, k_query,
                                    D.data(), I.data(), nullptr, &my_stats.base, control);
            auto t1 = std::chrono::steady_clock::now();
            
            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            // std::cout << "qi: " << qi << ", recall: " << recall <<std::endl;
            total_recall += recall;

            total_scanlist += my_stats.total_scanlist;
            actual_scanlist += my_stats.base.nlist;
            total_scanobj += my_stats.total_scanobj;
            actual_scanobj += my_stats.base.ndis;
            total_coarse_quantization_time_ms += my_stats.coarse_quantization_time_ms;
            total_exact_distance_time_ms += my_stats.exact_distance_time_ms;
            total_pruning_time_ms += my_stats.pruning_time_ms;
            query_peak_rss_kb = std::max(query_peak_rss_kb, read_proc_status_kb("VmRSS:"));
            
            // total_wrongLB += my_stats.total_wrongLB;
            // std::cout << "actual_nlist: " << my_stats.base.nlist << ", recall: " << recall <<std::endl;
            
            // std::cout << "GT dist: ";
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

        double avg_totallist = total_scanlist / nq;
        double avg_actuallist = actual_scanlist / nq;

        double avg_totalscanonj = total_scanobj / nq; 
        double avg_actualscanonj = actual_scanobj / nq; 

        double ratio_pruning = 1 - actual_scanobj/total_scanobj;
        double avg_coarse_quantization_time_ms = total_coarse_quantization_time_ms / nq;
        double avg_exact_distance_time_ms = total_exact_distance_time_ms / nq;
        double avg_pruning_time_ms = total_pruning_time_ms / nq;
        double query_peak_rss_mb = kb_to_mb(query_peak_rss_kb);
        double query_peak_rss_delta_mb = kb_to_mb(query_peak_rss_kb - query_rss_before_kb);

        // double avg_wrongLB = total_wrongLB / nq;
        // double ratio_wrong = avg_wrongLB / avg_scan;

        std::cout << "Average query time: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "total_scan_nlist: " << std::fixed << std::setprecision(3) << avg_totallist << std::endl;
        std::cout << "actual_scan_nlist: " << std::fixed << std::setprecision(3) << avg_actuallist << std::endl;
        std::cout << "total_scanobj: " << std::fixed << std::setprecision(3) << avg_totalscanonj << std::endl;
        std::cout << "actual_scanobj: " << std::fixed << std::setprecision(3) << avg_actualscanonj << std::endl;
        std::cout << "Pruning ratio: " << std::fixed << std::setprecision(3) << ratio_pruning << std::endl;
        std::cout << "Coarse quantization time: " << std::fixed << std::setprecision(6)
                  << avg_coarse_quantization_time_ms << " ms" << std::endl;
        std::cout << "Exact distance time: " << std::fixed << std::setprecision(6)
                  << avg_exact_distance_time_ms << " ms" << std::endl;
        std::cout << "Pruning time: " << std::fixed << std::setprecision(6)
                  << avg_pruning_time_ms << " ms" << std::endl;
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
                    << nprobe << ","
                    << avg_actuallist << ","
                    << avg_coarse_quantization_time_ms << ","
                    << avg_exact_distance_time_ms << ","
                    << avg_pruning_time_ms << ","
                    << query_peak_rss_mb << ","
                    << query_peak_rss_delta_mb << "\n";
        // result_file << qps << ","
        //             << avg_recall << ","
        //             << avg_totalscanonj << ","
        //             << avg_actualscanonj << ","
        //             << ratio_pruning << ","
        //             << nprobe << ","
        //             << avg_actuallist << ","
        //             << suffix << "\n";


        if (result_file.fail()) {
            std::cerr << "Failed to write to result file: " << result_path << std::endl;
        }
    }

    return 0;

}
