#include <faiss/IndexFlat.h>
#include <faiss/utils/Heap.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cmath>

#include "index_ivf_clip.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

namespace {

std::vector<size_t> compute_filtered_cluster_counts(
    const vlsm::IndexIVFCLIP& index,
    const float* xq,
    size_t nq,
    int d,
    const float* cur_max_dists) {
    std::vector<size_t> counts;
    if (nq == 0 || !xq || !cur_max_dists || index.nlist == 0) {
        return counts;
    }
    counts.resize(nq, 0);

    for (size_t qi = 0; qi < nq; ++qi) {
        std::vector<faiss::idx_t> keys(index.nlist);
        std::vector<float> coarse_dis(index.nlist);
        index.quantizer_holder->search(
            1,
            xq + qi * d,
            index.nlist,
            coarse_dis.data(),
            keys.data());

        const float cur_maxDist = cur_max_dists[qi];
        for (size_t li = 0; li < index.nlist; ++li) {
            const float coarse_d2 = coarse_dis[li];
            const float lambda = index.get_lambda_by_par(coarse_d2);
            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if (lower_lb <= cur_maxDist) {
                ++counts[qi];
            }
        }
    }
    return counts;
}

} // namespace

// Run command: ./release/test_ivf_clip_nprobe <data_dir> <nlist> <N> <quantile> <nprobe>
// ./release/test_ivf_clip_nprobe ./data/deep1m 4096 200 0.9999 400
int main(int argc, char* argv[]) {
    if (argc != 6) {
        std::cerr << "usage: ./test_ivf_clip_nprobe <data_dir> <nlist> <N> <quantile> <nprobe>\n"
                  << "example: ./test_ivf_clip_nprobe ./data/sift1m 4096 100 0.9999 400\n";
        return 1;
    }

    std::string dir = argv[1];
    const int nlist = std::stoi(argv[2]);
    const int N = std::stoi(argv[3]);
    const float quantile = std::stof(argv[4]);
    const size_t nprobe = static_cast<size_t>(std::stoull(argv[5]));
    const int k_query = 10;
    const size_t max_eval_queries = 1000;

    if (!dir.empty() && dir.back() == '/') {
        dir.pop_back();
    }
    const std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    std::vector<float> xb;
    size_t nb;
    int d;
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
    size_t ngt;
    int kgt;
    if (!utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || ngt != nq) {
        std::cerr << "read groundtruth failed: " << prefix << "groundtruth.ivecs\n";
        return 1;
    }

    const std::string index_path = dir + "/index/IVFCLIP_nlist" + std::to_string(nlist) +
                                   "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin";
    if (!std::filesystem::exists(index_path)) {
        std::cerr << "index file not found: " << index_path << "\n";
        return 1;
    }

    std::cout << "===== Dataset: " << dataset_name << " =====\n";
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << '\n';
    std::cout << "loading index from " << index_path << '\n';
    auto index = vlsm::IndexIVFCLIP::load_index(index_path, xb.data(), nb);

    nq = std::min(max_eval_queries, nq);
    const int eval_k = std::min(k_query, kgt);
    if (eval_k <= 0) {
        std::cerr << "invalid groundtruth k: " << kgt << '\n';
        return 1;
    }

    std::vector<float> gt_cur_maxdists(nq, 0.0f);
    for (size_t qi = 0; qi < nq; ++qi) {
        const faiss::idx_t gt_id = gt[qi * kgt + (eval_k - 1)];
        if (gt_id < 0 || static_cast<size_t>(gt_id) >= nb) {
            std::cerr << "groundtruth id out of range at query " << qi << ": " << gt_id << '\n';
            return 1;
        }
        gt_cur_maxdists[qi] = faiss::fvec_L2sqr(
            xq.data() + qi * d,
            xb.data() + gt_id * d,
            d);
    }
    const auto filtered_cluster_counts = compute_filtered_cluster_counts(
        *index, xq.data(), nq, d, gt_cur_maxdists.data());

    std::filesystem::create_directories("results");
    const std::string result_path =
        "results/nprobe_" + dataset_name + "_IVFCLIP_k" + std::to_string(k_query) + ".csv";
    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << '\n';
        return 1;
    }

    const size_t eval_nprobe = std::min(nprobe, index->nlist);
    size_t hit_queries = 0;
    for (size_t count : filtered_cluster_counts) {
        if (count < eval_nprobe) {
            ++hit_queries;
        }
    }
    const double pct = nq == 0 ? 0.0 : 100.0 * static_cast<double>(hit_queries) / static_cast<double>(nq);

    result_file << "\nFilteredClusterCountLtNprobePct\n";
    result_file << eval_nprobe << '\n';
    result_file << pct << '\n';
    result_file << "FilteredClusterCountPerQuery\n";
    for (size_t qi = 0; qi < filtered_cluster_counts.size(); ++qi) {
        if (qi > 0) {
            result_file << ',';
        }
        result_file << filtered_cluster_counts[qi];
    }
    result_file << '\n';

    std::cout << "filtered cluster count coverage saved to " << result_path
              << "  nq = " << nq
              << "  nprobe = " << eval_nprobe
              << "  pct_queries_filtered_cluster_count_lt_nprobe = "
              << std::fixed << std::setprecision(6) << pct << '\n';

    return 0;
}
