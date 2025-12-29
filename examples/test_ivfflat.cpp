// 用IVFFlat_sorted索引测试IVFFlat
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
#include <optional>

#include "index_ivfflat_sorted.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

// 运行命令：./release/test_ivfflat_sorted <data_dir> <nlist>
// ./release/test_ivfflat /storage/vector_data/sift1m 4096
int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "usage: ./test_ivfflat_sorted <data_dir> <nlist>\n"
                  << "example: ./test_ivfflat_sorted/storage/sift1m 4096\n";
        return 1;
    }

    std::string dir   = argv[1];
    int nlist = std::stoi(argv[2]);
    // float lambda = std::stof(argv[3]);
    // int N = 100;
    // float quantile = 0.999;
    // int n_q = 1000;
    // int n_v = 200;

    std::vector<int> nprobes;
    if(nlist < 1500)
        nprobes = {5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150};
    else
        // nprobes = {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400}; // sift、deep
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 550, 650}; // glove
        // nprobes = {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // tiny
        // nprobes = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60}; // msong
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500, 600}; // gist
        nprobes = {300,400,500};

    /* 0. 取出用户给的数据集前缀 */
    if (!dir.empty() && dir.back() == '/') dir.pop_back(); /* 去掉尾部斜杠 */
    std::string dataset_name = std::filesystem::path(dir).filename().string(); /* 取最后一级目录名作为文件前缀 */
    const std::string prefix = dir + "/" + dataset_name + "_";

    /* 1. 读数据 */
    std::vector<float> xb;
    size_t nb; int d;
    std::string data_path = prefix + "base.fvecs";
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
    if (!utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) || ngt != nq) {
        std::cerr << "read groundtruth failed: " << prefix << "groundtruth.ivecs\n";
        return 1;
    }

    /* 2. 建索引 */
    std::cout << "===== 数据集: " << dataset_name << " =====" << std::endl;
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << std::endl;

    /* 导出：只写 ids+dists，不写原始向量 */
    std::string index_path = dir + "/index/IVFFlatSorted_nlist" + std::to_string(nlist) + "_withoutLambda.bin";
    const std::string buildtime_path = dir + "/index/buildTime.csv";
    std::filesystem::create_directories(std::filesystem::path(index_path).parent_path()); // 若目录不存在
    bool load = std::filesystem::exists(index_path);

    std::unique_ptr<faiss::IndexFlat> quantizer;
    std::unique_ptr<vlsm::IndexIVFFlatSorted> index;

    if (!load) {      
        omp_set_num_threads(64);
        // 若检测到前缀相同的索引，直接读入
        const std::string index_dir  = dir + "/index";
        const std::string index_prefix = "IVFFlatSorted_nlist" + std::to_string(nlist);

        std::optional<std::string> opt_existing = vlsm::utils::find_index_by_prefix(index_dir, index_prefix);

        if (opt_existing) {                      // ---- 情况 A：读到旧索引 ----
            const std::string& index_file = *opt_existing;
            std::cout << "检测到旧索引，正在读入: " << index_file << std::endl;
            index = vlsm::IndexIVFFlatSorted::load_index(index_file, xb.data(), nb);  // 载入结构 + 旧 lambda
        }else{
            std::chrono::duration<double> training_time;

            std::string faiss_ivf_path  = "ivfflat_nlist" + std::to_string(nlist) + ".faissindex";
            std::optional<std::string> faiss_existing = vlsm::utils::find_index_by_prefix(index_dir, faiss_ivf_path);
            if (faiss_existing){
                std::cout << "检测Faiss IVF, 正在读入: " << faiss_ivf_path << std::endl;
                faiss_ivf_path = index_dir + "/" + faiss_ivf_path;
                faiss::Index* trained_index = faiss::read_index(faiss_ivf_path.c_str());
                auto* ivf_flat = dynamic_cast<faiss::IndexIVFFlat*>(trained_index);
                if (!ivf_flat) {
                    throw std::runtime_error("读取的索引不是 IndexIVFFlat 类型");
                }
                faiss::IndexFlatL2* trained_quantizer = dynamic_cast<faiss::IndexFlatL2*>(ivf_flat->quantizer);
                quantizer = std::make_unique<faiss::IndexFlatL2>(trained_quantizer->d);
                size_t num_centroids = trained_quantizer->ntotal;      // 通常应等于 nlist
                quantizer->add(num_centroids, trained_quantizer->get_xb());
                index = std::make_unique<vlsm::IndexIVFFlatSorted>(std::move(quantizer), ivf_flat->d, ivf_flat->nlist);
                index->is_trained = true;
                std::cout << "开始添加数据 ..." << std::endl;
                auto start = std::chrono::high_resolution_clock::now();
                index->add(nb, xb.data());
                auto end = std::chrono::high_resolution_clock::now();
                std::cout << "索引建立完成, nlist=" << nlist << std::endl;
                training_time = end - start;
                index->save_index(index_path);
            }else{
                quantizer = std::make_unique<faiss::IndexFlatL2>(d);
                index     = std::make_unique<vlsm::IndexIVFFlatSorted>(std::move(quantizer), d, nlist);
                index->cp.max_points_per_centroid = 500;
                index->cp.min_points_per_centroid = 30;
                index->cp.niter = 30;
                index->cp.seed = 6666;
                // index->cp.nredo = 3;
                std::cout << "开始训练索引 ..." << std::endl;
                auto start = std::chrono::high_resolution_clock::now();
                index->train(nb, xb.data());
                std::cout << "开始添加数据 ..." << std::endl;
                index->add(nb, xb.data());
                auto end = std::chrono::high_resolution_clock::now();
                std::cout << "索引建立完成, nlist=" << nlist << std::endl;
                training_time = end - start;
                index->save_index(index_path);
            }

            // 获取索引文件大小并转换为 MB
            std::filesystem::path index_file_path(index_path);
            std::uintmax_t ivf_size_bytes = std::filesystem::file_size(index_path);
            double ivf_size_mb = static_cast<double>(ivf_size_bytes) / (1024 * 1024);
            double data_size_mb = static_cast<double>(data_size_bytes) / (1024 * 1024);
            double index_size_mb = static_cast<double>(ivf_size_bytes + data_size_bytes) / (1024 * 1024);

            // 写入 CSV 文件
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
    else {  // ===== 已有：直接读盘 =====
        std::cout << "loading index from " << index_path << '\n';
        index = vlsm::IndexIVFFlatSorted::load_index(index_path, xb.data(), nb);
    }

    /* 3. 逐条查询计时 + 累加 recall */
    std::cout << "\n===== 查询测试 =====" << std::endl;
    const int k_query = std::min(kgt, 10);

    std::vector<faiss::idx_t> I(k_query);      // 单条结果
    std::vector<float> D(k_query);      // 单条距离

    // 打开结果文件，以追加模式
    const std::string result_path = "results/QPSRecall_" + dataset_name +
                                    "_IVFFlat_k" + std::to_string(k_query) + ".csv";
    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    // 写入表头（如果文件为空）
    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe\n";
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

        nq = std::min(size_t(500), nq);
        for (size_t qi = 0; qi < nq; ++qi) {
            MyIVFStats my_stats; 

            auto t0 = std::chrono::steady_clock::now();
            index->search_origin(1, xq.data() + qi * d, k_query,
                         D.data(), I.data(), nullptr, &my_stats.base);
            auto t1 = std::chrono::steady_clock::now();
            
            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            // std::cout << "qi: " << qi << ", recall: " << recall <<std::endl;
            total_recall += recall;

            total_scanlist += my_stats.total_scanlist;
            actual_scanlist += my_stats.base.nlist;
            total_scanobj += my_stats.total_scanobj;
            actual_scanobj += my_stats.base.ndis;
        }

        double avg_ms = total_ms / nq;
        double qps    = 1000.0 / avg_ms;
        double avg_recall = total_recall / nq;

        double avg_totallist = total_scanlist / nq;
        double avg_actuallist = actual_scanlist / nq;

        double avg_totalscanonj = total_scanobj / nq; 
        double avg_actualscanonj = actual_scanobj / nq; 

        double ratio_pruning = 1 - actual_scanobj/total_scanobj;

        std::cout << "平均查询时间: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "total_scan_nlist: " << std::fixed << std::setprecision(3) << avg_totallist << std::endl;
        std::cout << "actual_scan_nlist: " << std::fixed << std::setprecision(3) << avg_actuallist << std::endl;
        std::cout << "total_scanobj: " << std::fixed << std::setprecision(3) << avg_totalscanonj << std::endl;
        std::cout << "actual_scanobj: " << std::fixed << std::setprecision(3) << avg_actualscanonj << std::endl;
        std::cout << "Pruning ratio: " << std::fixed << std::setprecision(3) << ratio_pruning << std::endl;
        
        // 写入结果
        result_file << qps << ","
                    << avg_recall << ","
                    << avg_totalscanonj << ","
                    << avg_actualscanonj << ","
                    << ratio_pruning << ","
                    << nprobe << ","
                    << avg_actuallist << "\n";

        if (result_file.fail()) {
            std::cerr << "Failed to write to result file: " << result_path << std::endl;
        }
    }

    return 0;

}