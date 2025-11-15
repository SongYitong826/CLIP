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

#include "index_ivfflat_sorted.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

// 运行命令：./release/test_ivfflat_sorted <data_dir> <nlist> <N> <quantile>
// ./release/test_ivfflat_sorted /storage/vector_data/deep1m 4096 200 0.9999
int main(int argc, char* argv[]) {
    if (argc != 5) {
        std::cerr << "usage: ./test_ivfflat_sorted <data_dir> <nlist> <N> <quantile>\n"
                  << "example: ./test_ivfflat_sorted/storage/sift1m 4096 100 0.9999\n";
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

    std::vector<int> nprobes;
    if(nlist <= 2000){
        nprobes = {5, 8, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200};
        n_v = 1000;
    }
    else{
        nprobes = {5, 8, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500}; // sift、deep
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 550, 650}; // glove
        // nprobes = {30, 40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450}; // tiny
        // nprobes = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60}; // msong
        // nprobes = {40, 60, 80, 100, 120, 150, 180, 200, 250, 300, 400, 500, 600, 700, 800, 900}; // gist
        // nprobes = {500,600};
        n_v = 200;
    }
    // std::vector<int> nprobes = {150};

    /* 0. 取出用户给的数据集前缀 */
    if (!dir.empty() && dir.back() == '/') dir.pop_back(); /* 去掉尾部斜杠 */
    std::string dataset_name = std::filesystem::path(dir).filename().string(); /* 取最后一级目录名作为文件前缀 */
    const std::string prefix = dir + "/" + dataset_name + "_";

    /* 1. 读数据 */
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

    /* 2. 建索引 */
    std::cout << "===== 数据集: " << dataset_name << " =====" << std::endl;
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << std::endl;

    /* 导出：只写 ids+dists，不写原始向量 */
    std::string index_path = dir + "/index/IVFFlatSorted_nlist" + std::to_string(nlist) + 
                            "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin";
    // std::string index_path = dir + "/index/IVFFlatSorted_" + suffix + "_nlist" + std::to_string(nlist) + 
    //                         "_N" + std::to_string(N) + "_quantile" + std::to_string(quantile) + ".bin";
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
        // const std::string index_prefix = "IVFFlatSorted_" + suffix + "_nlist" + std::to_string(nlist);

        std::optional<std::string> opt_existing = vlsm::utils::find_index_by_prefix(index_dir, index_prefix);

        if (opt_existing) {                      // ---- 情况 A：读到旧索引 ----
            const std::string& index_file = *opt_existing;
            std::cout << "检测到旧索引，正在读入: " << index_file << std::endl;
        
            index = vlsm::IndexIVFFlatSorted::load_index(index_file, xb.data(), nb);  // 载入结构 + 旧 lambda
        
            std::cout << "开始重新计算 lambda ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
        
            std::cout << "lambda 更新完成，正在写回: " << index_path << std::endl;
            index->save_index(index_path); 
        }else{
            quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            index     = std::make_unique<vlsm::IndexIVFFlatSorted>(std::move(quantizer), d, nlist);
            // index->cp.max_points_per_centroid = 500;
            // index->cp.min_points_per_centroid = 30;
            // index->cp.niter = 30;
            // index->cp.seed = 6666;
            std::cout << "开始训练索引 ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            index->train(nb, xb.data());
            std::cout << "开始添加数据 ..." << std::endl;
            index->add(nb, xb.data());
            std::cout << "开始计算lambda ..." << std::endl;
            // index->compute_lambda(1000, xq.data());
            // index->compute_lambda_rand(5000);
            index->compute_lambda_by_par(nb, xb.data(), n_q, n_v, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
            std::cout << "索引建立完成, nlist=" << nlist << std::endl;
            std::chrono::duration<double> training_time = end - start;
            index->save_index(index_path);

            // 获取索引文件大小并转换为 MB
            std::filesystem::path index_file_path(index_path);
            std::uintmax_t ivf_size_bytes = std::filesystem::file_size(index_path);
            double ivf_size_mb = static_cast<double>(ivf_size_bytes) / (1024 * 1024);
            double data_size_mb = static_cast<double>(data_size_bytes) / (1024 * 1024);
            double index_size_mb = ivf_size_mb + data_size_mb;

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

    // printf("lambdas: ");
    // for (size_t i = 0; i < index->lambdas.size(); ++i)
    //     printf("%.3f ", index->lambdas[i]);
    // if (index->lambdas.size() > 20) printf("... 共 %zu 个\n", index->lambdas.size());
    // else printf("\n");


    // /* IVF 统计 */      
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
    
    // printf("----- 验证 list 内距离记录 -----\n");
    
    // int list_no = 3;
    
    // auto* flat = dynamic_cast<faiss::IndexFlat*>(index->quantizer);
    // const float* xb_ptr = reinterpret_cast<const float*>(flat->get_xb());
    // const float* cen = xb_ptr + list_no * d;

    // size_t list_sz = index->invlists->list_size(list_no);
    // const faiss::idx_t* ids = index->invlists->get_ids(list_no);
    // const float* codes =
    //     reinterpret_cast<const float*>(index->invlists->get_codes(list_no));
    // std::vector<float> dists_saved = index->get_dists(list_no);

    // printf("list %d 聚类中心前 5 维: [", list_no);
    // for (int i = 0; i < std::min(5, d); ++i) printf("%.3f ", cen[i]);
    // printf("]   向量个数=%zd\n", list_sz);

    // double max_diff = 0.0;
    // for (size_t j = 0; j < list_sz; ++j) {
    //     float computed = faiss::fvec_L2sqr(cen, codes + j * d, d);
    //     float diff = std::abs(computed - dists_saved[j]);
    //     max_diff = std::max(max_diff, double(diff));
    //     if (j < 20)      // 只打印前 5 条
    //         printf("  vec %3zd: id=%ld   computed=%.3f  saved=%.3f  diff=%.3f\n",
    //                 j, ids[j], computed, dists_saved[j], diff);
    // }
    // printf("最大绝对差 = %.6f  %s\n", max_diff,
    //         max_diff < 1e-5 ? "✔️ 一致" : "❌ 不一致");


    /* 3. 逐条查询计时 + 累加 recall */
    std::cout << "\n===== 查询测试 =====" << std::endl;
    const int k_query = std::min(kgt, 10);

    std::vector<faiss::idx_t> I(k_query);      // 单条结果
    std::vector<float> D(k_query);      // 单条距离

    // 打开结果文件，以追加模式
    std::string result_path;
    if(control == 0)
        result_path = "results/QPSRecall_" + dataset_name + "_IVFFlatSorted_k" + std::to_string(k_query) + ".csv";
        // result_path = "results/Parameter_" + dataset_name + "_IVFFlatSorted_k" + std::to_string(k_query) + ".csv";
        // result_path = "results/Scalability_" + dataset_name + "_IVFFlatSorted_k" + std::to_string(k_query) + ".csv";
    else
        result_path = "results/QPSRecall_" + dataset_name + "_IVFFlatSorted_k" + std::to_string(k_query) + 
                      "_control" + std::to_string(control) + ".csv";

    std::ofstream result_file(result_path, std::ios::out | std::ios::app);
    if (!result_file.is_open()) {
        std::cerr << "Failed to open result file: " << result_path << std::endl;
        return 1;
    }

    // 写入表头（如果文件为空）
    if (result_file.tellp() == 0) {
        result_file << "QPS, Recall, DC, Actual_DC, Pruning_ratio, nprobe, Actual_nprobe\n";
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

        nq = std::min(size_t(500), nq);
        for (size_t qi = 0; qi < nq; ++qi) {
            MyIVFStats my_stats; 
            
            auto t0 = std::chrono::steady_clock::now();
            index->search(1, xq.data() + qi * d, k_query,
                            D.data(), I.data(), nullptr, &my_stats.base);
            // index->search_alabation(1, xq.data() + qi * d, k_query,
            //                         D.data(), I.data(), nullptr, &my_stats.base, control);
            auto t1 = std::chrono::steady_clock::now();
            
            total_ms += vlsm::utils::ms_elapsed(t0, t1);
            double recall = vlsm::utils::recall_at_k(gt.data() + qi * kgt, I.data(), k_query);
            // std::cout << "qi: " << qi << ", recall: " << recall <<std::endl;
            total_recall += recall;

            total_scanlist += my_stats.total_scanlist;
            actual_scanlist += my_stats.base.nlist;
            total_scanobj += my_stats.total_scanobj;
            actual_scanobj += my_stats.base.ndis;
            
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

        // double avg_wrongLB = total_wrongLB / nq;
        // double ratio_wrong = avg_wrongLB / avg_scan;

        std::cout << "平均查询时间: " << avg_ms << " ms" << std::endl;
        std::cout << "QPS: " << qps << std::endl;
        std::cout << "Recall@" << k_query << ": " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "total_scan_nlist: " << std::fixed << std::setprecision(3) << avg_totallist << std::endl;
        std::cout << "actual_scan_nlist: " << std::fixed << std::setprecision(3) << avg_actuallist << std::endl;
        std::cout << "total_scanobj: " << std::fixed << std::setprecision(3) << avg_totalscanonj << std::endl;
        std::cout << "actual_scanobj: " << std::fixed << std::setprecision(3) << avg_actualscanonj << std::endl;
        std::cout << "Pruning ratio: " << std::fixed << std::setprecision(3) << ratio_pruning << std::endl;
        // std::cout << "Wrong LB: " << std::fixed << std::setprecision(3) << avg_wrongLB << std::endl;
        // std::cout << "Wrong LB ratio: " << std::fixed << std::setprecision(6) << ratio_wrong << std::endl;

        // 写入结果
        result_file << qps << ","
                    << avg_recall << ","
                    << avg_totalscanonj << ","
                    << avg_actualscanonj << ","
                    << ratio_pruning << ","
                    << nprobe << ","
                    << avg_actuallist << "\n";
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