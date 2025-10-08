// test_buffer.cpp
#include "buffer.h"
#include "utils/io.h"
#include "utils/utils.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdio> 
#include <filesystem>


using namespace vlsm;

// 运行命令：./release/test_buffer /storage/vector_data/sift1m
int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "usage: ./test_buffer  <data_dir>   (dir contains *base.fvecs *query.fvecs *groundtruth.ivecs)\n";
        return 1;
    }

    /* 0. 取出用户给的数据集前缀 */
    std::string dir   = argv[1];
    if (!dir.empty() && dir.back() == '/') dir.pop_back(); /* 去掉尾部斜杠 */
    std::string dataset_name = std::filesystem::path(dir).filename().string(); /* 取最后一级目录名作为文件前缀 */
    const std::string prefix = dir + "/" + dataset_name + "_";

    /* 1. 读数据 */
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

    /* 2. 建 Buffer */
    const int capacity = 10000;
    const int iter     = 3;                // 轮数
    const int k        = 10;               // top-k
    Buffer buf(d, capacity, faiss::METRIC_L2);

    /* 3. 多轮次 */
    size_t global_offset = 0;
    for (int rnd = 0; rnd < iter; ++rnd) {
        std::cout << "\n========= Round " << rnd + 1 << " =========\n";

        /* 3.1 插入本轮数据 [global_offset, global_offset + capacity) */
        size_t start = global_offset;
        size_t end   = std::min(start + capacity, nb);
        for (size_t i = start; i < end; ++i) {
            int64_t id = buf.add(xb.data() + i * d, global_offset);
        }
        std::cout << "inserted range [" << start << ", " << end << ")\n";

        // /* 3.2 建 IVF + 计时 */
        // auto t0 = std::chrono::steady_clock::now();
        // buf.build_ivf();
        // auto t1 = std::chrono::steady_clock::now();
        // double ivf_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        // std::cout << "IVF build time  : " << std::fixed << std::setprecision(2)
        //           << ivf_ms << " ms\n";

        // /* 3.3 IVF 统计 */
        // if (auto* ivf = dynamic_cast<faiss::IndexIVFFlat*>(buf.ivf_segment())) {
        //     printf("----- IVF  Summary -----\n");
        //     printf("ntotal          : %zd\n", ivf->ntotal);
        //     printf("nlist           : %zd\n", ivf->nlist);
        //     printf("nprobe(default) : %ld\n", ivf->nprobe);
        //     size_t tot = 0, max = 0, empty = 0;
        //     for (size_t i = 0; i < ivf->nlist; ++i) {
        //         size_t sz = ivf->invlists->list_size(i);
        //         tot += sz; max = std::max(max, sz); empty += (sz == 0);
        //     }
        //     printf("avg list len    : %.1f\n", double(tot) / (ivf->nlist - empty));
        //     printf("max list len    : %zd\n", max);
        //     printf("empty lists     : %zd / %zd (%.1f %%)\n",
        //            empty, ivf->nlist, 100.0 * empty / ivf->nlist);
        // }

        /* 3.4 搜索 100 条 query + 计时 */
        std::cout << "---- searching ----\n";
        const int qn = std::min(size_t(3), nq);
        std::vector<float>   distances(k);
        std::vector<int64_t> labels(k);
        double search_ms = 0.0;
        for (int i = 0; i < qn; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            buf.search(xq.data() + i * d, k, distances.data(), labels.data());
            auto t1 = std::chrono::steady_clock::now();
            search_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            // /* ---------- 打印本条查询的 top-k ---------- */
            // std::cout << "query " << i << " top-" << k << ":\n";
            // for (int j = 0; j < k; ++j) {
            //     std::cout << "  rank " << j
            //             << "  id=" << labels[j]
            //             << "  dist=" << distances[j] << '\n';
            // }
        }
        
        std::cout << "avg search time = "
                  << std::fixed << std::setprecision(3)
                  << search_ms / qn << " ms/query\n";

        /* 3.5 下一轮起点 */
        global_offset = end;
        if (global_offset >= nb) break;   // 数据用完提前结束

        /* 3.6 reset buffer */
        buf.reset();
    }

    std::cout << "\nAll rounds finished.\n";
    return 0;
}