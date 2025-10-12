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

#include "index_hierarchy_ivfflat.h"
#include "index_ivfflat_sorted.h"
#include "utils/io.h"
#include "utils/utils.h"

using namespace vlsm;

// 运行命令：
// ./release/test_hivfflat /storage/vector_data/deep1m
int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "usage: ./release/test_hivfflat <data_dir>\n"
                  << "example: ./release/test_hivfflat /storage/vector_data/deep1m\n";
        return 1;
    }

    std::string dir = argv[1];
    if (!dir.empty() && dir.back() == '/') dir.pop_back();

    std::string dataset_name = std::filesystem::path(dir).filename().string();
    const std::string prefix = dir + "/" + dataset_name + "_";

    // === 1. 读数据 ===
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

    std::cout << "===== 数据集: " << dataset_name << " =====\n";
    std::cout << "nb = " << nb << "  nq = " << nq << "  d = " << d << "\n";

    const int nsplit = 10;                  // 分片数量
    const size_t chunk_size = nb / nsplit;
    const int nlist = int(std::sqrt(chunk_size));
    const std::string sub_index_dir = dir + "/index/HierarchyIVFFlat";
    std::filesystem::create_directories(sub_index_dir);

    // === 2. 分片构建或加载 IndexIVFFlatSorted ===
    std::vector<std::shared_ptr<faiss::IndexFlat>> quantizers;
    quantizers.reserve(nsplit);
    std::vector<std::shared_ptr<vlsm::IndexIVFFlatSorted>> sub_indexes;
    sub_indexes.reserve(nsplit);

    // == 循环体 ==
    for (int i = 0; i < nsplit; ++i) {
        size_t start = i * chunk_size;
        size_t end   = (i == nsplit - 1) ? nb : (i + 1) * chunk_size;
        size_t local_size = end - start;
        const float* xb_chunk = xb.data() + start * d;

        std::string idx_path = sub_index_dir + "/IVFFlatSorted_nlist" +
                            std::to_string(nlist) + "_" + std::to_string(i) + ".bin";

        // 用 shared_ptr 管理 quantizer 生命周期
        auto quant = std::make_shared<faiss::IndexFlatL2>(d);
        std::shared_ptr<IndexIVFFlatSorted> sub_index;

        if (std::filesystem::exists(idx_path)) {
            std::cout << "🟢 加载已存在子索引: " << idx_path << std::endl;
            {
                std::unique_ptr<faiss::IndexFlat> quant_u = std::make_unique<faiss::IndexFlatL2>(d);
                std::unique_ptr<IndexIVFFlatSorted> up = IndexIVFFlatSorted::load_index(idx_path, xb_chunk, local_size, quant_u);
                quantizers.push_back(std::shared_ptr<faiss::IndexFlat>(quant_u.release()));
                sub_index = std::shared_ptr<IndexIVFFlatSorted>(up.release());  
            }
        } else {
            std::cout << "🟡 构建子索引: " << idx_path << std::endl;

            sub_index = std::make_shared<IndexIVFFlatSorted>(quant.get(), d, nlist);

            auto t0 = std::chrono::high_resolution_clock::now();
            sub_index->train(local_size, xb_chunk);
            sub_index->add(local_size, xb_chunk);
            sub_index->compute_lambda(500, xq.data());
            auto t1 = std::chrono::high_resolution_clock::now();

            sub_index->save_index(idx_path);
            std::chrono::duration<double> dur = t1 - t0;
            std::cout << "✅ 第 " << i << " 个索引构建完成 (" << dur.count() << "s)\n";

            // 保存 quantizer 以延长其生命周期
            quantizers.push_back(quant);
        }

        // 最后把子索引加入容器（如果 sub_index 为空要警告并跳过）
        if (sub_index) {
            sub_indexes.push_back(sub_index);
        } else {
            std::cerr << "[WARN] sub_index is null for slice " << i << ". skipping.\n";
        }
    } // end for

    // === 3. 构建层次索引 ===
    std::cout << "\n===== 构建层次索引 IndexHierarchyIVFFlat =====\n";
    IndexHierarchyIVFFlat hierarchy_index(d, faiss::METRIC_L2);
    std::vector<vlsm::IndexIVFFlatSorted*> ivf_ptrs;
    ivf_ptrs.reserve(sub_indexes.size());
    for (auto& p : sub_indexes) {
        ivf_ptrs.push_back(p.get());
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    hierarchy_index.buildIndex(ivf_ptrs, 500, xq.data());
    auto t1 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> dur = t1 - t0;
    std::cout << "层次索引构建时间：" << dur.count() << "s\n";

    std::cout << "\n===== 层次索引结构信息 =====\n";
    hierarchy_index.printStructure();

    std::cout << "\n✅ 层次索引构建完成。\n";
    return 0;
}
