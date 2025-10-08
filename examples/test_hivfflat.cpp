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
// ./release/test_hivfflat_build /storage/vector_data/deep1m
int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "usage: ./release/test_hivfflat_build <data_dir>\n"
                  << "example: ./release/test_hivfflat_build /storage/vector_data/deep1m\n";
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

    const int nlist = int(std::sqrt(nb));   // 经验设定
    const int nsplit = 10;                  // 分片数量
    const std::string sub_index_dir = dir + "/index/HierarchyIVFFlat";
    std::filesystem::create_directories(sub_index_dir);

    // === 2. 分片构建或加载 IndexIVFFlatSorted ===
    std::vector<std::shared_ptr<IndexIVFFlatSorted>> sub_indexes;
    sub_indexes.reserve(nsplit);
    size_t chunk_size = nb / nsplit;

    for (int i = 0; i < nsplit; ++i) {
        size_t start = i * chunk_size;
        size_t end   = (i == nsplit - 1) ? nb : (i + 1) * chunk_size;
        size_t local_size = end - start;
        const float* xb_chunk = xb.data() + start * d;

        std::string idx_path = sub_index_dir + "/IVFFlatSorted_nlist" +
                               std::to_string(nlist) + "_" + std::to_string(i) + ".bin";

        std::unique_ptr<faiss::IndexFlat> quantizer = std::make_unique<faiss::IndexFlatL2>(d);
        std::shared_ptr<IndexIVFFlatSorted> sub_index;

        if (std::filesystem::exists(idx_path)) {
            std::cout << "🟢 加载已存在子索引: " << idx_path << std::endl;
            sub_index = IndexIVFFlatSorted::load_index(idx_path, xb_chunk, local_size, quantizer);
        } else {
            std::cout << "🟡 构建子索引: " << idx_path << std::endl;
            sub_index = std::make_shared<IndexIVFFlatSorted>(quantizer.get(), d, nlist);

            auto t0 = std::chrono::high_resolution_clock::now();
            sub_index->train(local_size, xb_chunk);
            sub_index->add(local_size, xb_chunk);
            sub_index->compute_lambda(500, xq.data());
            auto t1 = std::chrono::high_resolution_clock::now();

            sub_index->save_index(idx_path);
            std::chrono::duration<double> dur = t1 - t0;
            std::cout << "✅ 第 " << i << " 个索引构建完成 (" << dur.count() << "s)\n";
        }

        sub_indexes.push_back(sub_index);
    }

    // === 3. 构建层次索引 ===
    std::cout << "\n===== 构建层次索引 IndexHierarchyIVFFlat =====\n";
    IndexHierarchyIVFFlat hierarchy_index;
    hierarchy_index.buildIndex(sub_indexes);

    std::cout << "\n===== 层次索引结构信息 =====\n";
    hierarchy_index.printStructure();

    std::cout << "\n✅ 层次索引构建完成。\n";
    return 0;
}
