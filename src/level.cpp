#include "level.h"
#include "utils/utils.h"
#include <faiss/IndexIVFFastScan.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/invlists/InvertedLists.h>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <optional>
#include <iostream>

namespace vlsm {

using HIVF = vlsm::IndexHierarchyIVFFlat;
using IVFS = vlsm::IndexIVFFlatSorted;

    
void Level::add_segment(std::unique_ptr<Segment> segment) {
    ntotal += segment->index->ntotal;
    segments.push_back(std::move(segment));
    count++;
}

std::unique_ptr<Segment> Level::create_segment(int seg_id, std::vector<faiss::idx_t> global_ids, 
                                std::string index_dir, std::string hivf_path, std::string ivf_path,
                                int nb, const float* xb, size_t nlist, size_t height,
                                int n_q, int n_c, int N, float quantile,
                                int n_q2, int n_c2, int N2, float quantile2)
{
    auto hivf = std::make_unique<HIVF>(d, faiss_metric);
    bool load = std::filesystem::exists(hivf_path);
    if(!load){
        std::cout << "Start building HIVFFlat...."  << "\n";
        hivf->buildIndex(index_dir, ivf_path, nlist, 
                         height, nb, xb, 
                         n_q, n_c, N, quantile,
                         n_q2, n_c2, N2, quantile2);
        // hivf->save_index(hivf_path, ivf_path);
        // std::cout << "HIVFFlat has been saved to" << hivf_path << "\n";
    }else{
        hivf = vlsm::IndexHierarchyIVFFlat::load_index(hivf_path, ivf_path, xb, nb);
    }

    auto seg_ptr = std::make_unique<Segment>(seg_id, std::move(hivf), std::move(global_ids));
    return seg_ptr;  
}

std::unique_ptr<Segment> Level::create_segment(int seg_id, std::vector<faiss::idx_t> global_ids, 
                        std::string index_dir, std::string index_path,
                        int nb, const float* xb, size_t nlist,
                        int n_q, int n_c, int N, float quantile)
{
    std::unique_ptr<vlsm::IndexIVFFlatSorted> ivf;

    bool load = std::filesystem::exists(index_path);
    if (!load) {      
        const std::string index_prefix = utils::extract_index_prefix(index_path) + std::to_string(nlist);
        std::optional<std::string> opt_existing = utils::find_index_by_prefix(index_dir, index_prefix);

        if (opt_existing) {
            const std::string& index_file = *opt_existing;
            std::cout << "检测到旧索引，正在读入: " << index_file << std::endl;
            ivf = vlsm::IndexIVFFlatSorted::load_index(index_file, xb, nb);
            std::cout << "开始重新计算 lambda ..." << std::endl;
            ivf->compute_lambda_by_par(nb, xb, n_q, n_c, N, quantile);
            std::cout << "lambda 更新完成！" << std::endl;
            // ivf->save_index(index_path); 
        }else{
            auto quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            ivf     = std::make_unique<vlsm::IndexIVFFlatSorted>(std::move(quantizer), d, nlist, faiss_metric);
            std::cout << "开始训练索引 ..." << std::endl;
            ivf->train(nb, xb);
            std::cout << "开始添加数据 ..." << std::endl;
            ivf->add(nb, xb);
            std::cout << "开始计算lambda ..." << std::endl;
            ivf->compute_lambda_by_par(nb, xb, n_q, n_c, N, quantile);
            std::cout << "索引建立完成, nlist=" << nlist << std::endl;
            // ivf->save_index(index_path);
        }
    } 
    else {  // ===== 已有：直接读盘 =====
        std::cout << "loading index from " << index_path << '\n';
        ivf = vlsm::IndexIVFFlatSorted::load_index(index_path, xb, nb);
    }

    auto seg_ptr = std::make_unique<Segment>(seg_id, std::move(ivf), std::move(global_ids));
    return seg_ptr;
}

int Level::get_data_count()
{
    if (segments.empty())
        throw std::runtime_error("Level is empty!");

    int total = 0;
    for (const auto& seg : segments) {
        total += seg->index->ntotal;
    }
    ntotal = total;
    return total;
}

void Level::get_segment_data(float* data, faiss::idx_t* data_ids) const
 { 
    if (segments.empty())
        throw std::runtime_error("Level is empty!");
 
    int offset = 0, count = 0;
    for (size_t s = 0; s < segments.size(); ++s) {
        const auto& seg = segments[s];
        int n = seg->index->ntotal;
        if (n == 0) continue;

        if (auto* h = dynamic_cast<HIVF*>(seg->index.get()))
            h->src_ivf->reconstruct_n(0, n, data + offset * d);
        else if (auto* s = dynamic_cast<IVFS*>(seg->index.get()))
            s->reconstruct_n(0, n, data + offset * d);
        else
            throw std::runtime_error("Unknown IVF sub-class");

        /* 全局 id */
        std::memcpy(data_ids + offset, seg->map_ids.data(), n * sizeof(faiss::idx_t));
        offset += n;
    }

}

void Level::search(const float* q, int k, float* distances, 
                    faiss::idx_t* labels, faiss::IndexIVFStats* stats) const 
{
    if (count == 0 || k <= 0) return;

    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    std::vector<float>       simi(k, HUGE_VALF);
    std::vector<faiss::idx_t> idxi(k, -1);
    faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

    /* 1. 逐段搜索 */
    for (int s = 0; s < count; ++s) {    
        std::vector<float>  dis(k);
        std::vector<faiss::idx_t>  idx(k);

        const auto& seg = segments[s];

        const auto* ivf = seg->index.get();
        if (auto* h = dynamic_cast<HIVF*>(seg->index.get())){
            if(h->ntotal == 0) break;
            h->search(1, q, k, dis.data(), idx.data(), nullptr, stats);
        }
        else if (auto* s = dynamic_cast<IVFS*>(seg->index.get())){
            if(s->ntotal == 0) break;
            s->search(1, q, k, dis.data(), idx.data(), nullptr, stats);
        }
                
        // 整理数据id
        for (int i = 0; i < k; ++i) {
            idx[i] = seg->map_ids[idx[i]];
        }

        faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                        dis.data(), idx.data(), k);
    }

    /* 3. 堆逆序 -> 升序输出 */
    faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
    std::memcpy(distances, simi.data(), k * sizeof(float));
    std::memcpy(labels, idxi.data(), k * sizeof(faiss::idx_t));
}
    

}  // namespace vlsm