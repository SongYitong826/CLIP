#include "index_hierarchy_ivfflat.h"
#include "utils/utils.h"
#include <faiss/index_io.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <cstdio>
#include <stdexcept>
#include <omp.h>
#include <set>
#include <random>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <optional>

namespace vlsm {

/* =================================================== */
/* ---------------- IndexHierarchyIVFFlat -------------- */
/* =================================================== */

#ifdef __AVX512F__
#  pragma message("AVX512F macro is ON in index_hierarchy_ivfflat.cpp")
#else
#  pragma message("AVX512F macro is OFF in index_hierarchy_ivfflat.cpp")
#endif

#ifdef _OPENMP
#  pragma message("OpenMP is ON in index_hierarchy_ivfflat.cpp")
#else
#  pragma message("OpenMP is OFF in index_hierarchy_ivfflat.cpp")
#endif

IndexHierarchyIVFFlat::IndexHierarchyIVFFlat(size_t d, faiss::MetricType metric)
    : d(d),
      height(0),
      faiss_metric_(metric),
      sqid(){}


void IndexHierarchyIVFFlat::reset() {
    ivf_indexes.clear();
    sqid.clear();
    root.reset();
    ntotal = 0;
    height = 0;
    d = 0;
}

/* ---------- 递归搜集所有叶子 ---------- */
static void collect_leaves(vlsm::IVFNode* node, std::vector<vlsm::IVFLeafNode*>& leaves) {
    if (node->isLeaf()) {
        leaves.push_back(static_cast<vlsm::IVFLeafNode*>(node));
        return;
    }
    auto* nonleaf = static_cast<vlsm::IVFNonLeafNode*>(node);
    for (auto* child : nonleaf->children) {
        if (child) 
            collect_leaves(child, leaves);
    }
}


//**************** 计算root下面那层非叶节点的 lambdas ****************/
void IndexHierarchyIVFFlat::compute_nonleaf_lambda_by_par( int nq, /*query 的长度*/
                                                            const float* q, /*query*/
                                                            int n_q, /*随机 query 数量*/
                                                            int n_c, /*随机数据量*/
                                                            int N_, /*分片数量*/
                                                            float quantile)
{
    if (!root) {
        std::cout << "[IndexHierarchyIVFFlat] No root node.\n";
        return;
    }
    int nlist = static_cast<int>(root->n_sub_element);
    if (ntotal == 0 || nlist == 0) {
        std::cout << "[IndexHierarchyIVFFlat] ntotal/nlist is 0.\n";
        return;
    }

    if(sqid.size() != static_cast<size_t>(n_q)){
        sqid.clear();
        sqid.reserve(n_q);
        std::mt19937 rng(12345);
        std::uniform_int_distribution<faiss::idx_t> dist(0, nq - 1);
        std::set<faiss::idx_t> unique_ids;
        while(static_cast<int>(unique_ids.size()) < n_q){
            unique_ids.insert(dist(rng));
        }
        for(auto id : unique_ids)
            sqid.push_back(id);
    }

    using DistancePair = std::pair<float, float>; // (a^2, cos)

    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < nlist; i++) {
        if (!root->children[i]) continue;
        
        vlsm::IVFNonLeafNode* nonleaf = static_cast<vlsm::IVFNonLeafNode*>(root->children[i]);
        const float* c = nonleaf->center_point;
        nonleaf->lambdas.resize(N_, -2.f);
        nonleaf->N = N_;

        std::vector<DistancePair> collect_pairs(n_q);
        for (faiss::idx_t qi = 0; qi < n_q; ++qi){
            int qid = sqid[qi];
            const float* q_val = q + qid * d;
            const float dist_qc = faiss::fvec_L2sqr(c, q_val, d);
            std::vector<float> cq(d);
            faiss::fvec_sub(d, q_val, c, cq.data());

            std::vector<vlsm::IVFLeafNode*> leaves;
            collect_leaves(nonleaf, leaves);
            
            // 均匀的在这些叶节点中采样
            int n_leave = leaves.size();
            int n_per_leave = n_c / n_leave;
            std::mt19937 rng(12345);
            float gmax = -2.f;
                      
            for(int li = 0; li < n_leave; li++){
                const size_t list_size = leaves[li]->n_sub_element;
                const faiss::idx_t* ids = leaves[li]->ids;
                const float* codes = leaves[li]->codes;

                std::uniform_int_distribution<faiss::idx_t> dist(0, list_size - 1);

                int n_sample = std::min(n_per_leave, (int)list_size);
                int valid_samples = 0; // 记录有效采样点数量
                for (int idx = 0; idx < n_sample; idx++) {
                    faiss::idx_t offset = dist(rng);
                    int vid = ids[offset];
                    if (qid == vid) continue;

                    valid_samples++;
                    const float* vcode = codes + offset * d;
                    float cth = vlsm::utils::cos_theta_with_cq(c, q_val, vcode, d, cq.data());
                    if (cth > gmax) gmax = cth;
                }

                if (valid_samples == 0) {
                    // std::cerr << "[WARNING] No valid samples for qid=" << qid << " in leaf node.\n";
                    gmax = 1.f;
                }
            }  
            collect_pairs[qi] = {dist_qc, gmax};
        } 

        std::sort(collect_pairs.begin(), collect_pairs.end(),
              [](const DistancePair &a, const DistancePair &b) {
                  return a.first < b.first;
              });

        nonleaf->minDist = collect_pairs[0].first;
        float maxDist = collect_pairs[collect_pairs.size() - 1].first;

        // 检查 maxDist 和 minDist 是否有效
        if (!std::isfinite(maxDist) || !std::isfinite(nonleaf->minDist)) {
            std::cerr << "[ERROR] Invalid maxDist or minDist for node_id=" << nonleaf->node_id
                      << ", minDist=" << nonleaf->minDist << ", maxDist=" << maxDist 
                      << ", collect size=" << collect_pairs.size() << "\n";
            continue;
        }

        nonleaf->step = (maxDist - nonleaf->minDist) / N_;
        if (!std::isfinite(nonleaf->step) || nonleaf->step <= 1e-6) {
            std::cerr << "[ERROR] Invalid step for node_id=" << nonleaf->node_id
                      << ", step=" << nonleaf->step << "\n";
            continue;
        }

        /* ---------- 分桶 + 分位数 ---------- */
        const int64_t M = collect_pairs.size();
        if (M == 0) { 
            // std::cerr << "[ERROR] No valid pairs for nonleaf node_id=" << nonleaf->node_id << "\n";
            continue;
        }
        std::fill(nonleaf->lambdas.begin(), nonleaf->lambdas.end(), -2.0f);

        std::vector<std::vector<float>> buf(N_);
        for (int64_t i = 0; i < M; ++i) {
            double pos = (collect_pairs[i].first - nonleaf->minDist) / nonleaf->step;
            int b = (int)pos;                // 桶编号
            if (b >= N_) b = N_ - 1;
            buf[b].push_back(collect_pairs[i].second);
        }

        for (int b = 0; b < N_; ++b) {
            auto &v = buf[b];
            if (v.empty()) {                 // 桶为空
                continue;
            }
            int64_t k = (int64_t)(quantile * (v.size() - 1));
            std::nth_element(v.begin(), v.begin() + k, v.end());
            nonleaf->lambdas[b] = v[k];
        }

        // 处理空桶
        if(buf[0].empty()){
            nonleaf->lambdas[0] = std::abs(nonleaf->lambdas[1] - 2.0f) < 1e-6 ? 
                                    1.0f : nonleaf->lambdas[1]; 
        }
        if(buf[N_-1].empty()){
            nonleaf->lambdas[N_-1] = std::abs(nonleaf->lambdas[N_-2] - 2.0f) < 1e-6 ? 
                                        1.0f : nonleaf->lambdas[N_-2]; 
        }
        for (int b = 1; b < N_-1; ++b) {
            auto &v = buf[b];
            if (v.empty()) {  
                int non_empty_idx = b-1;
                while(std::abs(nonleaf->lambdas[non_empty_idx] - 2.0f) < 1e-6){
                    non_empty_idx--;
                }
                nonleaf->lambdas[b] = nonleaf->lambdas[non_empty_idx];    
            }
        }

        // // 保证 lambdas 单调递增
        // float current_threshold = nonleaf->lambdas[N_ - 1];
        //     for (int i = N_ - 2; i >= 0; --i) {
        //         if (nonleaf->lambdas[i] < current_threshold) 
        //             nonleaf->lambdas[i] = current_threshold;
        //         else 
        //             current_threshold = nonleaf->lambdas[i];
                
        // }

        // // std::cout << "[DEBUG] Node id=" << nonleaf->node_id << " lambdas=";
        // for (int b = 0; b < std::min<int>(5, N_); ++b) {
        //     std::cout << nonleaf->lambdas[b] << ", ";
        // }
        // std::cout << "...\n";
    }
}


float IndexHierarchyIVFFlat::get_lambda_by_par(IVFNode* node, float coarse_d2) const{
    int idx = (int)((coarse_d2 - node->minDist) / node->step);
    if (idx < 0) idx = 0;
    if (idx >= node->N) idx = node->N - 1;

    if (node->isLeaf()) {
        auto* leaf = static_cast<IVFLeafNode*>(node);
        return (*leaf->lambdas)[idx];
    } else {
        auto* nonleaf = static_cast<IVFNonLeafNode*>(node);
        return nonleaf->lambdas[idx];
    }
}

/* --------------------------------------------------- */
// 只对聚类中心再聚类
void IndexHierarchyIVFFlat::buildIndex(std::vector<IndexIVFFlatSorted*> ivfs)
{
    if (ivfs.empty()) {
        throw std::invalid_argument("[buildIndex] ivfs is empty!");
    }
    const size_t n_ivf = ivfs.size();
    const size_t N = ivfs[0]->N;

    /**************** 1. 收集所有聚类中心 ****************/
    size_t ntotal_centers = 0;
    for (const auto ivf : ivfs) ntotal_centers += ivf->nlist;

    const size_t dim = this->d;
    std::vector<float> centerBuffer(dim * ntotal_centers);
    std::vector<std::pair<uint32_t, uint32_t>> center_locs(ntotal_centers);

    std::cout << "n_ivf=" << n_ivf << " dim=" << dim << " ntotal_centers=" << ntotal_centers << "\n";

    size_t global_id = 0;
    size_t offset = 0;
    for (size_t i = 0; i < n_ivf; ++i) {
        const auto ivf = ivfs[i];
        if (!ivf) {
            std::cerr << "[ERROR] ivfs[" << i << "] is nullptr\n";
            continue;
        }

        auto* quantizer = dynamic_cast<faiss::IndexFlat*>(ivf->quantizer);
        
        size_t copy_len = ivf->nlist * dim;
        const void* raw_xb = quantizer->get_xb();
        const float* centers = reinterpret_cast<const float*>(raw_xb);
        std::memcpy(centerBuffer.data() + offset, centers, copy_len * sizeof(float));

        for (size_t j = 0; j < ivf->nlist; ++j, ++global_id) {
            center_locs[global_id] = { static_cast<uint32_t>(i), static_cast<uint32_t>(j) };
        }

        offset += copy_len;
    }

    /**************** 2. 对中心再做一次聚类 ****************/
    size_t nlist = static_cast<size_t>(std::sqrt(ntotal_centers));
    // size_t nlist = 10;
    if (nlist < 1) 
        nlist = 1;

    faiss::IndexFlatL2 quantizer(dim);
    // IndexIVFFlatSorted index(&quantizer, dim, nlist);
    faiss::IndexIVFFlat index(&quantizer, dim, nlist);
    index.train(ntotal_centers, centerBuffer.data());
    index.add(ntotal_centers, centerBuffer.data());

    /**************** 3. 构造根节点 ****************/
    auto* rootNode = new vlsm::IVFRootNode(nlist);
    this->root.reset(rootNode);

    /**************** 4. 构造第二层大簇节点 ****************/
#pragma omp parallel for schedule(dynamic)
    for (int64_t list_no = 0; list_no < static_cast<int64_t>(nlist); ++list_no) {
        const size_t list_size = index.invlists->list_size(static_cast<size_t>(list_no));

        // 深拷贝中心点
        std::vector<float> my_center(dim);
        auto* quantizer = dynamic_cast<faiss::IndexFlat*>(index.quantizer);
        const float* centers = reinterpret_cast<const float*>(quantizer->get_xb());
        std::memcpy(my_center.data(), centers + static_cast<size_t>(list_no) * dim, dim * sizeof(float));

        auto* bigNode = new vlsm::IVFNonLeafNode(static_cast<int>(list_no), list_size, my_center.data(), N, d);

        // 用于恢复id
        std::vector<int> global_ids(ivfs.size(), 0);
        for (size_t i = 1; i < ivfs.size(); i++){
            global_ids[i] = global_ids[i - 1] + ivfs[i - 1]->ntotal;
        }

        // 叶节点都是浅拷贝
        const faiss::idx_t* cluster_ids = index.invlists->get_ids(static_cast<size_t>(list_no));
        for (size_t sub_idx = 0; sub_idx < list_size; ++sub_idx) {
            faiss::idx_t cluster_id = cluster_ids[sub_idx];
            auto [ivf_idx, list_idx] = center_locs[cluster_id];
            const auto src_ivf = ivfs[ivf_idx];
            
            size_t sub_list_size = src_ivf->invlists->list_size(list_idx);
            auto* src_quantizer = dynamic_cast<faiss::IndexFlat*>(src_ivf->quantizer);
            const float* sublist_center = reinterpret_cast<const float*>(src_quantizer->get_xb()) + list_idx * dim;
            const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(list_idx);
            // 修正 id
            for (size_t id_i = 0; id_i < sub_list_size; id_i++){
                const_cast<faiss::idx_t*>(src_ids)[id_i] += global_ids[ivf_idx];
            }
            const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(list_idx));
            const std::vector<float>* src_lambda = &(src_ivf->lambdas);
            const float* src_dists = src_ivf->dists_[list_idx].data();

            auto* leafNode = new vlsm::IVFLeafNode(sub_idx, sub_list_size, sublist_center,
                                                   src_ids, src_codes, src_dists, src_lambda);
            
            leafNode->minDist = src_ivf->minDist;
            leafNode->step = src_ivf->step;
            leafNode->N = src_ivf->N;
            bigNode->children[sub_idx] = leafNode;
        }

        // 写回 root（线程安全）
        #pragma omp critical
        {
            rootNode->children[static_cast<size_t>(list_no)] = bigNode;
        }
    } // end parallel for

    /**************** 6. 收尾 ****************/
    this->height = 3; // rootNode 是第 1 层
    this->ivf_indexes = ivfs;
    this->ntotal = 0;
    for (const auto ivf : ivfs) 
        this->ntotal += ivf->ntotal;

}

// 试试直接重新聚类
void IndexHierarchyIVFFlat::buildIndex(std::string dir, std::string index_path, 
                                        int n_x, const float* x, size_t nlist,
                                        int n_q, int n_c, int N, float quantile)
{
    size_t dim = this->d;
    
    /**************** 1. 对数据重新聚类 ****************/

    // 若检测到前缀相同的索引，直接读入
    const std::string index_dir  = dir + "/index";
    const std::string index_prefix = "IVFFlatSorted_nlist" + std::to_string(nlist);
    bool load = std::filesystem::exists(index_path);

    if (!load) {      
        // omp_set_num_threads(192);
        auto find_index_by_prefix = [&](const std::string& folder,
                                        const std::string& prefix) -> std::optional<std::string> {
            if (!std::filesystem::exists(folder) ||
                !std::filesystem::is_directory(folder))
                return std::nullopt;

            for (const auto& entry : std::filesystem::directory_iterator(folder)) {
                if (!entry.is_regular_file()) continue;
                const std::string fname = entry.path().filename().string();
                // C++20 可用 starts_with；低于 C++20 用 rfind
        #if __cpp_lib_string_starts_ends_with >= 201711L
                if (fname.starts_with(prefix))
        #else
                if (fname.rfind(prefix, 0) == 0)   // 0 表示从位置 0 开始匹配
        #endif
                {
                    return entry.path().string();  // 返回完整路径
                }
            }
            return std::nullopt;
        };

        std::optional<std::string> opt_existing = find_index_by_prefix(index_dir, index_prefix);

        if (opt_existing) {                      // ---- 情况 A：读到旧索引 ----
            const std::string& index_file = *opt_existing;
            std::cout << "检测到旧索引，正在读入: " << index_file << std::endl;
        
            src_ivf = vlsm::IndexIVFFlatSorted::load_index(index_file, x, n_x, src_quantizer);
        
            std::cout << "开始重新计算 lambda ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
        
            std::cout << "lambda 更新完成，正在写回: " << index_path << std::endl;
            src_ivf->save_index(index_path); 
        }else{
            src_quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            src_ivf     = std::make_unique<vlsm::IndexIVFFlatSorted>(src_quantizer.get(), d, nlist);
            std::cout << "开始训练索引 ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            src_ivf->train(n_x, x);
            std::cout << "开始添加数据 ..." << std::endl;
            src_ivf->add(n_x, x);
            std::cout << "开始计算lambda ..." << std::endl;
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
            std::cout << "索引建立完成, nlist=" << nlist << std::endl;
            std::chrono::duration<double> training_time = end - start;
            src_ivf->save_index(index_path);
        }

    } 
    else {  // ===== 已有：直接读盘 =====
        std::cout << "loading index from " << index_path << '\n';

        src_ivf = vlsm::IndexIVFFlatSorted::load_index(index_path, x, n_x, src_quantizer);
    }

    /**************** 2. 对聚类中心再聚类 ****************/    
    const void* raw_centers = src_quantizer->get_xb();
    const float* centers = reinterpret_cast<const float*>(raw_centers);

    size_t nlist2 = static_cast<size_t>(std::sqrt(nlist));
    faiss::IndexFlatL2 quantizer2(dim);
    faiss::IndexIVFFlat index2(&quantizer2, dim, nlist2);
    index2.train(nlist, centers);
    index2.add(nlist, centers);

    /**************** 3. 构造根节点 ****************/
    auto* rootNode = new vlsm::IVFRootNode(nlist2);
    this->root.reset(rootNode);

    /**************** 4. 构造第二层大簇节点 ****************/
    const float* big_centers = reinterpret_cast<const float*>(quantizer2.get_xb());
#pragma omp parallel for schedule(dynamic)
    for (int64_t list_no = 0; list_no < static_cast<int64_t>(nlist2); ++list_no) {
        const size_t list_size = index2.invlists->list_size(static_cast<size_t>(list_no));

        // 深拷贝中心点
        std::vector<float> my_center(dim);
        std::memcpy(my_center.data(), big_centers + static_cast<size_t>(list_no) * dim, dim * sizeof(float));
        auto* bigNode = new vlsm::IVFNonLeafNode(static_cast<int>(list_no), list_size, my_center.data(), N, d);

        // 叶节点都是浅拷贝
        const faiss::idx_t* cluster_ids = index2.invlists->get_ids(static_cast<size_t>(list_no));
        for (size_t sub_idx = 0; sub_idx < list_size; ++sub_idx) {
            faiss::idx_t cluster_id = cluster_ids[sub_idx];

            size_t sub_list_size = src_ivf->invlists->list_size(cluster_id);
            const float* sublist_center = reinterpret_cast<const float*>(src_quantizer->get_xb()) + cluster_id * dim;
            const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(cluster_id);
            const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(cluster_id));
            const std::vector<float>* src_lambda = &(src_ivf->lambdas);
            const float* src_dists = src_ivf->dists_[cluster_id].data();

            auto* leafNode = new vlsm::IVFLeafNode(sub_idx, sub_list_size, sublist_center,
                                                   src_ids, src_codes, src_dists, src_lambda);
            
            leafNode->minDist = src_ivf->minDist;
            leafNode->step = src_ivf->step;
            leafNode->N = src_ivf->N;
            bigNode->children[sub_idx] = leafNode;
        }

        // 写回 root（线程安全）
        #pragma omp critical
        {
            rootNode->children[static_cast<size_t>(list_no)] = bigNode;
        }
    } // end parallel for

    /**************** 6. 收尾 ****************/
    height = 3; // rootNode 是第 1 层
    ntotal = src_ivf->ntotal;
}


/* -------------------m 个 n 层树合并为 n+1 层------------------------------- */
void IndexHierarchyIVFFlat::mergeIndex(std::vector<IndexHierarchyIVFFlat*> ivfs) {
    /* TODO:
     * 把多个已经建好的 hierarchy 再合并成一棵更大的树
     */
}


static void knn_node_L2sqr(
    const float* x, // query
    size_t nx,
    size_t d,
    std::vector<IVFNode*> children,
    size_t n_children,
    size_t k,
    float* res_vals /*子节点距离*/,
    size_t* res_idx /*子节点的idx*/) {    
    using NodeHeapForL2 = faiss::CMax<float, size_t>;
#pragma omp parallel for if (nx > 100)
    for (int64_t i = 0; i < nx; i++) {
        const float* x_ = x + i * d;
        float* __restrict simi = res_vals + i * k;
        size_t* __restrict idxi = res_idx + i * k;

        faiss::heap_heapify<NodeHeapForL2>(k, simi, idxi);
    
        for (size_t j = 0; j < n_children; j++) {
            IVFNode* child = children[j];
            const float* center = child->center_point;    
            float dist = faiss::fvec_L2sqr(x_, center, d);
            if (dist < simi[0]) {
                faiss::heap_replace_top<NodeHeapForL2>(k, simi, idxi, dist, j); 
            }
        }

        faiss::heap_reorder<NodeHeapForL2>(k, simi, idxi);
    }
}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::search(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::IVFSearchParameters *params,
                                   faiss::IndexIVFStats *stats) const 
{
    if (!root) {
        std::cerr << "[IndexHierarchyIVFFlat::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;
    // const float search_ratio = 0.5;
    // const float search_ratio = params ? params->search_ratio : this->search_ratio;
    // const size_t max_codes = params ? params->max_codes : this->max_codes;
    // const faiss::IDSelector* sel = params ? params->sel : nullptr;
    // if (stats) stats->reset();

    faiss::idx_t actual_scan_nonleaf = 0;
    faiss::idx_t actual_scan_leaf = 0;
    faiss::idx_t actual_scanobj = 0;

    // === 查询级并行 ===
#pragma omp parallel for reduction(+ : actual_scan_nonleaf, actual_scan_leaf, actual_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t actual_scan_nonleaf_i = 0, actual_scan_leaf_i = 0, actual_scanobj_i = 0;
        
        utils::MinDistanceHeap stack;
        stack.emplace(0.0f, root.get());

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty() ) {
            vlsm::utils::DistanceNode cur_node = stack.top();
            stack.pop();

            if (!cur_node.second) continue;

            if (cur_node.second->isLeaf()) {
                visited_leaf_nodes++;
                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node.second);
                const size_t n_vecs = leaf->n_sub_element;
                float coarse_d2 = cur_node.first;
                float coarse_d2_sqrt = std::sqrt(coarse_d2);
                float lambda = get_lambda_by_par(cur_node.second, coarse_d2);
                float lower_lb = coarse_d2 * (1.0f - lambda * lambda);
                if(lower_lb > simi[0]) continue;

                actual_scan_leaf_i++;

                // std::cout << "Leaf node (" << leaf->node_id  << "," << cur_node.first << ") "
                //     << " n_vecs=" << n_vecs << "\n";
                
                const faiss::idx_t*  ids      = leaf->ids;
                const float*         dist_tab = leaf->distToCenter;
                const float*         codes    = leaf->codes;

                /* ---------- 得到 lb <= cur_maxDist 的数据下标 ---------- */
                const float center_b = lambda * coarse_d2_sqrt;
                int center_b_idx  = center_b <= dist_tab[0] ? 
                                            0 : std::upper_bound(dist_tab, 
                                                                dist_tab + n_vecs, 
                                                                center_b) - dist_tab;

                int lb_b_idx = 0;
                int ub_b_idx = n_vecs;
                if(idxi[0] != -1) {
                    const float D = simi[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    const float lb_b = center_b - D_sqrt;
                    const float ub_b = center_b + D_sqrt;

                    lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                                lb_b) - dist_tab;
                    ub_b_idx = ub_b >= dist_tab[n_vecs-1] ? n_vecs : 
                                                                std::upper_bound(dist_tab + center_b_idx, 
                                                                dist_tab + n_vecs,
                                                                ub_b) - dist_tab;         
                }
                    
                size_t vecn_num = (ub_b_idx - lb_b_idx);
                actual_scanobj_i += vecn_num;
                
                for(size_t j = lb_b_idx; j < ub_b_idx; j++){
                    faiss::idx_t id = ids[j];
                    // if(g_dbg_ids.count(id))
                    //     std::cout << "[DEBUG] find gt="<< id << " in leaf node" << leaf->node_id << "\n";
                    const float* vec = codes + j * dim;
                    float dist = faiss::fvec_L2sqr(query, vec, dim);
                    if (dist < simi[0]) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), dist, id); 
                    }
                } 
            } else {
                // === 非叶节点：找到最近的前 search_ratio 个最近子节点入栈 ===
                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node.second);
                if (nonleaf->node_id != -1){
                    float coarse_d2 = cur_node.first;
                    float lambda = get_lambda_by_par(cur_node.second, coarse_d2);
                    float lower_lb = coarse_d2 * (1.0f - lambda * lambda);
                    if(lower_lb > simi[0]) continue;
                }

                actual_scan_nonleaf_i++;

                std::vector<IVFNode*> children = nonleaf->children;
                size_t n_children = nonleaf->n_sub_element;
                size_t keep = search_ratio * n_children;
                // size_t keep = 10; 
                if(children[0]->isLeaf())
                    keep = n_children; // 到达倒数第二层，则全扫描叶节点

                // std::cout << "------Non-leaf node (" << nonleaf->node_id  << "," << cur_node.first << ") "
                //           << " n_children=" << n_children << " keep=" << keep << "------" << "\n";
                
                // if(!children[0]->isLeaf())
                //     actual_scanlist_i += keep;

                // 取最近的一批 child
                std::vector<float>  child_dists(keep, HUGE_VALF);
                std::vector<size_t> child_idxs(keep, -1);

                knn_node_L2sqr(query, 1, d, children, n_children, keep, child_dists.data(), child_idxs.data());

                for (size_t i = 0; i < keep; ++i) {
                    IVFNode* child = children[child_idxs[i]];
                    stack.emplace(child_dists[i], child);
                }

            }
        }

        /* 写回结果 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + qi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + qi * k, idxi.data(), k * sizeof(faiss::idx_t));

        actual_scan_nonleaf += actual_scan_nonleaf_i;
        actual_scan_leaf    += actual_scan_leaf_i;
        actual_scanobj      += actual_scanobj_i;
        
    }

    if (stats) {
        stats->nq           += n;
        stats->nlist        += actual_scan_nonleaf + actual_scan_leaf;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->actual_scan_nonleaf += actual_scan_nonleaf;
        my_st->actual_scan_leaf    += actual_scan_leaf;  
    }

}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::search_batch(faiss::idx_t n,
                                        const float* x,
                                        faiss::idx_t k,
                                        float* distances,
                                        faiss::idx_t* labels,
                                        const faiss::IVFSearchParameters *params,
                                        faiss::IndexIVFStats *stats,
                                        int kgt,
                                        int32_t* gts) const 
{
    if (!root) {
        std::cerr << "[IndexHierarchyIVFFlat::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;
    // const float search_ratio = 0.5;
    // const float search_ratio = params ? params->search_ratio : this->search_ratio;
    // const size_t max_codes = params ? params->max_codes : this->max_codes;
    // const faiss::IDSelector* sel = params ? params->sel : nullptr;
    // if (stats) stats->reset();

    faiss::idx_t actual_scanlist = 0;
    faiss::idx_t actual_scanobj = 0;

    float leaf_avg_loc = 0.0f;
    int leaf_max_loc = 0;
    float nonleaf_avg_loc = 0.0f;
    int nonleaf_max_loc = 0;
    
    std::unordered_map<IVFLeafNode*, IVFNonLeafNode*> ancestorMap; 

    // === 查询级并行 ===
// #pragma omp parallel for reduction(+ : actual_scanlist, actual_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {

        std::unordered_set<int32_t> g_dbg_ids;
        for(faiss::idx_t i = 0; i < k; i++){
            faiss::idx_t temp = gts[qi * kgt + i];
            g_dbg_ids.insert(static_cast<int32_t>(temp));
        }

        std::vector<int> nonleaf_locs;
        std::vector<int> leaf_locs;
        std::unordered_map<IVFLeafNode*, int> leafMap;
        std::unordered_map<IVFNonLeafNode*, int> nonleafMap;

        const float* query = x + qi * dim;

        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t actual_scanlist_i = 0, actual_scanobj_i = 0;
        
        std::queue<utils::DistanceNonLeafNode> nonleaf_queue;
        nonleaf_queue.emplace(0.0f, root.get());

        utils::MinDistanceHeap leaf_queue;
        
        while(!nonleaf_queue.empty()){
            utils::DistanceNonLeafNode cur_node = nonleaf_queue.front();
            nonleaf_queue.pop();

            if (!cur_node.second) continue;

            IVFNonLeafNode* nonleaf = cur_node.second;
            std::vector<IVFNode*> children = nonleaf->children;
            size_t n_children = nonleaf->n_sub_element;
            size_t keep = search_ratio * n_children;
            // size_t keep = 10;
            
            actual_scanlist_i += keep;

            // std::cout << "[DEBUG] non-leaf node (" << nonleaf->node_id  << "," << cur_node.first << ") "
            //               << " n_children=" << n_children << " keep=" << keep << "\n";

            std::vector<float>  child_dists(keep, HUGE_VALF);
            std::vector<size_t> child_idxs(keep, -1);
            knn_node_L2sqr(query, 1, d, children, n_children, keep, child_dists.data(), child_idxs.data());

            for (size_t i = 0; i < keep; ++i) {
                IVFNode* child = children[child_idxs[i]];
                if(child->isLeaf()){
                    IVFLeafNode* leaf_child = static_cast<IVFLeafNode*>(child);
                    leaf_queue.emplace(child_dists[i], leaf_child);
                    leafMap[leaf_child] = i;
                    ancestorMap[leaf_child] = nonleaf;
                } else {
                    IVFNonLeafNode* nonleaf_child = static_cast<IVFNonLeafNode*>(child);
                    nonleaf_queue.push(std::make_pair(child_dists[i], nonleaf_child));
                    nonleafMap[nonleaf_child] = i;
                }
            }
        }

        while (!leaf_queue.empty()) {
            utils::DistanceNode cur_node = leaf_queue.top();
            leaf_queue.pop();

            if (!cur_node.second) continue;

            float coarse_d2 = cur_node.first;
            float coarse_d2_sqrt = std::sqrt(cur_node.first);
            float lambda = get_lambda_by_par(cur_node.second, coarse_d2);
            float lower_lb = coarse_d2 * (1.0f - lambda);
            // if(lower_lb > simi[0]) continue;
               
            const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node.second);
            const size_t n_vecs = leaf->n_sub_element;
           
            // std::cout << "Leaf node (" << leaf->node_id  << "," << cur_node.first << ") "
            //     << " n_vecs=" << n_vecs << "\n";
            
            const faiss::idx_t*  ids      = leaf->ids;
            const float*         dist_tab = leaf->distToCenter;
            const float*         codes    = leaf->codes;

            /* ---------- 得到 lb <= cur_maxDist 的数据下标 ---------- */
            const float center_b = lambda * coarse_d2_sqrt;
            int center_b_idx  = center_b <= dist_tab[0] ? 
                                        0 : std::upper_bound(dist_tab, 
                                                            dist_tab + n_vecs, 
                                                            center_b) - dist_tab;

            int lb_b_idx = 0;
            int ub_b_idx = n_vecs;
            if(idxi[0] != -1) {
                const float D = simi[0] - lower_lb;
                if(D <= 0.f) continue;
                const float D_sqrt = std::sqrt(D);
                const float lb_b = center_b - D_sqrt;
                const float ub_b = center_b + D_sqrt;

                lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                            lb_b) - dist_tab;
                ub_b_idx = ub_b >= dist_tab[n_vecs-1] ? n_vecs : 
                                                            std::upper_bound(dist_tab + center_b_idx, 
                                                            dist_tab + n_vecs,
                                                            ub_b) - dist_tab;         
            }
                
            size_t vecn_num = (ub_b_idx - lb_b_idx);
            actual_scanobj_i += vecn_num;
            
            for(size_t j = lb_b_idx; j < ub_b_idx; j++){
                faiss::idx_t id = ids[j];
                if(g_dbg_ids.count(id)){
                    // std::cout << "[DEBUG] find gt="<< id << " in leaf node" << leaf->node_id << "\n";
                    nonleaf_locs.push_back(nonleafMap[ancestorMap[const_cast<IVFLeafNode*>(leaf)]]);
                    leaf_locs.push_back(leafMap[const_cast<IVFLeafNode*>(leaf)]);
                }
                const float* vec = codes + j * dim;
                float dist = faiss::fvec_L2sqr(query, vec, dim);
                if (dist < simi[0]) {
                    faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), dist, id); 
                }
            } 
            
        }
        /* 写回结果 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + qi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + qi * k, idxi.data(), k * sizeof(faiss::idx_t));

        actual_scanlist += actual_scanlist_i;
        actual_scanobj += actual_scanobj_i;

        std::cout << "[DEBUG] Query " << qi << ":\n";
        std::cout << "nonleaf: " << "\n";
        for(const auto loc : nonleaf_locs){
            std::cout << loc << " ";
        }
        std::cout << "\n";
        std::cout << "leaf: " << "\n";
        for(const auto loc : leaf_locs){
            std::cout << loc << " ";
        }
        std::cout << "\n";

        
        leaf_max_loc = std::max(leaf_max_loc, *std::max_element(leaf_locs.begin(), leaf_locs.end()));
        leaf_avg_loc += static_cast<float>(std::accumulate(leaf_locs.begin(), leaf_locs.end(), 0)) / leaf_locs.size();
        nonleaf_max_loc = std::max(nonleaf_max_loc, *std::max_element(nonleaf_locs.begin(), nonleaf_locs.end()));
        nonleaf_avg_loc += static_cast<float>(std::accumulate(nonleaf_locs.begin(), nonleaf_locs.end(), 0)) / nonleaf_locs.size();

    }
    
    std::cout << "[DEBUG] NonLeaf: max_loc=" << nonleaf_max_loc << ", avg_loc=" << (nonleaf_avg_loc / n) << "\n";
    std::cout << "[DEBUG] Leaf: max_loc=" << leaf_max_loc << ", avg_loc=" << (leaf_avg_loc / n) << "\n";


    if (stats) {
        stats->nq           += n;
        stats->nlist        += actual_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;
    }

}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::search_statistics(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::IVFSearchParameters *params,
                                   faiss::IndexIVFStats *stats) const 
{
    if (!root) {
        std::cerr << "[IndexHierarchyIVFFlat::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;

    // const size_t search_ratio = params ? params->search_ratio : this->search_ratio;
    // const size_t max_codes = params ? params->max_codes : this->max_codes;
    // const faiss::IDSelector* sel = params ? params->sel : nullptr;

    if (stats) stats->reset();

    faiss::idx_t total_scan_nonleaf = 0;
    faiss::idx_t total_scan_leaf = 0;
    faiss::idx_t total_scanobj = 0;

    // === 查询级并行 ===
#pragma omp parallel for reduction(+ : total_scan_nonleaf, total_scan_leaf, total_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());


        size_t total_scan_nonleaf_i = 0, total_scan_leaf_i = 0, total_scanobj_i = 0;
        
        utils::MinDistanceHeap stack;
        stack.emplace(0.0f, root.get());

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty() ) {
            vlsm::utils::DistanceNode cur_node = stack.top();
            stack.pop();

            if (!cur_node.second) continue;

            if (cur_node.second->isLeaf()) {
                visited_leaf_nodes++;
                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node.second);
                const size_t n_vecs = leaf->n_sub_element;

                total_scan_leaf_i++;
                
                const faiss::idx_t*  ids      = leaf->ids;
                const float*         dist_tab = leaf->distToCenter;
                const float*         codes    = leaf->codes;

                total_scanobj_i += n_vecs;
                
                for(size_t j = 0; j < n_vecs; j++){
                    faiss::idx_t id = ids[j];
                    const float* vec = codes + j * dim;
                    float dist = faiss::fvec_L2sqr(query, vec, dim);
                    if (dist < simi[0]) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), dist, id); 
                    }
                } 
            } else {
                // === 非叶节点：找到最近的前 search_ratio 个最近子节点入栈 ===
                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node.second);

                total_scan_nonleaf_i++;

                std::vector<IVFNode*> children = nonleaf->children;
                size_t n_children = nonleaf->n_sub_element;
                size_t keep = search_ratio * n_children;
                // size_t keep = 10; 
                if(children[0]->isLeaf())
                    keep = n_children; // 到达倒数第二层，则全扫描叶节点

                // 取最近的一批 child
                std::vector<float>  child_dists(keep, HUGE_VALF);
                std::vector<size_t> child_idxs(keep, -1);

                knn_node_L2sqr(query, 1, d, children, n_children, keep, child_dists.data(), child_idxs.data());

                for (size_t i = 0; i < keep; ++i) {
                    IVFNode* child = children[child_idxs[i]];
                    stack.emplace(child_dists[i], child);
                }

            }
        }

        /* 写回结果 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + qi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + qi * k, idxi.data(), k * sizeof(faiss::idx_t));

        total_scan_nonleaf += total_scan_nonleaf_i;
        total_scan_leaf += total_scan_leaf_i;
        total_scanobj += total_scanobj_i;
        
    }

    if (stats) {
        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scan_nonleaf += total_scan_nonleaf;
        my_st->total_scan_leaf    += total_scan_leaf;  
        my_st->total_scanobj  += total_scanobj;
    }

}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::save_index(const std::string& bin_path) const {
    /* TODO:
     * 把整棵树序列化到文件
     * 推荐直接用 faiss::IOWriter / faiss::write_index 风格
     */
}

/* --------------------------------------------------- */
std::unique_ptr<IndexIVFFlatSorted>
IndexHierarchyIVFFlat::load_index(const std::string& bin_path,
                                  const float* xb,
                                  faiss::idx_t nb_,
                                  std::unique_ptr<faiss::IndexFlat>& quantizer_out) {
    /* TODO:
     * 从 bin_path 反序列化，恢复出叶子节点的 ids/codes
     * 返回一个 IndexIVFFlatSorted 对象供外部使用
     */
    return nullptr; // 占位
}

// === 辅助函数：打印向量前几个元素 ===
static std::string vec_preview(const float* v, int d, size_t max_elems = 5) {
    std::ostringstream oss;
    oss << "[";
    size_t n = std::min((int)max_elems, d);
    for (size_t i = 0; i < n; ++i) {
        if (i) oss << ", ";
        oss << std::fixed << std::setprecision(3) << v[i];
    }
    if (d > n) oss << ", ...";
    oss << "]";
    return oss.str();
}

// === 递归打印函数 ===
static void print_node_recursive(
    int d,
    const IVFNode* node,
    const std::string& prefix,
    bool is_last,
    std::set<const IVFNode*>& visited,
    int depth = 0,
    int max_depth = 256)
{
    if (!node) {
        std::cout << prefix << (is_last ? "└─ [null node]\n" : "├─ [null node]\n");
        return;
    }

    // 防止循环引用
    if (visited.count(node)) {
        std::cout << prefix << (is_last ? "└─ " : "├─ ")
                  << "[Cycle detected: node_id=" << node->node_id << "]\n";
        return;
    }
    visited.insert(node);

    // 超深度限制
    if (depth > max_depth) {
        std::cout << prefix << (is_last ? "└─ " : "├─ ") << "[Max depth reached]\n";
        return;
    }

    if(node->node_id > 5)
        return;

    // 添加日志，记录当前节点信息
    // std::cout << "[DEBUG] Visiting node_id=" << node->node_id << ", depth=" << depth << "\n";

    std::ostringstream line;
    line << "id=" << node->node_id << " n_sub=" << node->n_sub_element;

    if (node->isLeaf()) {
        auto leaf = static_cast<const IVFLeafNode*>(node);
        line << " (Leaf)"
             << " ids=" << (leaf->ids ? leaf->ids[0] : -1) << ", ..."
             << " minDist=" << std::fixed << std::setprecision(3) << leaf->minDist
             << " step=" << std::fixed << std::setprecision(3) << leaf->step
             << " lambda=";
        if (leaf->lambdas) {
            line << std::fixed << std::setprecision(3) << (*leaf->lambdas)[0] << ", " << (*leaf->lambdas)[1] << ", ...";
        } else {
            line << "[empty]";
        }
    } else {
        auto nonleaf = static_cast<const IVFNonLeafNode*>(node);
        line << " (NonLeaf)"
             << " minDist=" << std::fixed << std::setprecision(3) << nonleaf->minDist
             << " step=" << std::fixed << std::setprecision(3) << nonleaf->step
             << " lambda=";
        if (!nonleaf->lambdas.empty()) {
            line << std::fixed << std::setprecision(3) << nonleaf->lambdas[0] << ", " << nonleaf->lambdas[1] << ", ...";
        } else {
            line << "[empty]";
        }
    }

    std::cout << prefix << (is_last ? "└─ " : "├─ ") << line.str() << "\n";

    // 若是非叶节点，继续递归打印子节点
    if (!node->isLeaf()) {
        auto nonleaf = static_cast<const IVFNonLeafNode*>(node);
        for (size_t i = 0; i < nonleaf->children.size(); ++i) {
            const IVFNode* child = nonleaf->children[i];
            bool child_is_last = (i + 1 == nonleaf->children.size());
            std::string new_prefix = prefix + (is_last ? "   " : "│  ");

            // 添加日志，记录子节点信息
            // std::cout << "[DEBUG] Traversing child index=" << i << " of parent node_id=" << node->node_id << "\n";

            print_node_recursive(d, child, new_prefix, child_is_last, visited, depth + 1, max_depth);
        }
    }
}

// === 对外接口 ===
void IndexHierarchyIVFFlat::printStructure() const {
    if (!root) {
        std::cout << "[IndexHierarchyIVFFlat] No root node.\n";
        return;
    }
    std::cout << "[IndexHierarchyIVFFlat] Hierarchical IVF Structure\n";
    std::set<const IVFNode*> visited;
    print_node_recursive(d, root.get(), "", true, visited);
}

} // namespace vlsm
