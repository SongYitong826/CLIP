#include "index_hierarchy_ivfflat.h"
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <cstdio>
#include <stdexcept>
#include <omp.h>
#include <random>
#include <iomanip>
#include <set>
#include <iostream>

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
      total_vectors(0),
      faiss_metric_(metric) {
}

void IndexHierarchyIVFFlat::reset() {
    ivf_indexes.clear();
    root.reset();
    total_vectors = 0;
    height = 0;
    d = 0;
}

inline float cos_theta(const float* c,
    const float* q,
    const float* v,
    int d){

    std::vector<float> cq(d), cv(d);
    faiss::fvec_sub(d, q, c, cq.data());
    faiss::fvec_sub(d, v, c, cv.data());

    float norm_cq = faiss::fvec_norm_L2sqr(cq.data(), d);
    float norm_cv = faiss::fvec_norm_L2sqr(cv.data(), d);
    if (norm_cq == 0.f || norm_cv == 0.f) return 1.f;
    return faiss::fvec_inner_product(cq.data(), cv.data(), d) / std::sqrt(norm_cq * norm_cv);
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

float IndexHierarchyIVFFlat::get_nonleaf_lambda(vlsm::IVFNonLeafNode* node,
                                faiss::idx_t nq,
                                const float* q) {
    if (!node) return -2.0f;
    if (node->center_point.empty()) return -2.0f;

    // 采样参数（可调）
    int m = 30;   // 随机选择的叶子数
    int k = 100;  // 每叶子采样向量数

    // 收集叶子节点
    std::vector<vlsm::IVFLeafNode*> leaves;
    collect_leaves(node, leaves);
    if (leaves.empty()) return -2.0f;
    if (m > static_cast<int>(leaves.size())) m = static_cast<int>(leaves.size());

    const float* c = node->center_point.data(); // 当前非叶中心
    const int dim = this->d;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> leaf_dist(0, leaves.size() - 1);

    float global_max_cos = -2.0f;

    for (int mi = 0; mi < m; ++mi) {
        vlsm::IVFLeafNode* leaf = leaves[leaf_dist(gen)];
        if (!leaf || !leaf->codes) continue;

        const size_t list_size = leaf->n_sub_element;
        if (list_size == 0) continue;

        int kk = std::min(k, static_cast<int>(list_size));
        std::uniform_int_distribution<size_t> vec_dist(0, list_size - 1);

        const float* codes = leaf->codes;
        for (int ki = 0; ki < kk; ++ki) {
            size_t vidx = vec_dist(gen);
            const float* v = codes + vidx * dim;

            for (faiss::idx_t qi = 0; qi < nq; ++qi) {
                const float* q_ptr = q + static_cast<size_t>(qi) * dim;
                float cosv = cos_theta(c, q_ptr, v, dim);
                if (cosv > global_max_cos)
                    global_max_cos = cosv;
            }
        }
    }

    return global_max_cos;
}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::buildIndex(std::vector<IndexIVFFlatSorted*> ivfs,
                                       faiss::idx_t nq,
                                       const float* q)
{
    if (ivfs.empty()) {
        throw std::invalid_argument("[buildIndex] ivfs is empty!");
    }
    const size_t n_ivf = ivfs.size();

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
    if (nlist < 1) 
        nlist = 1;

    faiss::IndexFlatL2 quantizer(dim);
    IndexIVFFlatSorted index(&quantizer, dim, nlist);
    index.train(ntotal_centers, centerBuffer.data());
    index.add(ntotal_centers, centerBuffer.data());

    /**************** 3. 构造根节点 ****************/
    auto* rootNode = new vlsm::IVFRootNode(nlist);
    this->root.reset(rootNode);

    /**************** 4. 构造第二层大簇节点 ****************/
#pragma omp parallel for schedule(dynamic)
    for (int64_t list_no = 0; list_no < static_cast<int64_t>(nlist); ++list_no) {
        const size_t list_size = index.invlists->list_size(static_cast<size_t>(list_no));

        // 深拷贝中心点和dist_tab
        std::vector<float> center(dim);
        auto* quantizer = dynamic_cast<faiss::IndexFlat*>(index.quantizer);
        const float* centers = reinterpret_cast<const float*>(quantizer->get_xb());
        std::memcpy(center.data(), centers + static_cast<size_t>(list_no) * dim, dim * sizeof(float));

        std::vector<float> dist_tab(list_size); 
        std::memcpy(dist_tab.data(), index.dists_[list_no].data(), list_size * sizeof(float));
        auto* bigNode = new vlsm::IVFNonLeafNode(static_cast<int>(list_no), list_size, std::move(center), std::move(dist_tab));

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
            const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(list_idx));
            float src_lambda = src_ivf->lambdas[list_idx];
            const float* src_dists = src_ivf->dists_[list_idx].data();

            auto* leafNode = new vlsm::IVFLeafNode(sub_idx, sub_list_size, 
                                                   src_ids, src_codes, src_lambda,
                                                   sublist_center, src_dists);

            // 按照 sub_idx 的顺序放到 children 中
            bigNode->children[sub_idx] = leafNode;
        }

        // 写回 root（线程安全）
        #pragma omp critical
        {
            rootNode->children[static_cast<size_t>(list_no)] = bigNode;
        }
    } // end parallel for

    /**************** 5. 计算每个非叶节点的 lambda ****************/
#pragma omp parallel for schedule(dynamic)
    for (int64_t i = 0; i < static_cast<int64_t>(nlist); ++i) {
        if (!rootNode->children[static_cast<size_t>(i)]) continue;
        vlsm::IVFNonLeafNode* big = static_cast<vlsm::IVFNonLeafNode*>(rootNode->children[static_cast<size_t>(i)]);
        big->lambda = get_nonleaf_lambda(big, nq, q);
    }

    /**************** 6. 收尾 ****************/
    this->height = 3; // rootNode 是第 1 层
    this->ivf_indexes = ivfs;
    this->total_vectors = 0;
    for (const auto ivf : ivfs) 
        this->total_vectors += ivf->ntotal;

}


/* --------------------------------------------------- */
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
    float* res_vals,
    int64_t* res_idx) {
#pragma omp parallel for if (nx > 100)
    for (int64_t i = 0; i < nx; i++) {
        const float* x_ = x + i * d;
        float* __restrict simi = res_vals + i * k;
        int64_t* __restrict idxi = res_idx + i * k;
        faiss::maxheap_heapify(k, simi, idxi);
        for (size_t j = 0; j < n_children; j++) {
            IVFNode* child = children[j];
            const float* center = nullptr;
            if(child->isLeaf()){
                const IVFLeafNode* leaf = dynamic_cast<const IVFLeafNode*>(child);
                center = leaf->center_point_ptr;
            }else{
                const IVFNonLeafNode* nonleaf = dynamic_cast<const IVFNonLeafNode*>(child);
                center = nonleaf->center_point.data();
            }
            
            float dist = faiss::fvec_L2sqr(x_, center, d);
            if (dist < simi[0]) {
                faiss::maxheap_replace_top(k, simi, idxi, dist, j);
            }
        }
        faiss::maxheap_reorder(k, simi, idxi);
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
//     if (!root) {
//         std::cerr << "[IndexHierarchyIVFFlat::search] Error: root is null.\n";
//         return;
//     }

//     const size_t dim = this->d;
//     const float search_ratio = 0.3f;  // 每层保留前30%

//     // === 查询级并行 ===
// #pragma omp parallel for
//     for (faiss::idx_t qi = 0; qi < n; ++qi) {
//         const float* query = x + qi * dim;

//         using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
//         alignas(64) std::vector<float>       simi(k, HUGE_VALF);
//         alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
//         faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
        
//         utils::MinDistanceHeap stack;
//         stack.emplace(0.0f, root.get());

//         while (!stack.empty()) {
//             DistanceNode cur = stack.top();
//             stack.pop();

//             if (!cur.second) continue;

//             if (cur.second->isLeaf()) {
//                 // === 叶节点：暴力计算所有距离 ===
//                 const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur.second);
//                 const size_t n_vecs = leaf->n_sub_element;

//                 for (size_t i = 0; i < n_vecs; ++i) {
//                     faiss::idx_t id = leaf->ids[i];
//                     const float* vec = leaf->codes + i * dim;
//                     float dist = faiss::fvec_L2sqr(query, vec, d);
//                     if (dis < simi[0]) {
//                         maxheap_replace_top(k, simi, idxi, dis, j);
//                     }
                    
//                 }
//             } else {
//                 // === 非叶节点：按中心距离排序 ===
//                 const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur.second);

//                 std::vector<IVFNode*> children = nonleaf->children;
//                 size_t n_children = nonleaf->n_sub_element;
//                 size_t keep = search_ratio * n_children;

//                 // 取最近的一批 child
//                 alignas(64) std::vector<float>       child_dists(keep, HUGE_VALF);
//                 alignas(64) std::vector<faiss::idx_t> child_idxs(keep, -1);
//                 knn_node_L2sqr(query, 1, d, children, n_children, keep, child_dists, child_idxs);

//                 for (size_t i = 0; i < keep; ++i) {
//                     IVFNode* child = children[child_idxs[i]];
//                     stack.emplace(child_dists[i], child);
//                 }
//             }
//         }

//         // === 输出结果 ===
//         std::vector<Result> results;
//         while (!topk_heap.empty()) {
//             results.push_back(topk_heap.top());
//             topk_heap.pop();
//         }
//         std::reverse(results.begin(), results.end());

//         for (size_t i = 0; i < k; ++i) {
//             size_t out_idx = qi * k + i;
//             if (i < results.size()) {
//                 distances[out_idx] = results[i].first;
//                 labels[out_idx] = results[i].second;
//             } else {
//                 distances[out_idx] = std::numeric_limits<float>::max();
//                 labels[out_idx] = -1;
//             }
//         }
//     }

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
static std::string vec_preview(const std::vector<float>& v, size_t max_elems = 5) {
    if (v.empty()) return "[]";
    std::ostringstream oss;
    oss << "[";
    size_t n = std::min(max_elems, v.size());
    for (size_t i = 0; i < n; ++i) {
        if (i) oss << ", ";
        oss << std::fixed << std::setprecision(3) << v[i];
    }
    if (v.size() > n) oss << ", ...";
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

    if(node->isLeaf() && node->node_id > 5) return;

    std::ostringstream line;
    line << "id=" << node->node_id << " n_sub=" << node->n_sub_element;

    if (node->isLeaf()) {
        auto leaf = static_cast<const IVFLeafNode*>(node);
        line << " (Leaf)"
             << " ids=" << leaf->ids[0] << ", " << leaf->ids[1] << ", " << leaf->ids[2]
             << " codes=" << leaf->codes[0] << ", " << leaf->ids[d] << ", " << leaf->ids[2*d]
             << " lambda =" << static_cast<const float>(leaf->lambda);
    } else {
        auto nonleaf = static_cast<const IVFNonLeafNode*>(node);
        line << " (NonLeaf)"
             << " lambda =" << std::fixed << std::setprecision(3) << nonleaf->lambda;
        if (!nonleaf->center_point.empty()) {
            line << " center=" << vec_preview(nonleaf->center_point, 4);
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
