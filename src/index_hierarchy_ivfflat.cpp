#include "index_hierarchy_ivfflat.h"
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <cstdio>
#include <stdexcept>
#include <omp.h>

namespace vlsm {

/* =================================================== */
/* ---------------- IndexHierarchyIVFFlat -------------- */
/* =================================================== */

IndexHierarchyIVFFlat::IndexHierarchyIVFFlat(size_t d, size_t height,
                                             faiss::MetricType metric)
    : Index(d, metric), 
      d(d);
      height(height),
      total_vectors(0),
      faiss_metric_(metric) {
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

static float get_nonleaf_lambda(vlsm::IVFNonLeafNode* node,
                                faiss::idx_t nq,
                                const float* q) {
    if (!node) return -2.0f;
    if (node->center_point.empty()) return -2.0f;

    // 采样参数（可调）
    int m = 10;   // 随机选择的叶子数
    int k = 100;  // 每叶子采样向量数

    // 收集叶子节点
    std::vector<vlsm::IVFLeafNode*> leaves;
    collect_leaves(node, leaves);
    if (leaves.empty()) return -2.0f;
    if (m > static_cast<int>(leaves.size())) m = static_cast<int>(leaves.size());

    const float* c = node->center_point.data(); // 当前非叶中心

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
            const float* v = codes + vidx * d;

            for (faiss::idx_t qi = 0; qi < nq; ++qi) {
                const float* q_ptr = q + static_cast<size_t>(qi) * d;
                float cosv = cos_theta(c, q_ptr, v, d);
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

    size_t global_id = 0;
    size_t offset = 0;
    for (size_t i = 0; i < n_ivf; ++i) {
        const auto ivf = ivfs[i];
        const float* centers = ivf->quantizer->get_xb();
        std::memcpy(centerBuffer.data() + offset, centers, ivf->nlist * dim * sizeof(float));

        for (size_t j = 0; j < ivf->nlist; ++j, ++global_id)
            center_locs[global_id] = {static_cast<uint32_t>(i), static_cast<uint32_t>(j)};

        offset += ivf->nlist * dim;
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
        std::memcpy(center.data(), index.quantizer->get_xb() + static_cast<size_t>(list_no) * dim, dim * sizeof(float));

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
            const float* sublist_center = src_ivf->quantizer->get_xb() + list_idx * dim;
            const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(list_idx);
            const float* src_codes = src_ivf->invlists->get_codes(list_idx);
            const float* src_lambdas = src_ivf->lambdas[list_idx];
            const float* src_dists = src_ivf->dists_[list_idx];

            auto* leafNode = new vlsm::IVFLeafNode(sub_idx, sub_list_size, 
                                                   src_ids, src_codes, src_lambdas,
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

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::search(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::IVFSearchParameters* params,
                                   faiss::IndexIVFStats* stats) const {
    /* TODO:
     * 1. 参数校验
     * 2. 递归从 root 开始搜树
     * 3. 最终把结果整理成 faiss 格式 (n×k)
     */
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

void IndexHierarchyIVFFlat::printStructure() const {
    std::cout << "IndexHierarchyIVFFlat 层次结构:\n";
    for (size_t i = 0; i < root->children.size(); ++i) {
        std::cout << "  ├─ 子索引[" << i << "]: nlist=" << root->children[i]->nlist
                  << ", ntotal=" << root->children[i]->ntotal << "\n";
}


IVFNode::~IVFNode() = default;

} // namespace vlsm
