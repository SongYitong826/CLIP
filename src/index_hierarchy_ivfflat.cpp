#include "index_hierarchy_ivfflat.h"
#include <faiss/index_io.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <cstdio>
#include <stdexcept>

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

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::buildIndex(std::vector<IndexIVFFlatSorted> ivfs) {
    /* TODO:
     * 1. 检查 ivfs 非空
     * 2. 自底向上递归建树，构造 root，这个二层的树是根据对ivfs中聚类中心再距离构建的，IndexIVFFlatSorted继承的IndexIVFFlat，
     ivf->quantizer->get_xb()可以获得聚类中心
     * 3. 统计 total_vectors
     */

     /**************** 1. 参数检查 ****************/
    if (ivfs.empty()) {
        throw std::invalid_argument("[buildIndex] ivfs is empty!");
    }
    const size_t n_ivf = ivfs.size();

    /**************** 2. 收集所有聚类中心 ****************/
    size_t ntotal_centers = 0;
    for (const auto& ivf : ivfs) {
        ntotal_centers += ivf.nlist;
    }
    std::vector<float> centerBuffer(d * ntotal_centers);
    size_t offset = 0;
    for (const auto& ivf : ivfs) {
        const float* centers = ivf.quantizer->get_xb(); // (ivf.nlist * d)
        std::memcpy(centerBuffer.data() + offset,
                    centers,
                    ivf.nlist * d * sizeof(float));
        offset += ivf.nlist * d;
    }

    /**************** 3. 对中心再做一次聚类 ****************/
    size_t nlist = std::sqrt(ntotal_centers);
    faiss::IndexFlatL2 quantizer(d);          // 距离类型与原来保持一致
    std::unique_ptr<IndexIVFFlatSorted> index = std::make_unique<IndexIVFFlatSorted>(quantizer.get(), d, nlist);
    index->train(ntotal_centers, centerBuffer.data());
    index->add(ntotal_centers, centerBuffer.data());
    

    /**************** 4. 构建大簇 → 子索引 映射 ****************/
    std::vector<std::vector<size_t>> big2small(n_subIVF); // big2small[i] = 属于大簇 i 的 ivf 下标
    size_t center_idx = 0;
    for (size_t i = 0; i < n_ivf; ++i) {
        const size_t ncent = ivfs[i].nlist;
        for (size_t j = 0; j < ncent; ++j, ++center_idx) {
            const faiss::idx_t big_id = assign[center_idx];
            big2small[big_id].push_back(i);
        }
    }

    /**************** 5. 构造第二层节点（大簇节点） ****************/
    std::vector<std::unique_ptr<IVFNode>> secondLayer;
    secondLayer.reserve(n_subIVF);
    for (size_t big = 0; big < n_subIVF; ++big) {
        const auto& member = big2small[big];
        if (member.empty()) continue;          // 可能出现空簇

        // 计算这个大簇的几何中心（简单平均）
        std::vector<float> bigCenter(d, 0.0f);
        size_t cnt = 0;
        for (size_t ivf_id : member) {
            const float* c = ivfs[ivf_id].quantizer->get_xb();
            for (size_t j = 0; j < ivfs[ivf_id].nlist; ++j) {
                for (size_t dd = 0; dd < d; ++dd) {
                    bigCenter[dd] += c[j * d + dd];
                }
                ++cnt;
            }
        }
        const float inv = 1.0f / cnt;
        for (float& v : bigCenter) v *= inv;

        // 新建非叶节点
        auto nonLeaf = std::make_unique<IVFNonLeafNode>(
                            /*cluster_id=*/big,
                            /*n_sub_cluster=*/member.size(),
                            /*center_point=*/nullptr); // 中心数据浅拷贝，下面赋值
        nonLeaf->center_point = new float[d];           // 深拷贝一份大中心
        std::memcpy(nonLeaf->center_point, bigCenter.data(), d * sizeof(float));

        // 挂叶子
        nonLeaf->children.reserve(member.size());
        for (size_t ivf_id : member) {
            auto* leaf = new IVFLeafNode(
                            /*cluster_id=*/ivf_id,
                            /*n_sub_cluster=*/ivfs[ivf_id].nlist,
                            /*center_point=*/nullptr, // 叶子中心用不到可空
                            /*lambda=*/-2.0f,
                            /*distToCenter=*/{},
                            /*ids=*/nullptr,          // 如后续需要可把 ivf 的 id/code 挂进来
                            /*codes=*/nullptr);
            nonLeaf->children.push_back(leaf);
        }
        secondLayer.emplace_back(std::move(nonLeaf));
    }

    /**************** 6. 构造根节点 ****************/
    if (secondLayer.empty()) {
        throw std::runtime_error("[buildIndex] no valid cluster generated!");
    }
    auto rootNode = std::make_unique<IVFNonLeafNode>(
                        /*cluster_id=*/0,
                        /*n_sub_cluster=*/secondLayer.size(),
                        /*center_point=*/nullptr); // 根中心可不给
    rootNode->children.reserve(secondLayer.size());
    for (auto& node : secondLayer) {
        rootNode->children.push_back(node.release());
    }
    this->root = std::move(rootNode);

    /**************** 7. 统计总向量数 ****************/
    this->total_vectors = 0;
    for (const auto& ivf : ivfs) {
        this->total_vectors += ivf.ntotal;
    }
    

}

/* --------------------------------------------------- */
void IndexHierarchyIVFFlat::mergeIndex(size_t n_subIVF,
                                       std::vector<IndexHierarchyIVFFlat> ivfs) {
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

IVFNode::~IVFNode() = default;

} // namespace vlsm
