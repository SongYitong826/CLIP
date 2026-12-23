#include "index_hivf_clip.h"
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
#include <memory>
#include <immintrin.h>

namespace vlsm {

/* =================================================== */
/* ---------------- IndexHIVFCLIP -------------- */
/* =================================================== */

#ifdef __AVX512F__
#  pragma message("AVX512F macro is ON in index_hivf_clip.cpp")
#else
#  pragma message("AVX512F macro is OFF in index_hivf_clip.cpp")
#endif

#ifdef _OPENMP
#  pragma message("OpenMP is ON in index_hivf_clip.cpp")
#else
#  pragma message("OpenMP is OFF in index_hivf_clip.cpp")
#endif

constexpr size_t PREFETCH_STEP_LEAF = 4;
constexpr size_t PREFETCH_STEP_NONLEAF = 2; 
constexpr size_t BATCH_SIZE = 8; 

IndexHIVFCLIP::IndexHIVFCLIP(size_t d, faiss::MetricType metric)
    : d(d),
      height(0),
      ntotal(0),
      faiss_metric_(metric),
      nlist(0),
      sqid(){}


void IndexHIVFCLIP::reset() {
    sqid.clear();
    root.reset();
    nlist = 0;
    ntotal = 0;
    height = 0;
    d = 0;
}

/* ---------- Recursively collect all leaves ---------- */
static void collect_leaves(vlsm::IVFNode* node, std::vector<vlsm::IVFLeafNode*>& leaves) 
{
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


//**************** Calculate lambdas for non-leaf nodes (using data points contained in non-leaf nodes) ****************/
void IndexHIVFCLIP::compute_nonleaf_lambda_by_par( int nq, /*Length of query*/
                                                            const float* q, /*Query*/
                                                            int n_q, /*Number of random queries*/
                                                            int n_c, /*Number of random data points*/
                                                            int N_, /*Number of slices*/
                                                            float quantile)
{
    if (!root) {
        std::cout << "[IndexHIVFCLIP] No root node.\n";
        return;
    }
    int nlist = static_cast<int>(root->n_sub_element);
    if (ntotal == 0 || nlist == 0) {
        std::cout << "[IndexHIVFCLIP] ntotal/nlist is 0.\n";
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
            
            // Uniformly sample from these leaf nodes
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
                int valid_samples = 0; // Number of valid samples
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

        // Check if maxDist and minDist are valid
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

        /* ---------- Binning + Quantile ---------- */
        const int64_t M = collect_pairs.size();
        if (M == 0) { 
            // std::cerr << "[ERROR] No valid pairs for nonleaf node_id=" << nonleaf->node_id << "\n";
            continue;
        }
        std::fill(nonleaf->lambdas.begin(), nonleaf->lambdas.end(), -2.0f);

        std::vector<std::vector<float>> buf(N_);
        for (int64_t i = 0; i < M; ++i) {
            double pos = (collect_pairs[i].first - nonleaf->minDist) / nonleaf->step;
            int b = (int)pos;                // Bin index
            if (b >= N_) b = N_ - 1;
            buf[b].push_back(collect_pairs[i].second);
        }

        for (int b = 0; b < N_; ++b) {
            auto &v = buf[b];
            if (v.empty()) {                 // Bin is empty
                continue;
            }
            int64_t k = std::ceil(quantile * (v.size() - 1));
            std::nth_element(v.begin(), v.begin() + k, v.end());
            nonleaf->lambdas[b] = v[k];
        }

        // Handle empty bins
        if(std::abs(nonleaf->lambdas[0] + 2.0f) < 1e-6){
            nonleaf->lambdas[0] = std::abs(nonleaf->lambdas[1] + 2.0f) < 1e-6 ? 
                                    1.0f : nonleaf->lambdas[1]; 
        }
        if(std::abs(nonleaf->lambdas[N_-1] + 2.0f) < 1e-6){
            nonleaf->lambdas[N_-1] = std::abs(nonleaf->lambdas[N_-2] + 2.0f) < 1e-6 ? 
                                        1.0f : nonleaf->lambdas[N_-2]; 
        }
        for (int b = 1; b < N_-1; ++b) {
            auto &v = buf[b];
            if (v.empty()) {  
                int non_empty_idx = b-1;
                while(std::abs(nonleaf->lambdas[non_empty_idx] + 2.0f) < 1e-6){
                    non_empty_idx--;
                }
                nonleaf->lambdas[b] = nonleaf->lambdas[non_empty_idx];    
            }
        }

        // Resolve lambda=0
        float current_threshold = std::abs(nonleaf->lambdas[0]) < 1e-6 ? 1.0f : nonleaf->lambdas[0];
        for (int i = 0; i < N_; i++) {
            if(std::abs(nonleaf->lambdas[i]) < 1e-6)
                nonleaf->lambdas[i] = current_threshold;
            else
                current_threshold = nonleaf->lambdas[i];
        }

        // // Ensure lambdas are monotonically increasing
        // float current_threshold = nonleaf->lambdas[N_ - 1];
        //     for (int i = N_ - 2; i >= 0; --i) {
        //         if (nonleaf->lambdas[i] < current_threshold) 
        //             nonleaf->lambdas[i] = current_threshold;
        //         else 
        //             current_threshold = nonleaf->lambdas[i];
                
        // }

        // std::cout << "[DEBUG] Node id=" << nonleaf->node_id << " lambdas=";
        // for (int b = 0; b < std::min<int>(5, N_); ++b) {
        //     std::cout << nonleaf->lambdas[b] << ", ";
        // }
        // std::cout << "...\n";
    }
}


float IndexHIVFCLIP::get_lambda_by_par(IVFNode* node, float coarse_d2) const
{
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


// height = 2
void IndexHIVFCLIP::buildIndex(std::string index_dir, std::string ivf_path, size_t nlist,
                                        int n_x, const float* x, 
                                        int n_q, int n_c, int N, float quantile,
                                        int n_q_2, int n_c_2, int N_2, float quantile_2)
{
    size_t dim = this->d;
    this->nlist = nlist;
    
    /**************** 1. Re-cluster data ****************/

    // If an index with the same prefix is detected, load it directly
    const std::string ivf_prefix = utils::extract_index_prefix(ivf_path) + std::to_string(nlist);
    bool load = std::filesystem::exists(ivf_path);

    if (!load) {      
        std::optional<std::string> opt_existing = utils::find_index_by_prefix(index_dir, ivf_prefix);
        if (opt_existing) {                      // ---- Case A: Load old index ----
            const std::string& index_file = *opt_existing;
            std::cout << "Old index detected, loading: " << index_file << std::endl;
        
            src_ivf = vlsm::IndexIVFCLIP::load_index(index_file, x, n_x);
        
            std::cout << "Recalculating lambda ..." << std::endl;
            auto start = std::chrono::high_resolution_clock::now();
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            auto end = std::chrono::high_resolution_clock::now();
        
            std::cout << "lambda update complete!" << std::endl;
            // src_ivf->save_index(ivf_path); 
        }else{
            auto src_quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            src_ivf     = std::make_unique<vlsm::IndexIVFCLIP>(std::move(src_quantizer), d, nlist);
            std::cout << "Starting index training ..." << std::endl;
            src_ivf->train(n_x, x);
            std::cout << "Starting adding data ..." << std::endl;
            src_ivf->add(n_x, x);
            std::cout << "Starting lambda calculation ..." << std::endl;
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            std::cout << "Index construction complete, nlist=" << nlist << std::endl;
            // src_ivf->save_index(ivf_path);
        }

    } 
    else {  // ===== Existing: load from disk =====
        std::cout << "loading index from " << ivf_path << '\n';
        src_ivf = vlsm::IndexIVFCLIP::load_index(ivf_path, x, n_x);
    }

    /**************** 2. Re-cluster centroids ****************/
    const faiss::IndexFlat* src_quantizer = dynamic_cast<const faiss::IndexFlat*>(src_ivf->quantizer_holder.get());
    const void* raw_centers = src_quantizer->get_xb();
    const float* centers = reinterpret_cast<const float*>(raw_centers);

    size_t nlist2 = static_cast<size_t>(std::sqrt(nlist));
    auto quantizer2 = std::make_unique<faiss::IndexFlatL2>(dim);
    IndexIVFCLIP2 index2(std::move(quantizer2), dim, nlist2);
    index2.train(nlist, centers);
    index2.add(nlist, centers);
    index2.compute_lambda_by_par(n_x, x, n_q_2, n_c_2, N_2, quantile_2);

    /**************** 3. Construct root node ****************/
    auto* rootNode = new vlsm::IVFRootNode(nlist2, dim);
    this->root.reset(rootNode);

    /**************** 4. Construct second-layer large cluster nodes ****************/
    const float* big_centers = reinterpret_cast<const float*>(quantizer2->get_xb());

#pragma omp parallel for schedule(dynamic)
    for (int64_t list_no = 0; list_no < static_cast<int64_t>(nlist2); ++list_no) {
        const size_t list_size = index2.invlists->list_size(static_cast<size_t>(list_no));

        // Deep copy centroids, dist, and lambda
        std::vector<float> my_center(big_centers + list_no * dim, big_centers + (list_no + 1) * dim);
        auto* bigNode = new vlsm::IVFNonLeafNode(static_cast<int>(list_no), list_size, my_center.data(), N, d);
        
        const float* dist = index2.dists_[static_cast<size_t>(list_no)].data();
        std::memcpy(bigNode->distToCenter.data(), dist, list_size * sizeof(float));
        const float* lambdas = index2.lambdas[static_cast<size_t>(list_no)].data();
        std::memcpy(bigNode->lambdas.data(), lambdas, N * sizeof(float));
        bigNode->minDist = index2.minDist[static_cast<size_t>(list_no)];
        bigNode->step = index2.step[static_cast<size_t>(list_no)];
        bigNode->N = N;

        // Leaf nodes are shallow copies
        const faiss::idx_t* cluster_ids = index2.invlists->get_ids(static_cast<size_t>(list_no));
        for (size_t sub_idx = 0; sub_idx < list_size; ++sub_idx) {
            faiss::idx_t cluster_id = cluster_ids[sub_idx];

            size_t sub_list_size = src_ivf->invlists->list_size(cluster_id);
            const float* sublist_center = reinterpret_cast<const float*>(src_quantizer->get_xb()) + cluster_id * dim;
            const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(cluster_id);
            const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(cluster_id));
            const std::vector<float>* src_lambda = &(src_ivf->lambdas);
            const float* src_dists = src_ivf->dists_[cluster_id].data();

            auto* leafNode = new vlsm::IVFLeafNode(cluster_id, sub_list_size, sublist_center,
                                                   src_ids, src_codes, src_dists, src_lambda);
            
            leafNode->minDist = src_ivf->minDist;
            leafNode->step = src_ivf->step;
            leafNode->N = src_ivf->N;
            bigNode->children[sub_idx] = leafNode;
        }

        // Write back to root (thread-safe)
        #pragma omp critical
        {
            rootNode->children[static_cast<size_t>(list_no)] = bigNode;
        }
    } // end parallel for

    /**************** 6. Finalize ****************/
    height = 2; // rootNode is level 0
    ntotal = src_ivf->ntotal;
}


static std::vector<size_t> computeLevelList(size_t leafClusters, int height) {
    std::vector<size_t> lvl(height + 1);   // 0…height
    lvl[0] = 1;                            // root
    lvl[height] = leafClusters;            // leaf
    for (int h = height - 1; h >= 1; --h)
        lvl[h] = std::max<size_t>(1, static_cast<size_t>(std::sqrt(lvl[h + 1])));
    return lvl;
}

void IndexHIVFCLIP::refresh_leaf_lambda_metadata() {
    if (!root || !src_ivf) throw std::runtime_error("Cannot refresh an unbuilt HIVF index");
    std::vector<IVFLeafNode*> leaves;
    collect_leaves(root.get(), leaves);
    for (auto* leaf : leaves) {
        leaf->minDist = src_ivf->minDist;
        leaf->step = src_ivf->step;
        leaf->N = src_ivf->N;
        leaf->lambdas = &src_ivf->lambdas;
    }
}

void IndexHIVFCLIP::recompute_upper_lambdas(
    int nq, const float* q, int n_q, int n_c, int N, float quantile) {
    if (!root || !src_ivf || nq <= 0 || n_q <= 0 || n_c <= 0 || N < 2 ||
        !std::isfinite(quantile) || quantile <= 0 || quantile > 1)
        throw std::invalid_argument("Invalid HIVF lambda recalibration settings");
    refresh_leaf_lambda_metadata();
    std::vector<IVFNode*> level = root->children;
    while (!level.empty()) {
        if (std::any_of(level.begin(), level.end(), [](const IVFNode* node) { return !node; }))
            throw std::runtime_error("Null node in saved HIVF hierarchy");
        if (std::all_of(level.begin(), level.end(), [](const IVFNode* node) { return node->isLeaf(); }))
            break;
        if (std::any_of(level.begin(), level.end(), [](const IVFNode* node) { return node->isLeaf(); }))
            throw std::runtime_error("Mixed leaf and upper nodes in saved HIVF level");
        // Node IDs are the original list numbers, also used by the sampler.
        std::sort(level.begin(), level.end(), [](const IVFNode* a, const IVFNode* b) {
            return a->node_id < b->node_id;
        });
        std::vector<float> centers(level.size() * d);
        for (size_t p = 0; p < level.size(); ++p) {
            if (!level[p] || level[p]->isLeaf() || level[p]->node_id != int(p))
                throw std::runtime_error("Invalid saved upper-layer list IDs");
            std::memcpy(centers.data() + p * d, level[p]->center_point, d * sizeof(float));
        }
        auto quantizer = std::make_unique<faiss::IndexFlatL2>(d);
        quantizer->add(level.size(), centers.data());
        IndexIVFCLIP2 calibration(std::move(quantizer), d, level.size());
        calibration.is_trained = true;
        std::vector<IVFNode*> next;
        for (size_t p = 0; p < level.size(); ++p) {
            auto* node = static_cast<IVFNonLeafNode*>(level[p]);
            const size_t count = node->children.size();
            if (node->distToCenter.size() != count)
                throw std::runtime_error("Invalid saved child distances");
            std::vector<float> codes(count * d);
            std::vector<faiss::idx_t> ids(count);
            for (size_t j = 0; j < count; ++j) {
                auto* child = node->children[j];
                if (!child) throw std::runtime_error("Null child in saved HIVF hierarchy");
                ids[j] = child->node_id;
                std::memcpy(codes.data() + j * d, child->center_point, d * sizeof(float));
                next.push_back(child);
            }
            // Reuse original membership and order; no train(), assign(), or add().
            if (count)
                calibration.invlists->add_entries(p, count, ids.data(),
                    reinterpret_cast<const uint8_t*>(codes.data()));
            calibration.dists_[p] = node->distToCenter;
            calibration.ntotal += count;
        }
        calibration.compute_lambda_by_par(nq, q, n_q, n_c, N, quantile);
        for (size_t p = 0; p < level.size(); ++p) {
            auto* node = static_cast<IVFNonLeafNode*>(level[p]);
            node->N = N;
            if (node->children.empty()) {
                node->lambdas.assign(N, 1.0f);
                continue;
            }
            node->minDist = calibration.minDist[p];
            node->step = calibration.step[p];
            node->lambdas = calibration.lambdas[p];
        }
        level = std::move(next);
    }
}

// user-defined height
void IndexHIVFCLIP::buildIndex(std::string index_dir, std::string ivf_path, size_t nlist, 
                                        int height, int n_x, const float* x, 
                                        int n_q, int n_c, int N, float quantile,
                                        int n_q_2, int n_c_2, int N_2, float quantile_2)
{
    size_t dim = this->d;
    this->nlist = nlist;

    bool load = std::filesystem::exists(ivf_path);
    if (!load) {   
        const std::string ivf_prefix = utils::extract_index_prefix(ivf_path) + std::to_string(nlist);   
        std::optional<std::string> opt_existing = utils::find_index_by_prefix(index_dir, ivf_prefix);
        if (opt_existing) {         
            const std::string& index_file = *opt_existing;
            std::cout << "Old IVF index detected, loading: " << index_file << std::endl;
            src_ivf = vlsm::IndexIVFCLIP::load_index(index_file, x, n_x);
            std::cout << "Recalculating lambda ..." << std::endl;
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            // std::cout << "lambda update complete, writing back: " << ivf_path << std::endl;
            // src_ivf->save_index(ivf_path); 
        }else{
            omp_set_num_threads(64);
            auto src_quantizer = std::make_unique<faiss::IndexFlatL2>(d);
            src_ivf     = std::make_unique<vlsm::IndexIVFCLIP>(std::move(src_quantizer), d, nlist);
            src_ivf->cp.max_points_per_centroid = 500;
            src_ivf->cp.min_points_per_centroid = 39;
            src_ivf->cp.niter = 30;
            src_ivf->cp.seed = 6666;
            std::cout << "Starting IVF index training ..." << std::endl;
            src_ivf->train(n_x, x);
            std::cout << "Starting adding data ..." << std::endl;
            src_ivf->add(n_x, x);
            std::cout << "Starting lambda calculation ..." << std::endl;
            src_ivf->compute_lambda_by_par(n_x, x, n_q, n_c, N, quantile);
            std::cout << "Index construction complete, nlist=" << nlist << std::endl;
            // src_ivf->save_index(ivf_path);
        }

    } 
    else {  // ===== Existing: load from disk =====
        std::cout << "loading index from " << ivf_path << '\n';
        src_ivf = vlsm::IndexIVFCLIP::load_index(ivf_path, x, n_x);
    }
    
    buildIndex(nlist, height, n_x, x, n_q_2, n_c_2, N_2, quantile_2);
    
}


void IndexHIVFCLIP::buildIndex(size_t nlist, int height, int n_x, const float* x, 
                                        int n_q_2, int n_c_2, int N_2, float quantile_2)
{
    size_t dim = this->d;
       
    /* 2. cluster size in each layer：lvl[0]=1, lvl[1]=…, lvl[height]=nlist */
    std::vector<size_t> lvlCnt = computeLevelList(nlist, height);

    /* 3. Leaf nodes (Layer No. height) */
    std::vector<std::unique_ptr<vlsm::IVFNode>> curNodes;
    curNodes.reserve(lvlCnt[height]);
    const faiss::IndexFlat* src_quantizer = dynamic_cast<const faiss::IndexFlat*>(src_ivf->quantizer_holder.get());
    const float* leafCenters = reinterpret_cast<const float*>(src_quantizer->get_xb());
    for (size_t i = 0; i < lvlCnt[height]; ++i) {
        size_t listSize = src_ivf->invlists->list_size(i);
        auto leaf = std::make_unique<vlsm::IVFLeafNode>(
            static_cast<int>(i), listSize,
            leafCenters + i * dim,
            src_ivf->invlists->get_ids(i),
            reinterpret_cast<const float*>(src_ivf->invlists->get_codes(i)),
            src_ivf->dists_[i].data(),
            &(src_ivf->lambdas));
        leaf->minDist = src_ivf->minDist;
        leaf->step    = src_ivf->step;
        leaf->N       = src_ivf->N;
        curNodes.emplace_back(std::move(leaf));
    }

    /* 4. Clustering from height-1 to 1 */
    for (int h = height - 1; h >= 1; --h) {
        size_t parentN = lvlCnt[h];
        size_t childN  = lvlCnt[h + 1];

        // 4.1 Perform IVF on current layer centers
        auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim);
        vlsm::IndexIVFCLIP2 index(std::move(quantizer), dim, parentN);
        std::vector<float> centers(childN * dim);
        for (size_t i = 0; i < childN; ++i)
            std::memcpy(centers.data() + i * dim,
                       curNodes[i]->center_point, dim * sizeof(float));
        index.train(childN, centers.data());
        index.add(childN, centers.data());
        index.compute_lambda_by_par(n_x, x, n_q_2, n_c_2, N_2, quantile_2);

        // 4.2 build parent nodes
        std::vector<std::unique_ptr<vlsm::IVFNode>> parentNodes;
        parentNodes.reserve(parentN);
        const faiss::IndexFlat* quan = dynamic_cast<const faiss::IndexFlat*>(index.quantizer_holder.get());
        const float* parentCenters = reinterpret_cast<const float*>(quan->get_xb());
        for (size_t p = 0; p < parentN; ++p) {
            size_t sz = index.invlists->list_size(p);
            std::vector<float> pc(parentCenters + p * dim,
                                 parentCenters + (p + 1) * dim);
            auto node = std::make_unique<vlsm::IVFNonLeafNode>(
                static_cast<int>(p), sz, pc.data(), N_2, dim);
            const float* dist   = index.dists_[p].data();
            const float* lambda = index.lambdas[p].data();
            std::memcpy(node->distToCenter.data(), dist, sz * sizeof(float));
            std::memcpy(node->lambdas.data(), lambda, N_2 * sizeof(float));
            node->minDist = index.minDist[p];
            node->step    = index.step[p];
            node->N       = N_2;
            parentNodes.emplace_back(std::move(node));
        }

        // 4.3 build relation between parents and children
        for (size_t p = 0; p < parentN; ++p) {
            const faiss::idx_t* ids = index.invlists->get_ids(p);
            size_t sz = index.invlists->list_size(p);
            IVFNonLeafNode* nonleaf = static_cast<IVFNonLeafNode*>(parentNodes[p].get());
            // nonleaf->children.reserve(sz);
            nonleaf->children.resize(sz);
            for (size_t j = 0; j < sz; ++j){
                faiss::idx_t cid = ids[j];
                nonleaf->children[j] = curNodes[cid].release();
            }
        }
        curNodes = std::move(parentNodes);
    }

    /* 5. h=0: Virtual root, attach all nodes from layer 1 */
    auto* rootNode = new vlsm::IVFRootNode(lvlCnt[1], dim);
    for (size_t i = 0; i < lvlCnt[1]; ++i){
        rootNode->children[i] = curNodes[i].release();
    }

    root.reset(rootNode);
    this->height = height;
    this->ntotal  = src_ivf->ntotal;
}


static void knn_node_L2sqr(
    const float* x, // query
    size_t nx,
    size_t d,
    std::vector<IVFNode*> children,
    size_t n_children,
    size_t k,
    float* res_vals /*Child node distances*/,
    size_t* res_idx /*Child node idxs*/) {    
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

/* ------------------------------------------------- */
void IndexHIVFCLIP::search(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::IVFSearchParameters *params,
                                   faiss::IndexIVFStats *stats) const 
{      
    if (!root) {
        std::cerr << "[IndexHIVFCLIP::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;
    
    // if (stats) stats->reset();

    faiss::idx_t actual_scan_nonleaf = 0;
    faiss::idx_t actual_scan_leaf = 0;
    faiss::idx_t actual_scanobj = 0;

    // === Query-level parallelism ===
#pragma omp parallel for reduction(+ : actual_scan_nonleaf, actual_scan_leaf, actual_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        size_t actual_scan_nonleaf_i = 0, actual_scan_leaf_i = 0, actual_scanobj_i = 0;

        // keep k nearest vectors
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        // keep nprobe nearest leaf nodes
        std::vector<float>       simi_leaf(nprobe, HUGE_VALF);
        std::vector<faiss::idx_t> idxi_leaf(nprobe, -1);
        faiss::heap_heapify<HeapForL2>(nprobe, simi_leaf.data(), idxi_leaf.data());
        
        // priority queue for tree traversal
        /* <LB, node, coarse_d2> for non-leaf nodes;
        <coarse_d2, node, LB> for leaf nodes; */
        utils::MinDistanceHeapWithLB stack; 
        stack.emplace(0.0f, root.get(), HUGE_VALF);

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty()) {
            vlsm::utils::DistanceNodeWithLB cur_tuple = stack.top();
            stack.pop();

            IVFNode* cur_node = std::get<1>(cur_tuple);
            
            if (!cur_node) continue;

            if (cur_node->isLeaf()) {
                visited_leaf_nodes++;

                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node);
                float coarse_d2 = std::get<0>(cur_tuple);
                float lower_lb = std::get<2>(cur_tuple);
                float lambda = get_lambda_by_par(cur_node, coarse_d2);
                const size_t n_vecs = leaf->n_sub_element;

                if(lower_lb > simi[0]) continue;

                actual_scan_leaf_i++;
                
                const faiss::idx_t*  ids      = leaf->ids;
                const float*         dist_tab = leaf->distToCenter;
                const float*         codes    = leaf->codes;

                /* ---------- Get data indices where lb <= cur_maxDist ---------- */
                int lb_b_idx = 0;
                int ub_b_idx = n_vecs;
                if(idxi[0] != -1) {
                    const float D = simi[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_vecs, 
                                                                    center_b) - dist_tab;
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

                // Batch update heap
                float tmp_dists[BATCH_SIZE];
                faiss::idx_t tmp_ids[BATCH_SIZE];
                int n_tmp = 0;
                
                for(size_t j = lb_b_idx; j < ub_b_idx; j++){
                    faiss::idx_t id = ids[j];
                    const float* vec = codes + j * dim;

                    if (j + PREFETCH_STEP_LEAF < ub_b_idx) {
                        _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP_LEAF) * dim), _MM_HINT_T0);
                    }

                    float dist = faiss::fvec_L2sqr(query, vec, dim);

                    // if (dist < simi[0]) {
                    //     faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), dist, id); 
                    // }
                    if (dist < simi[0]) {
                        tmp_dists[n_tmp] = dist;
                        tmp_ids[n_tmp] = ids[j];
                        n_tmp++;
                
                        if (n_tmp == BATCH_SIZE) {
                            faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                                        tmp_dists, tmp_ids, n_tmp);
                            n_tmp = 0;
                        }
                    }
                }

                if (n_tmp > 0) {
                    faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                                tmp_dists, tmp_ids, n_tmp);
                }
            } 
            else {
                // === Non-leaf node =====
                float lower_lb = std::get<0>(cur_tuple);
                // if(lower_lb > simi[0]) continue;
                if(lower_lb > simi_leaf[0]) continue;

                actual_scan_nonleaf_i++;

                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node);
                std::vector<IVFNode*> children = nonleaf->children;
                const size_t n_children = nonleaf->n_sub_element;
                const float* dist_tab = nonleaf->distToCenter.data();
                       
                int lb_b_idx = 0;
                int ub_b_idx = n_children;
                if(idxi[0] != -1) {
                    const float D = simi_leaf[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2 = std::get<2>(cur_tuple);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    float lambda = get_lambda_by_par(cur_node, coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_children, 
                                                                    center_b) - dist_tab;
                    const float lb_b = center_b - D_sqrt;
                    const float ub_b = center_b + D_sqrt;
                    lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                                lb_b) - dist_tab;
                    ub_b_idx = ub_b >= dist_tab[n_children-1] ? n_children : 
                                                                std::upper_bound(dist_tab + center_b_idx, 
                                                                dist_tab + n_children,
                                                                ub_b) - dist_tab;
                }         

                // std:: cout << "Add Children Count: " << (ub_b_idx - lb_b_idx) << ", origin: " << n_children << std::endl;
                
                // Non-leaf nodes put lower_lb first
                if(!children[0]->isLeaf()){
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];

                        if (i + PREFETCH_STEP_NONLEAF < ub_b_idx) {
                            _mm_prefetch((const char*)(children[i + PREFETCH_STEP_NONLEAF]->center_point), _MM_HINT_T0);
                        }

                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_lower_lb, child, child_coarse_d2));
                    }
                }
                else{ // Leaf nodes put query-to-center distance first
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];
                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_coarse_d2, child, child_lower_lb));
                        // Maintain the current nprobe nearest leaf nodes
                        if (child_coarse_d2 < simi_leaf[0]) {
                            faiss::heap_replace_top<HeapForL2>(nprobe, simi_leaf.data(), 
                                                                idxi_leaf.data(), child_coarse_d2, child->node_id); 
                        }
                    }
                }
            }
        }
            /* Write back results */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + qi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + qi * k, idxi.data(), k * sizeof(faiss::idx_t));

        actual_scan_nonleaf += actual_scan_nonleaf_i;
        actual_scan_leaf    += actual_scan_leaf_i;
        actual_scanobj      += actual_scanobj_i;

        // std::cout << "  -> Query " << qi << ": scanned non-leaf nodes=" << actual_scan_nonleaf_i
        //           << ", leaf nodes=" << actual_scan_leaf_i 
        //           << ", vectors=" << actual_scanobj_i << "\n";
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


void IndexHIVFCLIP::search_alabation(faiss::idx_t n,
                                             const float* x,
                                             faiss::idx_t k,
                                             float* distances,
                                             faiss::idx_t* labels,
                                             const faiss::IVFSearchParameters *params,
                                             faiss::IndexIVFStats *stats,
                                             size_t control // [in] 0-default (both prunings), 1-pruning 1 only, 2-pruning 2 only
                                            ) const 
{      
    if (!root) {
        std::cerr << "[IndexHIVFCLIP::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;
    
    // if (stats) stats->reset();

    faiss::idx_t actual_scan_nonleaf = 0;
    faiss::idx_t actual_scan_leaf = 0;
    faiss::idx_t actual_scanobj = 0;

    // === Query-level parallelism ===
#pragma omp parallel for reduction(+ : actual_scan_nonleaf, actual_scan_leaf, actual_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        size_t actual_scan_nonleaf_i = 0, actual_scan_leaf_i = 0, actual_scanobj_i = 0;

        // keep k nearest vectors
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        // keep nprobe nearest leaf nodes
        std::vector<float>       simi_leaf(nprobe, HUGE_VALF);
        std::vector<faiss::idx_t> idxi_leaf(nprobe, -1);
        faiss::heap_heapify<HeapForL2>(nprobe, simi_leaf.data(), idxi_leaf.data());
        
        // priority queue for tree traversal
        /* <LB, node, coarse_d2> for non-leaf nodes;
        <coarse_d2, node, LB> for leaf nodes; */
        utils::MinDistanceHeapWithLB stack; 
        stack.emplace(0.0f, root.get(), HUGE_VALF);

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty()) {
            vlsm::utils::DistanceNodeWithLB cur_tuple = stack.top();
            stack.pop();

            IVFNode* cur_node = std::get<1>(cur_tuple);
            
            if (!cur_node) continue;

            if (cur_node->isLeaf()) {
                visited_leaf_nodes++;

                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node);
                float coarse_d2 = std::get<0>(cur_tuple);
                float lower_lb = std::get<2>(cur_tuple);
                float lambda = get_lambda_by_par(cur_node, coarse_d2);
                const size_t n_vecs = leaf->n_sub_element;

                if(control != 2){
                    if(lower_lb > simi[0]) continue;
                }

                actual_scan_leaf_i++;
                
                const faiss::idx_t*  ids      = leaf->ids;
                const float*         dist_tab = leaf->distToCenter;
                const float*         codes    = leaf->codes;

                /* ---------- Get data indices where lb <= cur_maxDist ---------- */
                int lb_b_idx = 0;
                int ub_b_idx = n_vecs;
                if(idxi[0] != -1 && control != 1) {
                    const float D = simi[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_vecs, 
                                                                    center_b) - dist_tab;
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

                // Batch update heap
                float tmp_dists[BATCH_SIZE];
                faiss::idx_t tmp_ids[BATCH_SIZE];
                int n_tmp = 0;
                
                for(size_t j = lb_b_idx; j < ub_b_idx; j++){
                    faiss::idx_t id = ids[j];
                    const float* vec = codes + j * dim;

                    if (j + PREFETCH_STEP_LEAF < ub_b_idx) {
                        _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP_LEAF) * dim), _MM_HINT_T0);
                    }

                    float dist = faiss::fvec_L2sqr(query, vec, dim);

                    if (dist < simi[0]) {
                        tmp_dists[n_tmp] = dist;
                        tmp_ids[n_tmp] = ids[j];
                        n_tmp++;
                
                        if (n_tmp == BATCH_SIZE) {
                            faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                                        tmp_dists, tmp_ids, n_tmp);
                            n_tmp = 0;
                        }
                    }
                }

                if (n_tmp > 0) {
                    faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                                tmp_dists, tmp_ids, n_tmp);
                }
            } 
            else {
                // === Non-leaf node =====
                float lower_lb = std::get<0>(cur_tuple);
                if(control != 2){
                    if(lower_lb > simi[0]) continue;
                }

                actual_scan_nonleaf_i++;

                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node);
                std::vector<IVFNode*> children = nonleaf->children;
                const size_t n_children = nonleaf->n_sub_element;
                const float* dist_tab = nonleaf->distToCenter.data();
                       
                int lb_b_idx = 0;
                int ub_b_idx = n_children;
                if(idxi[0] != -1 && control != 1) {
                    const float D = simi_leaf[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2 = std::get<2>(cur_tuple);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    float lambda = get_lambda_by_par(cur_node, coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_children, 
                                                                    center_b) - dist_tab;
                    const float lb_b = center_b - D_sqrt;
                    const float ub_b = center_b + D_sqrt;
                    lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                                lb_b) - dist_tab;
                    ub_b_idx = ub_b >= dist_tab[n_children-1] ? n_children : 
                                                                std::upper_bound(dist_tab + center_b_idx, 
                                                                dist_tab + n_children,
                                                                ub_b) - dist_tab;
                }
                
                // Non-leaf nodes put lower_lb first
                if(!children[0]->isLeaf()){
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];

                        if (i + PREFETCH_STEP_NONLEAF < ub_b_idx) {
                            _mm_prefetch((const char*)(children[i + PREFETCH_STEP_NONLEAF]->center_point), _MM_HINT_T0);
                        }

                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_lower_lb, child, child_coarse_d2));
                    }
                }
                else{ // Leaf nodes put query-to-center distance first
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];
                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_coarse_d2, child, child_lower_lb));
                        // Maintain the current nprobe nearest leaf nodes
                        if (child_coarse_d2 < simi_leaf[0]) {
                            faiss::heap_replace_top<HeapForL2>(nprobe, simi_leaf.data(), 
                                                                idxi_leaf.data(), child_coarse_d2, child->node_id); 
                        }
                    }
                }
            }
        }
            /* Write back results */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + qi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + qi * k, idxi.data(), k * sizeof(faiss::idx_t));

        actual_scan_nonleaf += actual_scan_nonleaf_i;
        actual_scan_leaf    += actual_scan_leaf_i;
        actual_scanobj      += actual_scanobj_i;

        // std::cout << "  -> Query " << qi << ": scanned non-leaf nodes=" << actual_scan_nonleaf_i
        //           << ", leaf nodes=" << actual_scan_leaf_i 
        //           << ", vectors=" << actual_scanobj_i << "\n";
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

void IndexHIVFCLIP::search_global(faiss::idx_t n,
                                          const float* x,
                                          faiss::idx_t k,
                                          float* distances,
                                          faiss::idx_t* labels,
                                          faiss::idx_t* map_ids,
                                          const faiss::IVFSearchParameters *params,
                                          faiss::IndexIVFStats *stats) const 
{      
    if (!root) {
        std::cerr << "[IndexHIVFCLIP::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;
    
    // if (stats) stats->reset();

    faiss::idx_t actual_scan_nonleaf = 0;
    faiss::idx_t actual_scan_leaf = 0;
    faiss::idx_t actual_scanobj = 0;

    // === Query-level parallelism ===
#pragma omp parallel for reduction(+ : actual_scan_nonleaf, actual_scan_leaf, actual_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        size_t actual_scan_nonleaf_i = 0, actual_scan_leaf_i = 0, actual_scanobj_i = 0;

        // keep k nearest vectors
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        float* simi = distances + qi * k;
        faiss::idx_t* idxi = labels + qi * k;
        // faiss::heap_heapify<HeapForL2>(k, distances, labels);

        float cur_maxDist = simi[0];

        // keep nprobe nearest leaf nodes
        std::vector<float>       simi_leaf(nprobe, HUGE_VALF);
        std::vector<faiss::idx_t> idxi_leaf(nprobe, -1);
        faiss::heap_heapify<HeapForL2>(nprobe, simi_leaf.data(), idxi_leaf.data());
        
        // priority queue for tree traversal
        /* <LB, node, coarse_d2> for non-leaf nodes;
        <coarse_d2, node, LB> for leaf nodes; */
        utils::MinDistanceHeapWithLB stack; 
        stack.emplace(0.0, root.get(), HUGE_VALF);

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty()) {
            vlsm::utils::DistanceNodeWithLB cur_tuple = stack.top();
            stack.pop();

            IVFNode* cur_node = std::get<1>(cur_tuple);
            
            if (!cur_node) continue;

            if (cur_node->isLeaf()) {
                visited_leaf_nodes++;

                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node);
                float coarse_d2 = std::get<0>(cur_tuple);
                float lower_lb = std::get<2>(cur_tuple);
                float lambda = get_lambda_by_par(cur_node, coarse_d2);
                const size_t n_vecs = leaf->n_sub_element;

                // std::cout << "Leaf" << leaf->node_id << ", lower_lb:" << lower_lb << ", cur_maxDist: " << cur_maxDist << std::endl;
               
                if(lower_lb > cur_maxDist) continue;

                actual_scan_leaf_i++;
                
                const faiss::idx_t*  ids      = leaf->ids;
                const float*         dist_tab = leaf->distToCenter;
                const float*         codes    = leaf->codes;

                /* ---------- Get data indices where lb <= cur_maxDist ---------- */
                int lb_b_idx = 0;
                int ub_b_idx = n_vecs;
                if(idxi[0] != -1) {
                    const float D = cur_maxDist - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_vecs, 
                                                                    center_b) - dist_tab;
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

                // Batch update heap
                float tmp_dists[BATCH_SIZE];
                faiss::idx_t tmp_ids[BATCH_SIZE];
                int n_tmp = 0;
                
                for(size_t j = lb_b_idx; j < ub_b_idx; j++){
                    faiss::idx_t id = ids[j];
                    const float* vec = codes + j * dim;

                    if (j + PREFETCH_STEP_LEAF < ub_b_idx) {
                        _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP_LEAF) * dim), _MM_HINT_T0);
                    }

                    float dist = faiss::fvec_L2sqr(query, vec, dim);

                    // if (dist < cur_maxDist) {
                    //     faiss::heap_replace_top<HeapForL2>(k, distances, labels, dist, map_ids[id]); 
                    // }
                    if (dist < cur_maxDist) {
                        tmp_dists[n_tmp] = dist;
                        tmp_ids[n_tmp] = map_ids[id];
                        n_tmp++;
                
                        if (n_tmp == BATCH_SIZE) {
                            faiss::heap_addn<HeapForL2>(k, simi, idxi,
                                                        tmp_dists, tmp_ids, n_tmp);
                            cur_maxDist = simi[0];
                            n_tmp = 0;
                        }
                    }
                }

                if (n_tmp > 0) {
                    faiss::heap_addn<HeapForL2>(k, simi, idxi,
                                                tmp_dists, tmp_ids, n_tmp);
                    cur_maxDist = simi[0];
                }
            } 
            else {
                // === Non-leaf node =====
                float lower_lb = std::get<0>(cur_tuple);
                // std::cout << "non-leaf: " << cur_node->node_id << ", lower_lb:" << lower_lb << ", cur_maxDist: " << cur_maxDist << std::endl;
                if(lower_lb > cur_maxDist) continue;

                actual_scan_nonleaf_i++;

                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node);
                std::vector<IVFNode*> children = nonleaf->children;
                const size_t n_children = nonleaf->n_sub_element;
                const float* dist_tab = nonleaf->distToCenter.data();
                       
                int lb_b_idx = 0;
                int ub_b_idx = n_children;
                if(nonleaf->node_id != -1) {
                    const float D = simi_leaf[0] - lower_lb;
                    if(D <= 0.f) continue;
                    const float D_sqrt = std::sqrt(D);
                    float coarse_d2 = std::get<2>(cur_tuple);
                    float coarse_d2_sqrt = std::sqrt(coarse_d2);
                    float lambda = get_lambda_by_par(cur_node, coarse_d2);
                    const float center_b = lambda * coarse_d2_sqrt;
                    int center_b_idx  = center_b <= dist_tab[0] ? 
                                                0 : std::upper_bound(dist_tab, 
                                                                    dist_tab + n_children, 
                                                                    center_b) - dist_tab;
                    const float lb_b = center_b - D_sqrt;
                    const float ub_b = center_b + D_sqrt;
                    lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                                lb_b) - dist_tab;
                    ub_b_idx = ub_b >= dist_tab[n_children-1] ? n_children : 
                                                                std::upper_bound(dist_tab + center_b_idx, 
                                                                dist_tab + n_children,
                                                                ub_b) - dist_tab;
                    
                    // std:: cout << "lambda: " << lambda 
                    //            << ", center_b_idx: " << center_b_idx 
                    //            << ", lb_b_idx: " << lb_b_idx 
                    //            << ", ub_b_idx: " << ub_b_idx
                    //            << ", n_children: " << n_children << std::endl;
                }         

                // std:: cout << "Add Children Count: " << (ub_b_idx - lb_b_idx) << ", origin: " << n_children << std::endl;
                
                // Non-leaf nodes put lower_lb first
                if(!children[0]->isLeaf()){
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];

                        if (i + PREFETCH_STEP_NONLEAF < ub_b_idx) {
                            _mm_prefetch((const char*)(children[i + PREFETCH_STEP_NONLEAF]->center_point), _MM_HINT_T0);
                        }

                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_lower_lb, child, child_coarse_d2));
                    }
                }
                else{ // Leaf nodes put query-to-center distance first
                    for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                        IVFNode* child = children[i];
                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_coarse_d2, child, child_lower_lb));
                        // Maintain the current nprobe nearest leaf nodes
                        if (child_coarse_d2 < simi_leaf[0]) {
                            faiss::heap_replace_top<HeapForL2>(nprobe, simi_leaf.data(), 
                                                                idxi_leaf.data(), child_coarse_d2, child->node_id); 
                        }
                    }
                }
            }
        }
        
        actual_scan_nonleaf += actual_scan_nonleaf_i;
        actual_scan_leaf    += actual_scan_leaf_i;
        actual_scanobj      += actual_scanobj_i;

        // std::cout << "  -> Query " << qi << ": scanned non-leaf nodes=" << actual_scan_nonleaf_i
        //           << ", leaf nodes=" << actual_scan_leaf_i 
        //           << ", vectors=" << actual_scanobj_i << "\n";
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
void IndexHIVFCLIP::search_statistics(faiss::idx_t n,
                                   const float* x,
                                   faiss::idx_t k,
                                   float* distances,
                                   faiss::idx_t* labels,
                                   const faiss::IVFSearchParameters *params,
                                   faiss::IndexIVFStats *stats) const 
{
    if (!root) {
        std::cerr << "[IndexHIVFCLIP::search] Error: root is null.\n";
        return;
    }

    const size_t dim = this->d;

    if (stats) stats->reset();

    faiss::idx_t total_scan_nonleaf = 0;
    faiss::idx_t total_scan_leaf = 0;
    faiss::idx_t total_scanobj = 0;

    // === Query-level parallelism ===
#pragma omp parallel for reduction(+ : total_scan_nonleaf, total_scan_leaf, total_scanobj) if (n > 1)
    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float* query = x + qi * dim;

        size_t total_scan_nonleaf_i = 0, total_scan_leaf_i = 0, total_scanobj_i = 0;

        // keep k nearest vectors
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
        
        // priority queue for tree traversal
        /* <LB, node, coarse_d2> for non-leaf nodes;
        <coarse_d2, node, LB> for leaf nodes; */
        utils::MinDistanceHeapWithLB stack; 
        stack.emplace(0.0f, root.get(), HUGE_VALF);

        size_t visited_leaf_nodes = 0;
        while (visited_leaf_nodes != nprobe && !stack.empty()) {
            vlsm::utils::DistanceNodeWithLB cur_tuple = stack.top();
            stack.pop();

            IVFNode* cur_node = std::get<1>(cur_tuple);
            
            if (!cur_node) continue;

            if (cur_node->isLeaf()) {
                visited_leaf_nodes++;
                total_scan_leaf_i++;

                const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node);
                const size_t n_vecs = leaf->n_sub_element;
                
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
            } 
            else {
                // === Non-leaf node =====
                total_scan_nonleaf_i++;

                const IVFNonLeafNode* nonleaf = static_cast<const IVFNonLeafNode*>(cur_node);
                std::vector<IVFNode*> children = nonleaf->children;
                const size_t n_children = nonleaf->n_sub_element;
                
                if(!children[0]->isLeaf()){
                    for (size_t i = 0; i < n_children; ++i) {
                        IVFNode* child = children[i];
                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_lower_lb, child, child_coarse_d2));
                    }
                }
                else{
                    for (size_t i = 0; i < n_children; ++i) {
                        IVFNode* child = children[i];
                        float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                        float child_lambda = get_lambda_by_par(child, child_coarse_d2);
                        float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                        stack.emplace(std::make_tuple(child_coarse_d2, child, child_lower_lb));
                    }
                }
            }
        }
            /* Write back results */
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


static void save_node(std::ofstream& ofs, const IVFNode* node, size_t d) 
{
    bool isLeaf = node->isLeaf();
    ofs.write((char*)&isLeaf, sizeof(bool));
    ofs.write((char*)&node->node_id, sizeof(int));
    ofs.write((char*)&node->n_sub_element, sizeof(size_t));
    ofs.write((char*)&node->minDist, sizeof(float));
    ofs.write((char*)&node->step, sizeof(float));
    ofs.write((char*)&node->N, sizeof(size_t));

    if (node->center_point != nullptr)
        ofs.write((char*)node->center_point, sizeof(float) * d);
    else {
        std::vector<float> zero(d, 0.f);
        ofs.write((char*)zero.data(), sizeof(float) * d);
    }

    // Leaf nodes don't need to be written, recovered from src_ivf
    if (!isLeaf) {
        const auto* nonleaf = static_cast<const IVFNonLeafNode*>(node);
        size_t n_child = nonleaf->children.size();
        ofs.write((char*)&n_child, sizeof(size_t));
        ofs.write((char*)nonleaf->distToCenter.data(), sizeof(float) * n_child);
        ofs.write((char*)nonleaf->lambdas.data(), sizeof(float) * nonleaf->lambdas.size());
        for (auto* child : nonleaf->children) {
            bool has_child = (child != nullptr);
            ofs.write((char*)&has_child, sizeof(bool));
            if (has_child)
                save_node(ofs, child, d);
        }
    }
}

static vlsm::IVFNode* load_node(std::ifstream &ifs,
                                size_t d,
                                IndexIVFCLIP* src_ivf) 
{
    bool isLeaf = false;
    ifs.read((char*)&isLeaf, sizeof(bool));

    int node_id = -1;
    size_t n_sub_element = 0;
    float minDist = -1.f;
    float step = -1.f;
    size_t N = 0;

    ifs.read((char*)&node_id, sizeof(int));
    ifs.read((char*)&n_sub_element, sizeof(size_t));
    ifs.read((char*)&minDist, sizeof(float));
    ifs.read((char*)&step, sizeof(float));
    ifs.read((char*)&N, sizeof(size_t));

    // read center
    std::vector<float> center(d);
    ifs.read((char*)center.data(), sizeof(float) * d);

    if (!isLeaf) {
        // Non-leaf node
        auto *node = new vlsm::IVFNonLeafNode(node_id, n_sub_element, center.data(), N, d);
        node->minDist = minDist;
        node->step = step;
        node->N = N;

        // read child count
        size_t n_child = 0;
        ifs.read((char*)&n_child, sizeof(size_t));

        // read distToCenter
        node->distToCenter.resize(n_child);
        ifs.read((char*)node->distToCenter.data(), sizeof(float) * n_child);

        // read lambdas
        node->lambdas.resize(N);
        ifs.read((char*)node->lambdas.data(), sizeof(float) * N);

        node->children.resize(n_child);
        for (size_t i = 0; i < n_child; ++i) {
            bool has_child = true;
            ifs.read((char*)&has_child, sizeof(bool));
            if (has_child) {
                node->children[i] = load_node(ifs, d, src_ivf);
            } else {
                node->children[i] = nullptr;
            }
        }

        return node;
    } else {
        if (src_ivf) {
            const int cluster_id = node_id;
            size_t sub_list_size = src_ivf->invlists->list_size(cluster_id);
            const faiss::IndexFlat* src_quantizer = dynamic_cast<const faiss::IndexFlat*>(src_ivf->quantizer_holder.get());
            const float* sublist_center = reinterpret_cast<const float*>(src_quantizer->get_xb()) + cluster_id * d;
            const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(cluster_id);
            const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(cluster_id));
            const std::vector<float>* src_lambda = &(src_ivf->lambdas);
            const float* src_dists = src_ivf->dists_[cluster_id].data();

            auto* leafNode = new vlsm::IVFLeafNode(cluster_id, sub_list_size, sublist_center,
                src_ids, src_codes, src_dists, src_lambda);

            leafNode->minDist = minDist;
            leafNode->step = step;
            leafNode->N = N;

            return leafNode;

        } else {
            throw std::runtime_error("Wrong IVF Index.....");
            return nullptr;
        }

    }
}

/* --------------------------------------------------- */
void IndexHIVFCLIP::save_index(const std::string& bin_path,
                                       const std::string& ivf_path) const 
{
    std::ofstream ofs(bin_path, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open file for saving: " + bin_path);
    }

    // Save basic metadata
    ofs.write((char*)&d, sizeof(size_t));
    ofs.write((char*)&height, sizeof(size_t));
    ofs.write((char*)&nlist, sizeof(size_t));
    ofs.write((char*)&ntotal, sizeof(faiss::idx_t));
    ofs.write((char*)&faiss_metric_, sizeof(faiss::MetricType));

     // Save src_ivf only when ivf_path file does not exist
    if (src_ivf && !std::filesystem::exists(ivf_path)) {
        src_ivf->save_index(ivf_path);
    }

    // Recursively save
    bool has_root = (root != nullptr);
    ofs.write((char*)&has_root, sizeof(bool));
    if (has_root)
        save_node(ofs, root.get(), d);

    ofs.close();

    std::cout << "[save_index] Index saved to: " << bin_path << std::endl;
}

/* --------------------------------------------------- */
std::unique_ptr<IndexHIVFCLIP>
IndexHIVFCLIP::load_index(const std::string& bin_path,
                                  const std::string& ivf_path,
                                  const float* xb,
                                  faiss::idx_t nb_) 
{
     if (!std::filesystem::exists(bin_path)) {
        throw std::runtime_error("Index binary not found: " + bin_path);
    }

    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open index file: " + bin_path);
    }

    // 1) Read basic metadata: d, height, faiss_metric_
    size_t d_local = 0;
    size_t height_local = 0;
    size_t nlist_local = 0;
    faiss::idx_t ntotal_local = 0;
    faiss::MetricType metric_local = faiss::METRIC_INNER_PRODUCT;
    ifs.read((char*)&d_local, sizeof(size_t));
    ifs.read((char*)&height_local, sizeof(size_t));
    ifs.read((char*)&nlist_local, sizeof(size_t));
    ifs.read((char*)&ntotal_local, sizeof(faiss::idx_t));
    ifs.read((char*)&metric_local, sizeof(faiss::MetricType));

    // Create empty index object
    auto index = std::unique_ptr<IndexHIVFCLIP>(new IndexHIVFCLIP(d_local, metric_local));
    index->height = height_local;
    index->nlist = nlist_local;
    index->ntotal = ntotal_local;

    // 2) Load IVF
    if (std::filesystem::exists(ivf_path)) {
        // index->src_quantizer = std::make_unique<faiss::IndexFlatL2>(d_local);
        index->src_ivf = vlsm::IndexIVFCLIP::load_index(ivf_path, xb, nb_);
    } else {
        throw std::runtime_error("Failed to find IVF index file: " + ivf_path);
    }

    // 3) Recursively read tree (corresponding to has_root + save_node)
    bool has_root = false;
    ifs.read((char*)&has_root, sizeof(bool));
    if (has_root) {
        vlsm::IVFNode *root_ptr = load_node(ifs, d_local, index->src_ivf.get());
        index->root.reset(static_cast<vlsm::IVFRootNode*>(root_ptr));
    } else {
        index->root.reset(nullptr);
    }

    ifs.close();
    std::cout << "[load_index] Index loaded successfully from: " << bin_path << std::endl;

    return index;
}


// === Helper function: Preview first few elements of a vector ===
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

// === Recursive print function ===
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

    // Prevent circular references
    if (visited.count(node)) {
        std::cout << prefix << (is_last ? "└─ " : "├─ ")
                  << "[Cycle detected: node_id=" << node->node_id << "]\n";
        return;
    }
    visited.insert(node);

    // Depth limit exceeded
    if (depth > max_depth) {
        std::cout << prefix << (is_last ? "└─ " : "├─ ") << "[Max depth reached]\n";
        return;
    }

    if(node->node_id > 5)
        return;

    // Add log to record current node information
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
            line << std::fixed << std::setprecision(3) << nonleaf->lambdas[0] << ", "
                                                       << nonleaf->lambdas[1] << ", "
                                                       << nonleaf->lambdas[2] << ", "
                                                       << nonleaf->lambdas[3] << ", "
                                                       << nonleaf->lambdas[4] << ", ";
        } else {
            line << "[empty]";
        }
    }

    std::cout << prefix << (is_last ? "└─ " : "├─ ") << line.str() << "\n";

    // If it's a non-leaf node, continue recursively printing child nodes
    if (!node->isLeaf()) {
        auto nonleaf = static_cast<const IVFNonLeafNode*>(node);
        for (size_t i = 0; i < nonleaf->children.size(); ++i) {
            const IVFNode* child = nonleaf->children[i];
            bool child_is_last = (i + 1 == nonleaf->children.size());
            std::string new_prefix = prefix + (is_last ? "   " : "│  ");

            // Add log to record child node information
            // std::cout << "[DEBUG] Traversing child index=" << i << " of parent node_id=" << node->node_id << "\n";

            print_node_recursive(d, child, new_prefix, child_is_last, visited, depth + 1, max_depth);
        }
    }
}

// === Public interface ===
void IndexHIVFCLIP::printStructure() const {
    if (!root) {
        std::cout << "[IndexHIVFCLIP] No root node.\n";
        return;
    }
    std::cout << "[IndexHIVFCLIP] Hierarchical IVF Structure\n";
    std::set<const IVFNode*> visited;
    print_node_recursive(d, root.get(), "", true, visited);
}

} // namespace vlsm
