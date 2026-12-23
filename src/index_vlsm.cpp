#include "index_vlsm.h"
#include "level.h"
#include "utils/utils.h"
#include <iostream>
#include <algorithm>
#include <limits>

constexpr size_t PREFETCH_STEP_LEAF = 4;
constexpr size_t PREFETCH_STEP_NONLEAF = 2; 
constexpr size_t BATCH_SIZE = 8; 

namespace vlsm {

void VLSMIndex::insert(const float* vec, faiss::idx_t vec_id) 
{
    buffer.add(vec, vec_id);
    if(buffer.full()){
        merge();
    }
}

void VLSMIndex::merge(){
    
    std::cout << "Start Merging..." << std::endl;

    // Find which level to merge into
    size_t merge_level = get_merge_level();
    int ntotal = buffer.count;
    for(size_t l=0; l<merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        ntotal += cur_level->ntotal;
        std::cout << "Level " << l << ", data count = " << cur_level->ntotal << std::endl;
    }

    std::cout << "Get Merge Level =" << merge_level << ", data count = " << ntotal << std::endl;

    // Collect data from level 0 to merge_level
    std::vector<float> collect_data(ntotal * d);
    std::vector<faiss::idx_t> collect_idx(ntotal);
    int offset = 0;
    for(size_t l=0; l<merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        if(cur_level->ntotal == 0)
            continue;
        cur_level->get_data(collect_data.data() + offset * d, collect_idx.data() + offset);
        offset += cur_level->ntotal;
    }

    /* Load buffer data to the end */
    std::memcpy(collect_data.data() + offset * d, buffer.data.data(), buffer.count * d * sizeof(float));
    std::memcpy(collect_idx.data() + offset, buffer.map_ids.data(), buffer.count * sizeof(faiss::idx_t));

    auto minmax = std::minmax_element(collect_idx.begin(), collect_idx.end());
    std::cout << "Get Merge dataID:" << *minmax.first << " to " << *minmax.second << std::endl;

    vlsm::Level* cur_level = levels[merge_level].get();

    std::cout << "nlist = " << cur_level->nlist << std::endl;
    std::cout << "Merge to Level " << merge_level << std::endl;

    if(merge_level > 1){
        cur_level->buildHIVF(collect_idx, 
                             ntotal, collect_data.data(), merge_level,
                             n_q, n_c, N, quantile, 
                             n_q2, n_c2, N2, quantile2);
    }
    else{
        cur_level->buildIVFS(collect_idx, ntotal, collect_data.data(),n_q, n_c, N, quantile);
    }
    
    buffer.reset();
    for(size_t l = 0; l < merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        cur_level->clear();
    }

    std::cout << "-------------Current VLSM-----------------" << std::endl;
    std::cout << "Buffer has " << buffer.count << " data" << std::endl;
    std::cout << "Level 0 has " << levels[0]->ntotal << " data, nlist = " << levels[0]->nlist << std::endl;
    std::cout << "Level 1 has " << levels[1]->ntotal << " data, nlist = " << levels[1]->nlist << std::endl;
    std::cout << "Level 2 has " << levels[2]->ntotal << " data, nlist = " << levels[2]->nlist << std::endl;
    std::cout << "------------------------------------------" << std::endl;

}

size_t VLSMIndex::get_merge_level()
{
    int cur_size = buffer_capacity;
    for(size_t i=0; i<n_levels; i++){
        vlsm::Level* cur_level = levels[i].get();
        if(cur_level->ntotal + cur_size < cur_level->capacity){
            return i;
        }
        cur_size += cur_level->ntotal;
    }
    return n_levels - 1;  
}

void VLSMIndex::set_nprobe(int nprobe1, int nprobe2){
    
    nprobe = nprobe2;

    for (int l = 0; l < n_levels; l++) {
        const auto& idx = levels[l]->index;

        if (!idx || levels[l]->ntotal == 0) continue; 

        if (auto* h = dynamic_cast<HIVF*>(idx.get()))
            h->nprobe = nprobe2;
        else if (auto* s = dynamic_cast<IVFS*>(idx.get()))
            s->nprobe = nprobe1;
        else
            throw std::runtime_error("Unknown IVF sub-class");

    } 
}

void VLSMIndex::search(const float* q, int k, 
                        float* distances, faiss::idx_t* labels, 
                        faiss::IndexIVFStats* stats) const
{
    if (k <= 0) return;

    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    std::vector<float>       simi(k, HUGE_VALF);
    std::vector<faiss::idx_t> idxi(k, -1);
    faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

    buffer.search(q, k, simi.data(), idxi.data(), stats);

     // Searching in reverse can prioritize obtaining a large cur_maxDist
    for (int l = n_levels - 1; l >= 0; l--) {
    // for (int l = 0; l < n_levels; l++) {
        vlsm::Level* cur_level = levels[l].get();
        if(cur_level->ntotal == 0)
            continue;

        cur_level->search(q, k, simi.data(), idxi.data(), stats);

        // std::cout << "Level " << l << std::endl;                
        // std::cout << "Current Candidates: " << std::endl;
        // for (int i = 0; i < k; i++) {
        //     std::cout << "simi[" << i << "] = " << simi[i] << ", idxi[" << "i" << "] = " << idxi[i] << std::endl;
        // }
    }

    faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
    std::memcpy(distances, simi.data(), k * sizeof(float));
    std::memcpy(labels, idxi.data(), k * sizeof(faiss::idx_t));

    // std::cout << "Final Results: " << std::endl;
    // for (int i = 0; i < k; i++) {
    //     std::cout << "simi[" << i << "] = " << simi[i] << ", idxi[" << "i" << "] = " << idxi[i] << std::endl;
    // }

}

void VLSMIndex::search_flatten(const float* q, int k, 
                        float* distances, faiss::idx_t* labels, 
                        faiss::IndexIVFStats* stats) const
{
    if (k <= 0) return;

    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    std::vector<float>       simi(k, HUGE_VALF);
    std::vector<faiss::idx_t> idxi(k, -1);
    faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

    buffer.search(q, k, simi.data(), idxi.data(), stats);

    std::vector<HIVF*> hivfs;
    std::vector<IVFS*> ivfss;
    std::vector<faiss::idx_t*> map_ids;

    // collect ivf structures
    for (int l = 0; l < n_levels; l++) {
        vlsm::Level* cur_level = levels[l].get();
        if(cur_level->ntotal == 0)
            continue;

        map_ids.push_back(cur_level->map_ids.data());
        if (auto* h = dynamic_cast<HIVF*>(cur_level->index.get())){
            hivfs.push_back(std::move(h));
        }
        else if (auto* s = dynamic_cast<IVFS*>(cur_level->index.get())){
            ivfss.push_back(std::move(s));
        }

    }

    search_flatten_impl(q, k, simi.data(), idxi.data(), hivfs, ivfss, map_ids, stats);

    faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
    std::memcpy(distances, simi.data(), k * sizeof(float));
    std::memcpy(labels, idxi.data(), k * sizeof(faiss::idx_t));
    
    // std::cout << "Final Results: " << std::endl;
    // for (int i = 0; i < k; i++) {
    //     std::cout << "simi[" << i << "] = " << simi[i] << ", idxi[" << "i" << "] = " << idxi[i] << std::endl;
    // }

}

void VLSMIndex::search_flatten_impl(const float* query,
                                faiss::idx_t k,
                                float* distances,
                                faiss::idx_t* labels,
                                std::vector<HIVF*> hivfs,
                                std::vector<IVFS*> ivfss,
                                std::vector<faiss::idx_t*> map_ids,
                                faiss::IndexIVFStats *stats) const 
{      
    if (hivfs.empty() && ivfss.empty()) {
        return;
    }

    const size_t dim = this->d;

    faiss::idx_t actual_scan_nonleaf = 0;
    faiss::idx_t actual_scan_leaf = 0;
    faiss::idx_t actual_scanobj = 0;

    // keep k nearest vectors
    using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
    float* simi = distances;
    faiss::idx_t* idxi = labels;

    float cur_maxDist = simi[0];

    // keep nprobe nearest leaf nodes
    std::vector<float>       simi_leaf(nprobe, HUGE_VALF);
    std::vector<faiss::idx_t> idxi_leaf(nprobe, -1);
    faiss::heap_heapify<HeapForL2>(nprobe, simi_leaf.data(), idxi_leaf.data());
    
    // priority queue for tree traversal
    /* <LB, node, coarse_d2, idx_id> for non-leaf nodes;
    <coarse_d2, node, LB, idx_id> for leaf nodes; */
    utils::MinDistanceHeapWithLBAndIndex stack; 
    if(!ivfss.empty()){
        for(size_t s=0; s<ivfss.size(); s++){
            const IVFS* src_ivf = ivfss[s];
            const faiss::IndexFlat* src_quantizer = dynamic_cast<const faiss::IndexFlat*>(src_ivf->quantizer_holder.get());
            
            std::vector<faiss::idx_t> keys(nprobe);
            std::vector<float> coarse_dis(nprobe);
            src_quantizer->search(1, query, nprobe, coarse_dis.data(), keys.data());

            for(size_t n=0; n<nprobe; n++){

                const faiss::idx_t list_no = keys[n];
                const size_t list_size = src_ivf->invlists->list_size(list_no);

                if (list_size == 0) continue;

                const float* center = reinterpret_cast<const float*>(src_quantizer->get_xb()) + list_no * dim;
                const faiss::idx_t* src_ids = src_ivf->invlists->get_ids(list_no);
                const float* src_codes = reinterpret_cast<const float*>(src_ivf->invlists->get_codes(list_no));
                const std::vector<float>* src_lambda = &(src_ivf->lambdas);
                const float* src_dists = src_ivf->dists_[list_no].data();
    
                auto* leafNode = new vlsm::IVFLeafNode(list_no, list_size, center,
                                                        src_ids, src_codes, src_dists, src_lambda);

                                                        
                float lambda = src_ivf->get_lambda_by_par(coarse_dis[n]);
                const float lower_lb = coarse_dis[n] * (1 - lambda * lambda);

                stack.emplace(coarse_dis[n], leafNode, lower_lb, s);
            }
        }
    }
    size_t idx_base = ivfss.size();
    if(!hivfs.empty()){
        for(size_t h=0; h<hivfs.size(); h++){
            stack.emplace(0.0, hivfs[h]->root.get(), HUGE_VALF, idx_base + h);
        }
    }
   
    size_t visited_leaf_nodes = 0;
    while (visited_leaf_nodes != nprobe && !stack.empty()) {
        vlsm::utils::DistanceNodeWithLBAndIndex cur_tuple = stack.top();
        stack.pop();

        IVFNode* cur_node = std::get<1>(cur_tuple);
        
        if (!cur_node) continue;

        if (cur_node->isLeaf()) 
        {
            
            visited_leaf_nodes++;

            size_t idx_id = std::get<3>(cur_tuple);
            faiss::idx_t* cur_idmaps = map_ids[idx_id];

            const IVFLeafNode* leaf = static_cast<const IVFLeafNode*>(cur_node);
            float coarse_d2 = std::get<0>(cur_tuple);
            float lower_lb = std::get<2>(cur_tuple);
            float lambda = -2.f;
            if(idx_id < idx_base){
                const IVFS* src_ivf = ivfss[idx_id];
                lambda = src_ivf->get_lambda_by_par(coarse_d2);
            }
            else{
                const HIVF* hivf = hivfs[idx_id-idx_base];
                lambda = hivf->get_lambda_by_par(cur_node, coarse_d2);
            }
            const size_t n_vecs = leaf->n_sub_element;
            
            if(lower_lb > cur_maxDist) continue;

            actual_scan_leaf++;
            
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
            actual_scanobj += vecn_num;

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

                if (dist < cur_maxDist) {
                    tmp_dists[n_tmp] = dist;
                    tmp_ids[n_tmp] = cur_idmaps[id];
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
        else 
        {
            // === Non-leaf node =====
            float lower_lb = std::get<0>(cur_tuple);
            
            if(lower_lb > cur_maxDist) continue;

            actual_scan_nonleaf++;

            size_t idx_id = std::get<3>(cur_tuple);
            const HIVF* hivf = hivfs[idx_id-idx_base];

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
                float lambda = hivf->get_lambda_by_par(cur_node, coarse_d2);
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
            
            // For non-leaf nodes, put lower_lb first
            if(!children[0]->isLeaf()){
                for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                    IVFNode* child = children[i];

                    if (i + PREFETCH_STEP_NONLEAF < ub_b_idx) {
                        _mm_prefetch((const char*)(children[i + PREFETCH_STEP_NONLEAF]->center_point), _MM_HINT_T0);
                    }

                    float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                    float child_lambda = hivf->get_lambda_by_par(child, child_coarse_d2);
                    float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                    stack.emplace(std::make_tuple(child_lower_lb, child, child_coarse_d2, idx_id));
                }
            }
            else{ // For leaf nodes, put query-to-center distance first
                for (size_t i = lb_b_idx; i < ub_b_idx; ++i) {
                    IVFNode* child = children[i];
                    float child_coarse_d2 = faiss::fvec_L2sqr(query, child->center_point, dim);
                    float child_lambda = hivf->get_lambda_by_par(child, child_coarse_d2);
                    float child_lower_lb = child_coarse_d2 * (1.0f - child_lambda * child_lambda);
                    stack.emplace(std::make_tuple(child_coarse_d2, child, child_lower_lb, idx_id));
                    // Maintain the current nearest nprobe leaf nodes
                    if (child_coarse_d2 < simi_leaf[0]) {
                        faiss::heap_replace_top<HeapForL2>(nprobe, simi_leaf.data(), 
                                                            idxi_leaf.data(), child_coarse_d2, child->node_id); 
                    }
                }
            }
        }
    }
    
    if (stats) {
        stats->nq           += 1;
        stats->nlist        += actual_scan_nonleaf + actual_scan_leaf;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->actual_scan_nonleaf += actual_scan_nonleaf;
        my_st->actual_scan_leaf    += actual_scan_leaf;  
    }

}

void VLSMIndex::save_index() const 
{

    std::string bin_path = index_dir + "/VLSM_BC" + std::to_string(buffer_capacity) + 
                                    "_NL" + std::to_string(n_levels) + 
                                    "_LC";
    for (size_t v : level_capacity) bin_path += std::to_string(v) + "_";
    bin_path += ".bin";
    
    std::ofstream ofs(bin_path, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open file for saving: " + bin_path);
    }

    // Save basic metadata
    /* ---------- 1. Metadata ---------- */
    ofs.write(reinterpret_cast<const char*>(&d),              sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&buffer_capacity),sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&src_nlist),       sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&n_levels),       sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&height),         sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&n_q),            sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&n_c),            sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&N),              sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&quantile),       sizeof(float));
    ofs.write(reinterpret_cast<const char*>(&n_q2),           sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&n_c2),           sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&N2),             sizeof(size_t));
    ofs.write(reinterpret_cast<const char*>(&quantile2),      sizeof(float));

    ofs.write(reinterpret_cast<const char*>(level_capacity.data()), n_levels * sizeof(size_t));

    size_t n_dir = index_dir.size();
    ofs.write(reinterpret_cast<const char*>(&n_dir), sizeof(size_t));

    ofs.write(index_dir.c_str(), n_dir);

    ofs.write(reinterpret_cast<const char*>(&faiss_metric),   sizeof(faiss::MetricType));

    // save buffer
    size_t buf_cnt = buffer.count;
    ofs.write(reinterpret_cast<const char*>(&buf_cnt), sizeof(size_t));
    if (buf_cnt > 0)
        ofs.write(reinterpret_cast<const char*>(buffer.map_ids.data()),
                    buf_cnt * sizeof(faiss::idx_t));


    // save levels
    for (int lvl = 0; lvl < n_levels; ++lvl) {
        const Level& level = *levels[lvl];

        size_t level_nlist = level.nlist;
        ofs.write(reinterpret_cast<const char*>(&level_nlist), sizeof(size_t));
            
        size_t ntotal = level.ntotal;
        ofs.write(reinterpret_cast<const char*>(&ntotal), sizeof(size_t));

        ofs.write(reinterpret_cast<const char*>(level.map_ids.data()), ntotal * sizeof(faiss::idx_t));
        
        // save ivf index
        auto minmax = std::minmax_element(level.map_ids.begin(), level.map_ids.end());

        if (auto* h = dynamic_cast<HIVF*>(level.index.get())){
            std::string index_type = "HIVF";
            ofs.write(index_type.c_str(), index_type.size());

            std::string ivf_path = index_dir + "/IVFCLIP_FromID" + std::to_string(*minmax.first) 
                                        + "To" + std::to_string(*minmax.second)  
                                        + "_nlist" + std::to_string(level_nlist)
                                        + "_N" + std::to_string(N)
                                        + "_quantile" + std::to_string(quantile) + ".bin";

            std::string hivf_path = index_dir + "/HIVFCLIP_FromID" + std::to_string(*minmax.first)
                                        + "To" + std::to_string(*minmax.second)  
                                        + "_nlist" + std::to_string(level_nlist)
                                        + "_height" + std::to_string(height)
                                        + "_N" + std::to_string(N2)
                                        + "_quantile" + std::to_string(quantile2) + ".bin";
                                        
            h->save_index(hivf_path, ivf_path);
        }
        else if (auto* s = dynamic_cast<IVFS*>(level.index.get())){
            std::string index_type = "IVFS";
            ofs.write(index_type.c_str(), index_type.size());

            std::string ivf_path = index_dir + "/IVFCLIP_FromID" + std::to_string(*minmax.first) 
                                        + "To" + std::to_string(*minmax.second)  
                                        + "_nlist" + std::to_string(level_nlist)
                                        + "_N" + std::to_string(N)
                                        + "_quantile" + std::to_string(quantile) + ".bin";
            s->save_index(ivf_path);
        }
        
    }
}

std::unique_ptr<VLSMIndex> VLSMIndex::load_index(const std::string& bin_path,
                                                const float* xb,
                                                faiss::idx_t nb)
{
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + bin_path);

    /* ---------- 1. Metadata ---------- */
    size_t d, bc, nl, ht, nq, nc, Nv, src_nlist;
    float qt, qt2;
    size_t nq2, nc2, N2v;
    faiss::MetricType mt;
    size_t dir_len = 0;
    ifs.read(reinterpret_cast<char*>(&d),         sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&bc),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&src_nlist), sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&nl),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&ht),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&nq),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&nc),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&Nv),        sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&qt),        sizeof(float));
    ifs.read(reinterpret_cast<char*>(&nq2),       sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&nc2),       sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&N2v),       sizeof(size_t));
    ifs.read(reinterpret_cast<char*>(&qt2),       sizeof(float));

    std::vector<size_t> level_capacity_;
    level_capacity_.resize(nl);
    ifs.read(reinterpret_cast<char*>(level_capacity_.data()), nl * sizeof(size_t));

    ifs.read(reinterpret_cast<char*>(&dir_len),   sizeof(size_t));
    std::string dir_buf(dir_len, '\0');
    ifs.read(dir_buf.data(), dir_len);
    ifs.read(reinterpret_cast<char*>(&mt),        sizeof(faiss::MetricType));

    /* ---------- 2. Reconstruct VLSMIndex + buffer ---------- */
    // std::cout << d << " " << dir_buf << " " << bc << " " << nl << " " << src_nlist << std::endl;
    // std::cout << level_capacity_[0] << " " << level_capacity_[1] << " " << level_capacity_[2] << std::endl;
    auto vlsm = std::make_unique<VLSMIndex>(d, dir_buf, bc, nl, src_nlist, level_capacity_, mt);
    vlsm->height   = ht;
    vlsm->n_q      = nq;  vlsm->n_c = nc;  vlsm->N = Nv;  vlsm->quantile = qt;
    vlsm->n_q2     = nq2; vlsm->n_c2 = nc2; vlsm->N2 = N2v; vlsm->quantile2 = qt2;

    /* ---------- 3. buffer map_ids ---------- */
    size_t buf_cnt = 0;
    ifs.read(reinterpret_cast<char*>(&buf_cnt), sizeof(size_t));
    size_t buffer_capacity = vlsm->buffer_capacity;
    std::vector<faiss::idx_t> buf_map_ids(buffer_capacity);
    if (buf_cnt > 0)
        ifs.read(reinterpret_cast<char*>(buf_map_ids.data()),
                 buf_cnt * sizeof(faiss::idx_t));
    
    vlsm->buffer.data.resize(buffer_capacity * d);
    for (size_t i = 0; i < buf_cnt; ++i)
        std::memcpy(vlsm->buffer.data.data() + i * d,
                    xb + buf_map_ids[i] * d,
                    d * sizeof(float));

    vlsm->buffer.count   = buf_cnt;
    vlsm->buffer.map_ids = std::move(buf_map_ids);


    /* ---------- 4. Restore id + vector data segment by segment ---------- */
    for (int lvl = 0; lvl < nl; ++lvl) {
        Level& level = *vlsm->levels[lvl];

        size_t level_nlist;
        ifs.read(reinterpret_cast<char*>(&level_nlist), sizeof(size_t));
        level.nlist = level_nlist;

        level.capacity = vlsm->level_capacity[lvl];

        size_t ntotal;
        ifs.read(reinterpret_cast<char*>(&ntotal), sizeof(size_t));
        level.ntotal = ntotal;

        if(ntotal == 0) continue;

        // std::vector<faiss::idx_t> ids(ntotal);
        level.map_ids.resize(ntotal);
        ifs.read(reinterpret_cast<char*>(level.map_ids.data()), ntotal * sizeof(faiss::idx_t));

        /* Restore vectors using external xb (order = internal 0...n-1) */
        std::vector<float> vecs(ntotal * d);
        for (size_t i = 0; i < ntotal; ++i)
            std::memcpy(vecs.data() + i * d,
                        xb + level.map_ids[i] * d,   // Get vector by global id
                        d * sizeof(float));

        /* Reconstruct index based on written "HIVF"/"IVFS" bytes */
        char type_buf[5] = {0};   // 4 characters + '\0'
        ifs.read(type_buf, 4);
        std::string idx_type(type_buf);

        auto minmax = std::minmax_element(level.map_ids.begin(), level.map_ids.end());

        std::string ivf_path = dir_buf + "/IVFCLIP_FromID" +
                                std::to_string(*minmax.first) + "To" +
                                std::to_string(*minmax.second) +
                                "_nlist" + std::to_string(level_nlist) +
                                "_N" + std::to_string(vlsm->N) +
                                "_quantile" + std::to_string(vlsm->quantile) + ".bin";

        if (idx_type == "HIVF") {

            std::string hivf_path = dir_buf + "/HIVFCLIP_FromID" +
                                    std::to_string(*minmax.first) + "To" +
                                    std::to_string(*minmax.second) +
                                    "_nlist" + std::to_string(level_nlist) +
                                    "_height" + std::to_string(vlsm->height) + 
                                    "_N" + std::to_string(vlsm->N2)
                                    + "_quantile" + std::to_string(vlsm->quantile2) + ".bin";

            auto hivf = vlsm::IndexHIVFCLIP::load_index(hivf_path, ivf_path, vecs.data(), ntotal);
            level.index = std::move(hivf);

        } else if (idx_type == "IVFS") {

            std::unique_ptr<faiss::IndexFlat> quantizer;
            auto ivfs = vlsm::IndexIVFCLIP::load_index(ivf_path, vecs.data(), ntotal);
            level.index = std::move(ivfs);

        } else {
            throw std::runtime_error("Unknown index type in file: " + idx_type);
        }
    }
    return vlsm;

}


}  // namespace vlsm
