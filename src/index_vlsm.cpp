#include "index_vlsm.h"
#include "level.h"
#include <iostream>
#include <algorithm>
#include <limits>

namespace vlsm {

using HIVF = vlsm::IndexHierarchyIVFFlat;
using IVFS = vlsm::IndexIVFFlatSorted;

void VLSMIndex::insert(const float* vec, faiss::idx_t vec_id) {
    buffer.add(vec, vec_id);
    if(buffer.full()){
        merge();
    }
}

void VLSMIndex::merge(){
    
    std::cout << "Start Merging..." << std::endl;

    // 找到合并到第几层
    size_t merge_level = get_merge_level();
    int ntotal = buffer.count;
    for(size_t l=0; l<merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        ntotal += cur_level->ntotal;
        std::cout << "Level " << l << ", data count = " << cur_level->ntotal << std::endl;
    }

    std::cout << "Get Merge Level =" << merge_level << ", data count = " << ntotal << std::endl;

    // 收集从 0 到第 merge_level 层的数据
    std::vector<float> collect_data(ntotal * d);
    std::vector<faiss::idx_t> collect_idx(ntotal);
    int offset = 0;
    for(size_t l=0; l<merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        if(cur_level->ntotal == 0)
            continue;
        cur_level->get_segment_data(collect_data.data() + offset * d, collect_idx.data() + offset);
        offset += cur_level->ntotal;
    }

    /*把buffer里的数据加载到最后*/
    std::memcpy(collect_data.data() + offset * d, buffer.data.data(), buffer.count * d * sizeof(float));
    std::memcpy(collect_idx.data() + offset, buffer.map_ids.data(), buffer.count * sizeof(faiss::idx_t));

    auto minmax = std::minmax_element(collect_idx.begin(), collect_idx.end());
    std::cout << "Get Merge dataID:" << *minmax.first << " to " << *minmax.second << std::endl;

    size_t nlist = merge_level == n_levels - 1? this->src_nlist : std::sqrt(ntotal);

    std::cout << "nlist = " << nlist << std::endl;

    vlsm::Level* cur_level = levels[merge_level].get();
    int seg_id = cur_level->count;

    std::cout << "Merge to (Level" << merge_level << ", seg" << seg_id << ")" << std::endl;

    std::unique_ptr<Segment> new_segment;
    std::string ivf_path = index_dir + "/IVFFlatSorted_FromID" + std::to_string(*minmax.first) 
                                            + "To" + std::to_string(*minmax.second)  
                                            + "_nlist" + std::to_string(nlist)
                                            + "_N" + std::to_string(N)
                                            + "_quantile" + std::to_string(quantile) + ".bin";
    if(ntotal > 100000){
        std::string hivf_path = index_dir + "/HIVFFlat_FromID" + std::to_string(*minmax.first)
                                            + "To" + std::to_string(*minmax.second)  
                                            + "_nlist" + std::to_string(nlist)
                                            + "_height" + std::to_string(height) + ".bin";
        new_segment = cur_level->create_segment(seg_id, collect_idx, 
                                    index_dir, hivf_path, ivf_path,
                                    ntotal, collect_data.data(), 
                                    nlist, height,
                                    n_q, n_c, N, quantile, 
                                    n_q2, n_c2, N2, quantile2);
    }
    else{
        new_segment = cur_level->create_segment(seg_id, collect_idx, 
                                     index_dir, ivf_path,
                                     ntotal, collect_data.data(), nlist,
                                     n_q, n_c, N, quantile);
    }
    
    // 当前层加入，前面层删除
    if (!new_segment || !new_segment->index)
        throw std::runtime_error("add_segment: null segment");
    cur_level->add_segment(std::move(new_segment));
    
    buffer.reset();
    for(size_t l = 0; l < merge_level; l++){
        vlsm::Level* cur_level = levels[l].get();
        cur_level->clear_segment();
    }

    std::cout << "-------------Current VLSM-----------------" << std::endl;
    std::cout << "Buffer has " << buffer.count << " data" << std::endl;
    std::cout << "Level 0 has " << levels[0]->count << "(" << levels[0]->segments.size() << ")" << "segment(s)" << std::endl;
    std::cout << "Level 1 has " << levels[1]->count << "(" << levels[1]->segments.size() << ")" << "segment(s)" << std::endl;
    std::cout << "Level 2 has " << levels[2]->count << "(" << levels[2]->segments.size() << ")" << "segment(s)" << std::endl;
    std::cout << "------------------------------------------" << std::endl;

}

size_t VLSMIndex::get_merge_level()
{
    for(size_t i=0; i<n_levels; i++){
        vlsm::Level* cur_level = levels[i].get();
        if(cur_level->count + 1 < cur_level->capacity){
            return i;
        }
    }
    return n_levels - 1;  
}

void VLSMIndex::set_nprobe(int nprobe1, int nprobe2){
    for (int l = 0; l < n_levels; l++) {
        vlsm::Level* cur_level = levels[l].get();
        for (const auto& seg : cur_level->segments) {
            if (auto* h = dynamic_cast<HIVF*>(seg->index.get()))
                h->nprobe = nprobe2;
            else if (auto* s = dynamic_cast<IVFS*>(seg->index.get()))
                s->nprobe = nprobe1;
            else
                throw std::runtime_error("Unknown IVF sub-class");
        }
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

     // 反过来搜索可以优先获得一个大的cur_maxDist
    for (int l = n_levels - 1; l >= 0; l--) {
    // for (int l = 0; l < n_levels; l++) {
        vlsm::Level* cur_level = levels[l].get();
        if(cur_level->count == 0)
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

void VLSMIndex::save_index() const 
{

    const std::string bin_path = index_dir + "/VLSM_BC" + std::to_string(buffer_capacity) + 
                                    "_NL" + std::to_string(n_levels) + 
                                    "_LC" + std::to_string(level_capacity) + ".bin";
    std::ofstream ofs(bin_path, std::ios::binary);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open file for saving: " + bin_path);
    }

    // 保存基本元信息
    /* ---------- 1. 元信息 ---------- */
    ofs.write(reinterpret_cast<const char*>(&d),              sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&buffer_capacity),sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&level_capacity), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&n_levels),       sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&height),         sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&n_q),            sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&n_c),            sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&N),              sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&quantile),       sizeof(float));
    ofs.write(reinterpret_cast<const char*>(&n_q2),           sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&n_c2),           sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&N2),             sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&quantile2),      sizeof(float));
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
        size_t n_seg = level.segments.size();
        ofs.write(reinterpret_cast<const char*>(&n_seg), sizeof(size_t));

        for (size_t s = 0; s < n_seg; ++s) {
            const Segment& seg = *level.segments[s];
            if (!level.segments[s]) {
                throw std::runtime_error("segments[" + std::to_string(s) + "] is null");
            }
            ofs.write(reinterpret_cast<const char*>(&seg.seg_id), sizeof(int));
            size_t n_id = seg.map_ids.size();
            ofs.write(reinterpret_cast<const char*>(&n_id), sizeof(size_t));
            ofs.write(reinterpret_cast<const char*>(seg.map_ids.data()),
                      n_id * sizeof(faiss::idx_t));
            // save ivf index
            auto minmax = std::minmax_element(seg.map_ids.begin(), seg.map_ids.end());

            if (auto* h = dynamic_cast<HIVF*>(seg.index.get())){
                std::string index_type = "HIVF";
                ofs.write(index_type.c_str(), index_type.size());
                size_t nlist = h->nlist;
                ofs.write(reinterpret_cast<const char*>(&nlist), sizeof(size_t));

                std::string ivf_path = index_dir + "/IVFFlatSorted_FromID" + std::to_string(*minmax.first) 
                                            + "To" + std::to_string(*minmax.second)  
                                            + "_nlist" + std::to_string(nlist)
                                            + "_N" + std::to_string(N)
                                            + "_quantile" + std::to_string(quantile) + ".bin";
                std::string hivf_path = index_dir + "/HIVFFlat_FromID" + std::to_string(*minmax.first)
                                            + "To" + std::to_string(*minmax.second)  
                                            + "_nlist" + std::to_string(nlist)
                                            + "_height" + std::to_string(height) + ".bin";
                h->save_index(hivf_path, ivf_path);
            }
            else if (auto* s = dynamic_cast<IVFS*>(seg.index.get())){
                std::string index_type = "IVFS";
                ofs.write(index_type.c_str(), index_type.size());
                size_t nlist = s->nlist;
                ofs.write(reinterpret_cast<const char*>(&nlist), sizeof(size_t));

                std::string ivf_path = index_dir + "/IVFFlatSorted_FromID" + std::to_string(*minmax.first) 
                                            + "To" + std::to_string(*minmax.second)  
                                            + "_nlist" + std::to_string(nlist)
                                            + "_N" + std::to_string(N)
                                            + "_quantile" + std::to_string(quantile) + ".bin";
                s->save_index(ivf_path);
            }
        }
    }
}

std::unique_ptr<VLSMIndex> VLSMIndex::load_index(const std::string& bin_path,
                                                const float* xb,
                                                faiss::idx_t nb)
{
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open " + bin_path);

    /* ---------- 1. 元信息 ---------- */
    int d, bc, lc, nl, ht, nq, nc, Nv;
    float qt, qt2;
    int nq2, nc2, N2v;
    faiss::MetricType mt;
    size_t dir_len = 0;
    ifs.read(reinterpret_cast<char*>(&d),         sizeof(int));
    ifs.read(reinterpret_cast<char*>(&bc),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&lc),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&nl),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&ht),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&nq),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&nc),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&Nv),        sizeof(int));
    ifs.read(reinterpret_cast<char*>(&qt),        sizeof(float));
    ifs.read(reinterpret_cast<char*>(&nq2),       sizeof(int));
    ifs.read(reinterpret_cast<char*>(&nc2),       sizeof(int));
    ifs.read(reinterpret_cast<char*>(&N2v),       sizeof(int));
    ifs.read(reinterpret_cast<char*>(&qt2),       sizeof(float));
    ifs.read(reinterpret_cast<char*>(&dir_len),   sizeof(size_t));
    std::string dir_buf(dir_len, '\0');
    ifs.read(dir_buf.data(), dir_len);
    ifs.read(reinterpret_cast<char*>(&mt),        sizeof(faiss::MetricType));

    /* ---------- 2. 重建 VLSMIndex + buffer ---------- */
    auto vlsm = std::make_unique<VLSMIndex>(d, dir_buf, bc, nl, lc, mt);
    vlsm->height   = ht;
    vlsm->n_q      = nq;  vlsm->n_c = nc;  vlsm->N = Nv;  vlsm->quantile = qt;
    vlsm->n_q2     = nq2; vlsm->n_c2 = nc2; vlsm->N2 = N2v; vlsm->quantile2 = qt2;

    /* ---------- 3. buffer map_ids ---------- */
    size_t buf_cnt = 0;
    ifs.read(reinterpret_cast<char*>(&buf_cnt), sizeof(size_t));
    std::vector<faiss::idx_t> buf_map_ids(buf_cnt);
    if (buf_cnt > 0)
        ifs.read(reinterpret_cast<char*>(buf_map_ids.data()),
                 buf_cnt * sizeof(faiss::idx_t));
    
    vlsm->buffer.data.resize(buf_cnt * d);
    for (size_t i = 0; i < buf_cnt; ++i)
        std::memcpy(vlsm->buffer.data.data() + i * d,
                    xb + buf_map_ids[i] * d,
                    d * sizeof(float));

    vlsm->buffer.count   = buf_cnt;
    vlsm->buffer.map_ids = std::move(buf_map_ids);


    /* ---------- 4. 逐段恢复 id + 向量数据 ---------- */
    for (int lvl = 0; lvl < nl; ++lvl) {
        Level& level = *vlsm->levels[lvl];
        size_t n_seg = 0;
        ifs.read(reinterpret_cast<char*>(&n_seg), sizeof(size_t));

        for (size_t s = 0; s < n_seg; ++s) {
            int seg_id;
            ifs.read(reinterpret_cast<char*>(&seg_id), sizeof(int));

            size_t n_id = 0;
            ifs.read(reinterpret_cast<char*>(&n_id), sizeof(size_t));
            std::vector<faiss::idx_t> ids(n_id);
            ifs.read(reinterpret_cast<char*>(ids.data()), n_id * sizeof(faiss::idx_t));

            /* 用外部 xb 恢复向量（顺序 = 内部 0…n-1） */
            std::vector<float> vecs(n_id * d);
            for (size_t i = 0; i < n_id; ++i)
                std::memcpy(vecs.data() + i * d,
                            xb + ids[i] * d,   // 按全局 id 取向量
                            d * sizeof(float));

            /* 根据写入的 "HIVF"/"IVFS" 字节重建索引 */
            char type_buf[5] = {0};   // 4 字符 + '\0'
            ifs.read(type_buf, 4);
            std::string idx_type(type_buf);

            size_t nlist = 0;
            ifs.read(reinterpret_cast<char*>(&nlist), sizeof(size_t));

            auto minmax = std::minmax_element(ids.begin(), ids.end());

            std::string ivf_path = dir_buf + "/IVFFlatSorted_FromID" +
                                   std::to_string(*minmax.first) + "To" +
                                   std::to_string(*minmax.second) +
                                   "_nlist" + std::to_string(nlist) +
                                   "_N" + std::to_string(vlsm->N) +
                                   "_quantile" + std::to_string(vlsm->quantile) + ".bin";

            std::unique_ptr<faiss::IndexIVFFlat> idx;
            if (idx_type == "HIVF") {
                std::string hivf_path = dir_buf + "/HIVFFlat_FromID" +
                                        std::to_string(*minmax.first) + "To" +
                                        std::to_string(*minmax.second) +
                                        "_nlist" + std::to_string(nlist) +
                                        "_height" + std::to_string(vlsm->height) + ".bin";
                idx = vlsm::IndexHierarchyIVFFlat::load_index(hivf_path, ivf_path, vecs.data(), n_id);
            } else if (idx_type == "IVFS") {
                std::unique_ptr<faiss::IndexFlat> quantizer;
                idx = vlsm::IndexIVFFlatSorted::load_index(ivf_path, vecs.data(), n_id);
            } else {
                throw std::runtime_error("Unknown index type in file: " + idx_type);
            }

            level.segments.emplace_back(std::make_unique<Segment>(seg_id, std::move(idx), std::move(ids)));
            level.count++;
            level.ntotal += n_id;
        }
    }
    return vlsm;

}


}  // namespace vlsm