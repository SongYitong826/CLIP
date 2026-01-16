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
#include <array>

namespace vlsm {

using HIVF = vlsm::IndexHIVFCLIP;
using IVFS = vlsm::IndexIVFCLIP;

void Level::buildHIVF(std::vector<faiss::idx_t> global_ids, 
                      int nb, const float* xb, size_t height,
                      int n_q, int n_c, int N, float quantile,
                      int n_q2, int n_c2, int N2, float quantile2)
{
    map_ids.insert(map_ids.end(), global_ids.begin(), global_ids.end());
    
    /* Whether retrain is needed: first time or hitting any threshold */
    const int future_ntotal = ntotal + nb;
    static const std::array<size_t, 3> thresholds = {
        static_cast<size_t>(capacity * 0.25),
        static_cast<size_t>(capacity * 0.50),
        static_cast<size_t>(capacity * 0.75)
    };
    bool need_retrain = !index;
    if (!need_retrain)
        for (size_t t : thresholds)
            if (ntotal < t && future_ntotal >= t) { need_retrain = true; break; }


    /* 3.1 Copy out existing vectors (if any) */
    std::vector<float> old_x;
    std::vector<faiss::idx_t> old_ids;
    if (index)                      // Not the first time, export old data first
    {    
        old_x.resize(ntotal * d);
        old_ids.resize(ntotal);
        auto* old_index = dynamic_cast<vlsm::HIVF*>(index.get());
        old_index->src_ivf->reconstruct_n(0, old_index->src_ivf->ntotal, old_x.data());
        old_ids.assign(map_ids.begin(), map_ids.begin() + ntotal);
    }

    /* 3.2 Combine into a complete training set */
    std::vector<float> train_x = std::move(old_x);
    std::vector<faiss::idx_t> train_ids = std::move(old_ids);
    train_x.insert(train_x.end(), xb, xb + nb * d);
    train_ids.insert(train_ids.end(), global_ids.begin(), global_ids.end());

    if (need_retrain)
    {
        /* 3.3 Rebuild index */
        auto hivf = std::make_unique<HIVF>(d, faiss_metric);

        std::cout << "[Level " << level << "] Starting re-training, ntotal="
                    << train_ids.size() << std::endl;
        hivf->buildIndex("", "", nlist, height, 
                        train_ids.size(), train_x.data(), 
                        n_q, n_c, N, quantile,
                        n_q2, n_c2, N2, quantile2);
        std::cout << "[Level " << level << "] Finishing retraining, nlist=" << nlist << std::endl;
        index = std::move(hivf);
    }
    else
    {
        auto* hivf = dynamic_cast<vlsm::HIVF*>(index.get());
        if (!hivf) throw std::runtime_error("dynamic_cast failed");
        std::cout << "[Level " << level << "] Incrementally Adding " << nb
                    << " data, ntotal=" << future_ntotal << std::endl;

        hivf->src_ivf->clear();      
        // hivf->src_ivf->add(train_ids.size(), train_x.data());
        hivf->src_ivf->merge_sort(train_ids.size(), train_x.data());
        hivf->src_ivf->compute_lambda_by_par(train_ids.size(), train_x.data(), n_q, n_c, N, quantile);
    }

    ntotal = future_ntotal;
    
}

void Level::buildIVFS(std::vector<faiss::idx_t> global_ids, 
                      int nb, const float* xb, 
                      int n_q, int n_c, int N, float quantile)
{
    map_ids.insert(map_ids.end(), global_ids.begin(), global_ids.end());
    
    /* Whether retrain is needed: first time or hitting any threshold */
    const int future_ntotal = ntotal + nb;
    static const std::array<int,3> thresholds = {
        static_cast<int>(capacity * 0.25),
        static_cast<int>(capacity * 0.50),
        static_cast<int>(capacity * 0.75)
    };
    bool need_retrain = !index;
    if (!need_retrain)
        for (int t : thresholds)
            if (ntotal < t && future_ntotal >= t) { need_retrain = true; break; }

    /* 3.1 Copy out existing vectors (if any) */
    std::vector<float> old_x;
    std::vector<faiss::idx_t> old_ids;
    if (index)                      // Not the first time, export old data first
    {    
        old_x.resize(ntotal * d);
        old_ids.resize(ntotal);
        index->reconstruct_n(0, ntotal, old_x.data());
        old_ids.assign(map_ids.begin(), map_ids.begin() + ntotal);
    }

    /* 3.2 Combine into a complete training set */
    std::vector<float> train_x = std::move(old_x);
    std::vector<faiss::idx_t> train_ids = std::move(old_ids);
    train_x.insert(train_x.end(), xb, xb + nb * d);
    train_ids.insert(train_ids.end(), global_ids.begin(), global_ids.end());

    if (need_retrain)
    {

        /* 3.3 Rebuild index */
        auto quantizer = std::make_unique<faiss::IndexFlatL2>(d);
        auto ivf = std::make_unique<vlsm::IVFS>(std::move(quantizer), d, nlist, faiss_metric);

        std::cout << "[Level " << level << "] Starting re-training, ntotal="
                    << train_ids.size() << std::endl;
        ivf->train(train_ids.size(), train_x.data());
        ivf->add(train_ids.size(), train_x.data());
        ivf->compute_lambda_by_par(train_ids.size(), train_x.data(),
                                    n_q, n_c, N, quantile);
        std::cout << "[Level " << level << "] Finishing retraining, nlist=" << nlist << std::endl;
        index = std::move(ivf);
    }
    else
    {
        auto* ivf = dynamic_cast<vlsm::IVFS*>(index.get());
        if (!ivf) throw std::runtime_error("dynamic_cast failed");

        std::cout << "[Level " << level << "] Incrementally Adding " << nb
                    << " data, ntotal=" << future_ntotal << std::endl;
        
        ivf->clear();
        // ivf->add(train_ids.size(), train_x.data());
        ivf->merge_sort(train_ids.size(), train_x.data());
        ivf->compute_lambda_by_par(train_ids.size(), train_x.data(), n_q, n_c, N, quantile);
    }

    ntotal = future_ntotal;
}

void Level::get_data(float* data, faiss::idx_t* data_ids) const
{ 
    if (!index || ntotal == 0)
        throw std::runtime_error("Level is empty!");
 
    if (auto* h = dynamic_cast<HIVF*>(index.get())){
        h->src_ivf->reconstruct_n(0, ntotal, data);
    }
    else if (auto* s = dynamic_cast<IVFS*>(index.get())){
        s->reconstruct_n(0, ntotal, data);
    }
       
    /* Global IDs */
    std::memcpy(data_ids, map_ids.data(), ntotal * sizeof(faiss::idx_t));    

}

void Level::search(const float* q, int k, float* distances, 
                    faiss::idx_t* labels, faiss::IndexIVFStats* stats) const 
{
    if (ntotal == 0 || k <= 0) return;

    if (auto* h = dynamic_cast<HIVF*>(index.get())){
        h->search_global(1, q, k, distances, labels, const_cast<faiss::idx_t*>(map_ids.data()), nullptr, stats);
    }
    else if (auto* s = dynamic_cast<IVFS*>(index.get())){
        s->search_global(1, q, k, distances, labels, const_cast<faiss::idx_t*>(map_ids.data()), nullptr, stats);
    }
}
    

}  // namespace vlsm