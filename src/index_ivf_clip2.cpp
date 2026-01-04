#include "index_ivf_clip2.h"
#include "utils/io.h"
#include "utils/utils.h"
#include <faiss/utils/Heap.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/IndexFlat.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <omp.h>
#include <numeric>
#include <iostream>
#include <fstream>
#include <cstdio>
#include <memory>
#include <iomanip>
#include <x86intrin.h>
#include <immintrin.h>
#include <random>
#include <unordered_set>

constexpr size_t PREFETCH_STEP = 8;   // Number of vectors to prefetch (try 4/8/16 to find the best)
constexpr size_t BATCH_SIZE = 8; 

#if defined(__GNUC__) || defined(__clang__)
#  define LIKELY(x)   __builtin_expect(!!(x), 1)
#  define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define LIKELY(x)   (x)
#  define UNLIKELY(x) (x)
#endif


namespace vlsm{

/* ---------- Constructor ---------- */
IndexIVFCLIP2::IndexIVFCLIP2(std::unique_ptr<faiss::Index> q,
                                       size_t d,
                                       size_t nlist,
                                       faiss::MetricType metric)
    : faiss::IndexIVFFlat(q.get(), d, nlist, metric),
      quantizer_holder(std::move(q)),
      dists_(nlist),
      N(5),
      lambdas(nlist),
      minDist(nlist, -1.f),
      step(nlist, -1.f)
      {
        this->own_fields = false;
      }

/* Override add (insert vectors into inverted lists), train is called directly to calculate cluster centers */
/* Quantize first -> store indices only -> sort indices -> bulk memcpy write, faster than writing directly during sorting */
void IndexIVFCLIP2::add(faiss::idx_t n, const float* x) {
    if (n == 0) return;

    /* ---------- 1. Pre-allocate buckets (store indices only) ---------- */
    std::vector<std::vector<uint32_t>> order_bucket(nlist); // Store IDs sorted by distance
    std::vector<std::vector<float>>    dis_bucket(nlist);
    for (size_t l = 0; l < nlist; ++l) {
        order_bucket[l].reserve(n / nlist + 256);
        dis_bucket[l].reserve(n / nlist + 256);
    }

    /* ====== Faiss OpenMP Detection ====== */
#ifdef _OPENMP
#  pragma message("OpenMP is ON in index_ivf_clip2.cpp")
    printf("Faiss compiled WITH OpenMP, max threads = %d\n", omp_get_max_threads());
#else
#  pragma message("OpenMP is OFF in index_ivf_clip2.cpp")
    printf("Faiss compiled WITHOUT OpenMP!\n");
#endif

    /* ====== OpenMP Parallel Partitioning ====== */
    const int nthread = std::min(omp_get_max_threads(), int(n / 1000 + 1));
    std::cout << "nthread:" << nthread << std::endl;

    /* Private buckets for each thread to avoid critical sections */
    std::vector<std::vector<std::vector<uint32_t>>> order_buf(nthread);
    std::vector<std::vector<std::vector<float>>>    dis_buf(nthread);
    for (int t = 0; t < nthread; ++t) {
        order_buf[t].resize(nlist);
        dis_buf[t].resize(nlist);
        for (size_t l = 0; l < nlist; ++l) {
            order_buf[t][l].reserve(n / nlist / nthread + 256);
            dis_buf[t][l].reserve(n / nlist / nthread + 256);
        }
    }

    #pragma omp parallel num_threads(nthread)
    {
        // std::ofstream log("thread_" + std::to_string(omp_get_thread_num()) + ".log");
       
        int  tid = omp_get_thread_num();
        faiss::idx_t i0 = (n * tid) / nthread;
        faiss::idx_t i1 = (n * (tid + 1)) / nthread;

        // log << "tid=" << tid << " i0=" << i0 << " i1=" << i1 << std::endl;

        std::vector<faiss::idx_t> list_no(1);
        std::vector<float>        dis(1);
        for (faiss::idx_t i = i0; i < i1; ++i) {
            // const faiss::IndexFlat *q = dynamic_cast<const faiss::IndexFlat*>(quantizer);
            quantizer_holder->search(1, x + i * d, 1, dis.data(), list_no.data());
            // if (metric_type == faiss::METRIC_INNER_PRODUCT)
            //     dis[0] = -dis[0];
            if (metric_type == faiss::METRIC_INNER_PRODUCT)
                dis[0] = -std::sqrt(dis[0]);
            else
                dis[0] = std::sqrt(dis[0]);
    
            size_t l = list_no[0];
            order_buf[tid][l].push_back(i);
            dis_buf[tid][l].push_back(dis[0]);
        }

        // log << "tid=" << tid << " finished normally" << std::endl;
    }


    /* ---------- 3. Data partitioning (no vector movement) ---------- */
    /* Single thread concatenates thread-local buckets into global buckets (lightweight pointer concatenation) */
    for (size_t l = 0; l < nlist; ++l) {
        size_t total = 0;
        for (int t = 0; t < nthread; ++t) total += order_buf[t][l].size();
        order_bucket[l].reserve(total);
        dis_bucket[l].reserve(total);
        for (int t = 0; t < nthread; ++t) {
            order_bucket[l].insert(order_bucket[l].end(),
                                   order_buf[t][l].begin(), order_buf[t][l].end());
            dis_bucket[l].insert(dis_bucket[l].end(),
                                 dis_buf[t][l].begin(), dis_buf[t][l].end());
        }
    }

    /* ---------- 4. Sort per list + continuous write ---------- */
    for (size_t l = 0; l < nlist; ++l) {
        size_t cnt = order_bucket[l].size();
        if (cnt == 0) continue;

        /* 4.1 Sort indices */
        std::vector<uint32_t> ord(cnt);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(),
                  [&](uint32_t a, uint32_t b) { return dis_bucket[l][a] < dis_bucket[l][b]; });

        /* 4.2 Allocate continuous blocks at once */
        std::vector<float> codes(cnt * d); // Allocate vector space, write vectors in sorted order
        std::vector<faiss::idx_t> ids(cnt);
        std::vector<float> sorted_dis(cnt);
        for (size_t j = 0; j < cnt; ++j) {
            uint32_t src = order_bucket[l][ord[j]];
            std::memcpy(codes.data() + j * d, x + src * d, d * sizeof(float));
            ids[j]        = src;              // Use sequence number here, can be replaced with external ID
            sorted_dis[j] = dis_bucket[l][ord[j]];
        }

        /* 4.3 Write into Faiss (one continuous memcpy) */
        invlists->add_entries(l, cnt, ids.data(),
                               reinterpret_cast<const uint8_t*>(codes.data()));


        /* 4.4 Save distance table (squared distances) */
        dists_[l].insert(dists_[l].end(), sorted_dis.begin(), sorted_dis.end());
    }

    ntotal += n;
}


void IndexIVFCLIP2::compute_lambda_by_par( int nq, /*query length*/
                                                const float* q, /*query*/
                                                int n_q, /*number of random queries*/
                                                int n_c, /*random data volume*/
                                                int N_, /*number of slices*/
                                                float quantile){
    if (ntotal == 0) return;

    N = N_;
    std::vector<std::vector<float>> non_monotonic(nlist);

    std::vector<faiss::idx_t> sqid;
    sqid.reserve(n_q);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<faiss::idx_t> dist(0,  nq - 1);
    for (int i = 0; i < n_q; ++i) 
        sqid.push_back(dist(rng));

    const faiss::IndexFlat* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get());
    const float* centroids = quant->get_xb();

    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));

    #pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (faiss::idx_t l = 0; l < nlist; ++l) {
        faiss::idx_t sz = invlists->list_size(l);
        if (sz == 0) continue;

        const float* c  = centroids + l * d;
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(l));
        const faiss::idx_t* ids = invlists->get_ids(l);

        using DistancePair = std::pair<float, float>; // (a^2, cos)
        std::vector<DistancePair> collect_pairs(n_q);

        for (faiss::idx_t qi = 0; qi < n_q; ++qi){
            int qid = sqid[qi];
            const float* q_val = q + qid * d;
            const float dist_qc = faiss::fvec_L2sqr(c, q_val, d);
            std::vector<float> cq(d);
            faiss::fvec_sub(d, q_val, c, cq.data());

            float gmax = -2.f;

            /* Random data */
            std::vector<faiss::idx_t> sid;
            int n_sample = std::min(n_c, (int)sz);
            sid.reserve(n_sample);
            std::mt19937 rng(12345 + l);
            std::uniform_int_distribution<faiss::idx_t> dist(0, sz - 1);
            for (int i = 0; i < n_sample; ++i) 
                sid.push_back(dist(rng));
      
            // std::vector<float> buf;
            // Reserve in advance to avoid repeated expansion
            for (faiss::idx_t pid = 0; pid < n_sample; ++pid) {
                int vid = ids[sid[pid]];
                if(qid == vid)
                    continue;
                const float* v = codes + sid[pid] * d;
                float cth = vlsm::utils::cos_theta_with_cq(c, q_val, v, d, cq.data());
                
                if (cth > gmax) gmax = cth;
            }
            collect_pairs[qi] = {dist_qc, gmax};
        } 
        
        std::sort(collect_pairs.begin(), collect_pairs.end(),
          [](const DistancePair &a, const DistancePair &b) {
              return a.first < b.first;
          });
        
        minDist[l] = collect_pairs[0].first;
        float maxDist = collect_pairs[collect_pairs.size()-1].first;
        lambdas[l].resize(N);
        non_monotonic[l].resize(N);
        step[l] = (maxDist - minDist[l]) / N;
        if (step[l] <= 1e-6) step[l] = 1e-6;
          
        /* ---------- Partitioning + Quantiles ---------- */
        const int64_t M = collect_pairs.size();
        if (M == 0) continue;        
        std::fill(lambdas[l].begin(), lambdas[l].end(), -2.0f);
    
        std::vector<std::vector<float>> buf(N);
        for (int64_t i = 0; i < M; ++i) {
            double pos = (collect_pairs[i].first - minDist[l]) / step[l];
            int b = (int)pos;                // Bucket ID
            if (b >= N) b = N - 1;
            buf[b].push_back(collect_pairs[i].second);
        }
    
        for (int b = 0; b < N; ++b) {
            auto &v = buf[b];
            if (v.empty()) {                 // Bucket is empty
                continue;
            }
            int64_t k = (int64_t)(quantile * (v.size() - 1));
            std::nth_element(v.begin(), v.begin() + k, v.end());
            lambdas[l][b] = v[k];
        }
    
        // Handle empty buckets
        if(buf[0].empty()){
            lambdas[l][0] = std::abs(lambdas[l][1] + 2.0f) < 1e-6 ? 1.0f : lambdas[l][1]; 
        }
        if(buf[N-1].empty()){
            lambdas[l][N-1] = std::abs(lambdas[l][N-2] + 2.0f) < 1e-6 ? 1.0f : lambdas[l][N-2]; 
        }
        for (int b = 1; b < N-1; ++b) {
            auto &v = buf[b];
            if (v.empty()) {  
                int non_empty_idx = b-1;
                while(std::abs(lambdas[l][non_empty_idx] + 2.0f) < 1e-6){
                    non_empty_idx--;
                }
                lambdas[l][b] = lambdas[l][non_empty_idx];    
            }
        }

        // Resolve lambda=0        
        float current_threshold = std::abs(lambdas[l][0]) < 1e-6 ? 1.0f : lambdas[l][0];
        for (int i = 0; i < N; i++) {
            if(std::abs(lambdas[l][i]) < 1e-6)
                lambdas[l][i] = current_threshold;
            else
                current_threshold = lambdas[l][i];
        }
        

        // for(int i=0; i<N; i++)
        //     non_monotonic[l][i] = lambdas[l][i];

        // float current_threshold = lambdas[l][N - 1];
        // for (int i = N - 2; i >= 0; --i) {
        //     if (lambdas[l][i] < current_threshold) {
        //         lambdas[l][i] = current_threshold;
        //     } else {
        //         current_threshold = lambdas[l][i];
        //     }
        // }
    }

    std::cout << "lambdas (non-monotonic): " << std::endl;
    int print_count = std::min(static_cast<size_t>(10), nlist);
    for(faiss::idx_t l = 0; l < print_count; ++l) {
        std::cout << "list_no: " << l << ", lambdas: ";
        for(int i=0; i<N; i++){
            // std::cout << std::fixed << std::setprecision(3) << non_monotonic[l][i] << ", ";
            std::cout << std::fixed << std::setprecision(3) << lambdas[l][i] << ", ";
        }
        std::cout << std::endl;
    }

    // std::cout << "lambdas (monotonic): " << std::endl;
    // for(faiss::idx_t l = 0; l < 20; ++l) {
    //     std::cout << "list_no: " << l << ", lambdas: ";
    //     for(int i=0; i<N; i++){
    //         std::cout << std::fixed << std::setprecision(3) << lambdas[l][i] << ", ";
    //     }
    //     std::cout << std::endl;
    // }
}

static inline bool cpu_has_avx512() {
    return __builtin_cpu_supports("avx512f");
}

#ifdef __AVX2__
#  pragma message("AVX2 macro is ON in index_ivf_clip2.cpp")
#else
#  pragma message("AVX2 macro is OFF in index_ivf_clip2.cpp")
#endif // __AVX2__

/* ---------- AVX512 ---------- */
#ifdef __AVX512F__
#  pragma message("AVX512F macro is ON in index_ivf_clip2.cpp")
#else
#  pragma message("AVX512F macro is OFF in index_ivf_clip2.cpp")
#endif // __AVX512F__


/* ===============================================================
 *  search_adaptive with adaptive nprobe
 * =============================================================== */
 void IndexIVFCLIP2::search_adaptive(
    faiss::idx_t n,                    // batch size
    const float *x,             // n×d query matrix
    faiss::idx_t k,                    // Top-k
    float *distances,           // out: n×k distances
    faiss::idx_t *labels,              // out: n×k IDs
    const faiss::IVFSearchParameters *params,
    faiss::IndexIVFStats *stats) const
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const faiss::IDSelector *sel   = params ? params->sel : nullptr;

    if (stats) stats->reset();
    int64_t actual_scanlist = 0, total_scanobj = 0, actual_scanobj = 0;

    /* Allocate buffer once, reuse outside threads */
    std::vector<faiss::idx_t> all_keys(n * nlist);
    std::vector<float> all_coarse(n * nlist);

    /* ========== 1. Batch coarse quantization ========== */
    quantizer_holder->search(n, x, nlist, all_coarse.data(), all_keys.data());

    /* ========== 2. Parallelize per query ========== */
#pragma omp parallel for reduction(+:actual_scanlist, total_scanobj, actual_scanobj) if(n>1)
    for (faiss::idx_t bi = 0; bi < n; ++bi)
    {
        const float *q      = x + bi * d;
        const float *coarse_dis = all_coarse.data() + bi * nlist;
        const faiss::idx_t *keys = all_keys.data() + bi * nlist;

        /* ----- 2.3 Initialize heap ----- */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        int64_t nscan_list = 0, nscan_totalobj = 0, nscan_actualobj = 0;
        
        float cur_maxDist = simi[0];

        // Calculate separately
        for (size_t ik = 0; ik < nprobe; ++ik){
            const size_t list_size = invlists->list_size(keys[ik]);
            nscan_totalobj += list_size;
        }

        /* ----- 2.4 lower_lb is also increasing, access inverted lists in ascending order of lower_lb ----- */
        for (int64_t ik = 0; ik < nlist; ++ik)
        {
            const faiss::idx_t list_no = keys[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);

            const float coarse_d2      = coarse_dis[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            // float lambda = this->get_lambda_by_par(coarse_d2);
            float lambda = this->get_lambda_by_par(list_no, coarse_d2);
            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
        
            if(lower_lb > cur_maxDist)
                break;
                // continue;
            
            nscan_list++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict dist_tab     = dists_[list_no].data();
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- Prefetch the first cache line ---------- */
           _mm_prefetch((const char*)dist_tab, _MM_HINT_T0);
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);

            /* ---------- Get data indices where lb <= cur_maxDist ---------- */
            const float center_b = lambda * coarse_d2_sqrt;
            int center_b_idx  = center_b <= dist_tab[0] ? 
                                        0 : std::upper_bound(dist_tab, 
                                                            dist_tab + list_size, 
                                                            center_b) - dist_tab;
            // std::cout << "nprobe: " << ik  << ", total_size: " << list_size << std::endl;
            // std::cout << "dist[0]: " << dist_tab[0] << ", dist[list_size-1]: " << dist_tab[list_size-1] << std::endl;
            // std::cout << "center_b: " << center_b << ", center_b_idx: " << center_b_idx << std::endl;

            int lb_b_idx = 0;
            int ub_b_idx = list_size;
            if(idxi[0] != -1) {
                const float D = cur_maxDist - lower_lb;
                if(UNLIKELY(D <= 0.f)) continue;
                const float D_sqrt = std::sqrt(D);
                const float lb_b = center_b - D_sqrt;
                const float ub_b = center_b + D_sqrt;

                lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                            lb_b) - dist_tab;
                ub_b_idx = ub_b >= dist_tab[list_size-1] ? list_size : 
                                                            std::upper_bound(dist_tab + center_b_idx, 
                                                            dist_tab + list_size,
                                                            ub_b) - dist_tab;         
            }

            // std::cout << "lb_b_idx: " << lb_b_idx << ", center_b_idx: " << center_b_idx << ", ub_b_idx: " << ub_b_idx << std::endl;
            // std::cout << "lb_b: " << lb_b << ", center_b: " << center_b << ", ub_b: " << ub_b << std::endl;
            // std::cout << std::endl;                             

            size_t vecn_num = (ub_b_idx - lb_b_idx);
            nscan_actualobj += vecn_num;
            
            for(size_t j = lb_b_idx; j < ub_b_idx; j++){ 

                if (j + PREFETCH_STEP < ub_b_idx) {
                    _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + PREFETCH_STEP), _MM_HINT_T0);
                }

                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 
                if (exact < cur_maxDist){ 
                    faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]); 
                    cur_maxDist = simi[0]; 
                } 
            
            }

        } // list loop

        /* Write back to global array */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + bi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + bi * k, idxi.data(),   k * sizeof(faiss::idx_t));

        actual_scanlist += nscan_list;
        total_scanobj  += nscan_totalobj;
        actual_scanobj += nscan_actualobj;

    } // batch loop

    /* ========== 3. Statistics ========== */
    if (stats) {
        stats->nq           += n;
        stats->nlist        += actual_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scanlist += nprobe;
        my_st->total_scanobj += total_scanobj;  
    }
}

void IndexIVFCLIP2::search_preassigned_origin(
    faiss::idx_t n,                    // [in] Number of query vectors (batch size)
    const float* x,                    // [in] Query vector matrix, size n x d, row-major
    faiss::idx_t k,                    // [in] Top-k return results
    const faiss::idx_t* keys,          // [in] n x nprobe inverted list IDs, row-major
    const float* coarse_dis,           // [in] n x nprobe squared distances from query to cluster centers, row-major (calculated in previous function)
    float* distances,                  // [out] n x k nearest distance array, row-major
    faiss::idx_t* labels,              // [out] n x k nearest vector IDs, row-major
    bool store_pairs,                  // [in] Whether to return (list_no, offset) as labels (usually false)
    const faiss::IVFSearchParameters* params, // [in] Can override nprobe/max_codes/sel etc., nullptr uses class members
    faiss::IndexIVFStats* stats               // [out] Statistics for scan volume, heap updates, etc., can be nullptr
    ) const 
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t total_scanobj = 0;

    /* ---------- Query-level parallelism ---------- */
    #pragma omp parallel for reduction(+ : total_scanlist, total_scanobj) if (n > 1)
    for (faiss::idx_t i = 0; i < n; ++i) {
        const float* q = x + i * d;
        const faiss::idx_t* key = keys + i * nprobe;
        const float* coarse_d = coarse_dis + i * nprobe;

        /* Unique heap per query */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t nscan_list = nprobe, nscan_totalobj = 0;

        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            const size_t list_size = invlists->list_size(list_no);
            nscan_totalobj += list_size;
        }

        /* ========= nprobe-level loop ========= */
        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- Prefetch the first cache line ---------- */
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);
 
            for(size_t j = 0; j < list_size; j++){ 
                if (j + PREFETCH_STEP < list_size) {
                    _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + PREFETCH_STEP), _MM_HINT_T0);
                }
                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 
                if (exact < cur_maxDist){ 
                    faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]); 
                    cur_maxDist = simi[0]; 
                } 
            }

        }  // nprobe over

        /* Write back results */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + i * k, idxi.data(), k * sizeof(faiss::idx_t));

        total_scanlist += nscan_list;
        total_scanobj  += nscan_totalobj;
    }  // omp over

    if (stats) {
        stats->nq           += n;
        stats->nlist        += total_scanlist;
        stats->ndis         += total_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scanlist += total_scanlist;
        my_st->total_scanobj += total_scanobj;  
    }
}


float IndexIVFCLIP2::get_lambda_by_par(int list_no, float coarse_d2) const{
    int idx = (int)((coarse_d2 - minDist[list_no]) / step[list_no]);
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    return this->lambdas[list_no][idx];
}


void IndexIVFCLIP2::search(
                        faiss::idx_t n,                    // batch size
                        const float *x,                    // n x d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n x k distances
                        faiss::idx_t *labels,              // out: n x k IDs
                        const faiss::IVFSearchParameters *params,
                        faiss::IndexIVFStats *stats) const
{
    std::vector<faiss::idx_t> keys(nprobe);
    std::vector<float> coarse_dis(nprobe);

    quantizer_holder->search(n, x, nprobe,
                            coarse_dis.data(), keys.data());

    search_preassigned(n, x, k, keys.data(), coarse_dis.data(),
                       distances, labels, false, nullptr, stats);
}

void IndexIVFCLIP2::search_origin(
                        faiss::idx_t n,                    // batch size
                        const float *x,                    // n x d query matrix
                        faiss::idx_t k,                    // Top-k
                        float *distances,                  // out: n x k distances
                        faiss::idx_t *labels,              // out: n x k IDs
                        const faiss::IVFSearchParameters *params,
                        faiss::IndexIVFStats *stats) const
{
    std::vector<faiss::idx_t> keys(nprobe);
    std::vector<float> coarse_dis(nprobe);

    quantizer_holder->search(n, x, nprobe,
                            coarse_dis.data(), keys.data());

    search_preassigned_origin(n, x, k, keys.data(), coarse_dis.data(),
                                distances, labels, false, nullptr, stats);
}

/* ---------- Override search_preassigned (lb up) ---------- */
void IndexIVFCLIP2::search_preassigned(
    faiss::idx_t n,                    // [in] Number of query vectors (batch size)
    const float* x,                    // [in] Query vector matrix, size n x d, row-major
    faiss::idx_t k,                    // [in] Top-k return results
    const faiss::idx_t* keys,          // [in] n x nprobe inverted list IDs, row-major
    const float* coarse_dis,           // [in] n x nprobe squared distances from query to cluster centers, row-major (calculated in previous function)
    float* distances,                  // [out] n x k nearest distance array, row-major
    faiss::idx_t* labels,              // [out] n x k nearest vector IDs, row-major
    bool store_pairs,                  // [in] Whether to return (list_no, offset) as labels (usually false)
    const faiss::IVFSearchParameters* params, // [in] Can override nprobe/max_codes/sel etc., nullptr uses class members
    faiss::IndexIVFStats* stats               // [out] Statistics for scan volume, heap updates, etc., can be nullptr
    ) const 
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t actual_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;

    /* ---------- Query-level parallelism ---------- */
    #pragma omp parallel for reduction(+ : total_scanlist, actual_scanlist, total_scanobj, actual_scanobj) if (n > 1)
    for (faiss::idx_t i = 0; i < n; ++i) {
        const float* q = x + i * d;
        const faiss::idx_t* key = keys + i * nprobe;
        const float* coarse_d = coarse_dis + i * nprobe;

        /* Unique heap per query */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t total_scanlist_i = nprobe, actual_scanlist_i = 0, total_scanobj_i = 0, actual_scanobj_i = 0;

        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            const size_t list_size = invlists->list_size(list_no);
            total_scanobj_i += list_size;
        }

        /* ========= nprobe-level loop ========= */
        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);

            const float coarse_d2      = coarse_d[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            float lambda = this->get_lambda_by_par((int)list_no, coarse_d2);

            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if(lower_lb > cur_maxDist)
                // break;
                continue;
            
            actual_scanlist_i++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict dist_tab     = dists_[list_no].data();
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- Prefetch the first cache line ---------- */
           _mm_prefetch((const char*)dist_tab, _MM_HINT_T0);
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);

            /* ---------- Get data indices where lb <= cur_maxDist ---------- */

            int lb_b_idx = 0;
            int ub_b_idx = list_size;
            if(idxi[0] != -1) {
                const float D = cur_maxDist - lower_lb;
                if(UNLIKELY(D <= 0.f)) continue;
                const float D_sqrt = std::sqrt(D);
                const float center_b = lambda * coarse_d2_sqrt;
                int center_b_idx  = center_b <= dist_tab[0] ? 
                                            0 : std::upper_bound(dist_tab, 
                                                                dist_tab + list_size, 
                                                                center_b) - dist_tab;
                const float lb_b = center_b - D_sqrt;
                const float ub_b = center_b + D_sqrt;
                lb_b_idx = lb_b <= 0 ? 0 : std::upper_bound(dist_tab, dist_tab + center_b_idx, 
                                                            lb_b) - dist_tab;
                ub_b_idx = ub_b >= dist_tab[list_size-1] ? list_size : 
                                                            std::upper_bound(dist_tab + center_b_idx, 
                                                            dist_tab + list_size,
                                                            ub_b) - dist_tab;         
            }
            
            size_t vecn_num = (ub_b_idx - lb_b_idx);
            actual_scanobj_i += vecn_num;

             // Batch update heap
             float tmp_dists[BATCH_SIZE];
             faiss::idx_t tmp_ids[BATCH_SIZE];
             int n_tmp = 0;
            
            for(size_t j = lb_b_idx; j < ub_b_idx; j++){ 

                if (j + PREFETCH_STEP < ub_b_idx) {
                    _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + PREFETCH_STEP), _MM_HINT_T0);
                }

                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 
                // if (exact < cur_maxDist){ 
                //     faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]); 
                //     cur_maxDist = simi[0]; 
                // } 
                
                if (exact < simi[0]) {
                    tmp_dists[n_tmp] = exact;
                    tmp_ids[n_tmp] = ids[j];
                    n_tmp++;
            
                    if (n_tmp == BATCH_SIZE) {
                        faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                                    tmp_dists, tmp_ids, n_tmp);
                        n_tmp = 0;
                        cur_maxDist = simi[0]; 
                    }
                }
            
            }

            if (n_tmp > 0) {
                faiss::heap_addn<HeapForL2>(k, simi.data(), idxi.data(),
                                            tmp_dists, tmp_ids, n_tmp);
                cur_maxDist = simi[0]; 
            }

        }  // nprobe over

        /* Write back results */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + i * k, idxi.data(), k * sizeof(faiss::idx_t));

        total_scanlist += total_scanlist_i;
        actual_scanlist += actual_scanlist_i;
        total_scanobj  += total_scanobj_i;
        actual_scanobj += actual_scanobj_i;
    }  // omp over

    if (stats) {
        stats->nq           += n;
        stats->nlist        += actual_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scanlist += total_scanlist;
        my_st->total_scanobj += total_scanobj;
    }
}


void IndexIVFCLIP2::save_index(const std::string& bin_path) const {
    FILE* f = std::fopen(bin_path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_index(): can not open " + bin_path);

    /* 1. Meta information */
    faiss::idx_t ncent = quantizer_holder->ntotal;

    // Auto-select version
    uint32_t version;
    if (d <= UINT32_MAX && nlist <= UINT32_MAX && ncent <= UINT32_MAX) {
        version = 2;
    } else {
        version = 3;
    }

    uint32_t q_type  = (metric_type == faiss::METRIC_INNER_PRODUCT) ? 1 : 0;
    vlsm::utils::_write(f, &version);
    vlsm::utils::_write(f, &q_type);

    if (version == 3) {
        // 64-bit storage
        size_t d64 = d;
        size_t nlist64 = nlist;
        faiss::idx_t ncent64 = ncent;
        vlsm::utils::_write(f, &d64);
        vlsm::utils::_write(f, &nlist64);
        vlsm::utils::_write(f, &ncent64);

        size_t N64 = N;
        // vlsm::utils::_write(f, &minDist);
        // vlsm::utils::_write(f, &maxDist);
        // vlsm::utils::_write(f, &step);
        // vlsm::utils::_write(f, lambdas.data(), N64);
        vlsm::utils::_write(f, &N64);
        vlsm::utils::_write(f, minDist.data(), nlist64);
        vlsm::utils::_write(f, step.data(), nlist64);
        for (size_t i = 0; i < nlist64; ++i) {
            vlsm::utils::_write(f, lambdas[i].data(), N64);
        }

    } else {
        // version=2, 32-bit storage
        uint32_t d32     = (uint32_t)d;
        uint32_t nlist32 = (uint32_t)nlist;
        uint32_t ncent32 = (uint32_t)ncent;
        vlsm::utils::_write(f, &d32);
        vlsm::utils::_write(f, &nlist32);
        vlsm::utils::_write(f, &ncent32);

        uint32_t N32 = (uint32_t)N;
        // vlsm::utils::_write(f, &minDist);
        // vlsm::utils::_write(f, &maxDist);
        // vlsm::utils::_write(f, &step);
        // vlsm::utils::_write(f, lambdas.data(), N32);
        vlsm::utils::_write(f, &N32);
        vlsm::utils::_write(f, minDist.data(), nlist32);
        vlsm::utils::_write(f, step.data(), nlist32);
        for (size_t i = 0; i < nlist32; ++i) {
            vlsm::utils::_write(f, lambdas[i].data(), N32);
        }

    }

    /* 2. quantizer centers (only nlist x d floats) */
    const float* centroids = nullptr;
    if (auto* flat = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get()))
        centroids = reinterpret_cast<const float*>(flat->get_xb());
    if (!centroids) throw std::runtime_error("quantizer is not IndexFlat");
    vlsm::utils::_write(f, centroids, ncent * d);

    /* 3. Inverted lists: only write list-size + ids + dists_ (no codes) */
    for (size_t i = 0; i < nlist; ++i) {
        size_t sz = invlists->list_size(i);
        vlsm::utils::_write(f, &sz);
        if (sz == 0) continue;

        const faiss::idx_t* ids = invlists->get_ids(i);
        vlsm::utils::_write(f, ids, sz);

        const float* dists = dists_[i].data();
        vlsm::utils::_write(f, dists, sz);
    }
    std::fclose(f);
    printf("save_index()  -> %s  done\n", bin_path.c_str());
}


std::unique_ptr<IndexIVFCLIP2>
IndexIVFCLIP2::load_index(const std::string& bin_path,
                               const float* xb,
                               faiss::idx_t nb_) {
    FILE* f = std::fopen(bin_path.c_str(), "rb");
    if (!f) throw std::runtime_error("load_index(): can not open " + bin_path);

    /* 1. Read meta information ------------------------------------------------*/
    uint32_t version, q_type;
    vlsm::utils::_read(f, &version);
    if (version != 2 && version != 3)
        throw std::runtime_error("load_index(): unsupported version");

    vlsm::utils::_read(f, &q_type);
    faiss::MetricType mt = (q_type == 1) ? faiss::METRIC_INNER_PRODUCT
                                         : faiss::METRIC_L2;

    size_t d_, nlist_, N_;
    faiss::idx_t ncent;
    std::vector<std::vector<float>> lambdas;
    // float minDist_, maxDist_, step_;
    std::vector<float> minDist_;
    std::vector<float> step_;


    if (version == 3) {
        vlsm::utils::_read(f, &d_);
        vlsm::utils::_read(f, &nlist_);
        vlsm::utils::_read(f, &ncent);

        vlsm::utils::_read(f, &N_);
        minDist_.resize(nlist_);
        vlsm::utils::_read(f, minDist_.data(), nlist_);
        step_.resize(nlist_);
        vlsm::utils::_read(f, step_.data(), nlist_);
        lambdas.resize(nlist_);
        for (size_t i = 0; i < nlist_; ++i) {
            lambdas[i].resize(N_);
            vlsm::utils::_read(f, lambdas[i].data(), N_);
        }

    } else {
        uint32_t d32, nlist32, ncent32, N32;
        vlsm::utils::_read(f, &d32);      d_ = d32;
        vlsm::utils::_read(f, &nlist32);  nlist_ = nlist32;
        vlsm::utils::_read(f, &ncent32);  ncent = ncent32;
        
        vlsm::utils::_read(f, &N32);  N_ = N32;
        minDist_.resize(nlist32);
        vlsm::utils::_read(f, minDist_.data(), nlist32);
        step_.resize(nlist32);
        vlsm::utils::_read(f, step_.data(), nlist32);
        lambdas.resize(nlist32);
        for (size_t i = 0; i < nlist32; ++i) {
            lambdas[i].resize(N_);
            vlsm::utils::_read(f, lambdas[i].data(), N_);
        }

    }

    printf("load_index(): version=%u, d_=%zu, nlist_=%zu, ncent=%lld\n",
           version, d_, nlist_, (long long)ncent);
    printf("lambdas: ");
    // for (size_t i = 0; i < std::min(size_t(nlist_), lambdas.size()); i++)
    //     printf("%.3f ", lambdas[i]);
    // if (lambdas.size() > 20) printf("... total %zu items\n", lambdas.size());
    // else printf("\n");
    for (size_t i = 0; i < 20; ++i) {
        printf("list[%zu]: ", i);
        for (size_t j = 0; j < std::min<size_t>(5, lambdas[i].size()); ++j)
            printf("%.3f ", lambdas[i][j]);
        if (lambdas[i].size() > 5) printf("...");
        printf("\n");
    }
    

    /* 2. Sanity check ----------------------------------------------*/
    constexpr size_t MAX_CENT = 1ULL << 30;   // 1G centers
    if (ncent > MAX_CENT || d_ > 65536 || ncent <= 0 || d_ == 0)
        throw std::runtime_error("load_index(): ncent/d_ looks insane");

    /* 3. Rebuild quantizer ------------------------------------------*/
    std::vector<float> centroids(ncent * d_);
    vlsm::utils::_read(f, centroids.data(), ncent * d_);

    auto quantizer = std::make_unique<faiss::IndexFlat>(d_, mt);
    quantizer->add(ncent, centroids.data());

    /* 4. Create new empty index ----------------------------------------------*/
    auto* idx = new IndexIVFCLIP2(std::move(quantizer), d_, nlist_, mt);
    idx->lambdas = std::move(lambdas);
    idx->dists_.resize(nlist_);
    idx->code_size = d_ * sizeof(float);
    // idx->minDist = minDist_;
    // idx->maxDist = maxDist_;
    // idx->step = step_;
    idx->minDist = std::move(minDist_);
    idx->step = std::move(step_);
    idx->N = N_;

    /* 5. Inverted list recovery --------------------------------------------*/
    for (size_t i = 0; i < nlist_; ++i) {
        size_t sz;
        vlsm::utils::_read(f, &sz);
        if (std::feof(f)) throw std::runtime_error("unexpected EOF");

        if (sz == 0) continue;

        std::vector<faiss::idx_t> ids(sz);
        vlsm::utils::_read(f, ids.data(), sz);

        idx->dists_[i].resize(sz);
        std::vector<float> dis_buf(sz);           
        vlsm::utils::_read(f, dis_buf.data(), sz);
        // std::vector<float> dists_i = idx->dists_[i];
        std::copy(dis_buf.begin(), dis_buf.end(), idx->dists_[i].begin());
        

        std::vector<uint8_t> codes(sz * idx->code_size);
        for (size_t j = 0; j < sz; ++j) {
            faiss::idx_t id = ids[j];
            if (id < 0 || id >= nb_)
                throw std::runtime_error("id out of range");
            std::memcpy(codes.data() + j * idx->code_size,
                        reinterpret_cast<const uint8_t*>(xb + id * d_),
                        idx->code_size);
        }
        idx->invlists->add_entries(i, sz, ids.data(), codes.data());
    }

    idx->ntotal = idx->invlists->compute_ntotal();
    std::fclose(f);

    printf("load_index()  -> %s  done   ntotal=%zd\n",
            bin_path.c_str(), idx->ntotal);

    return std::unique_ptr<IndexIVFCLIP2>(idx);
}

}