#include "index_ivfflat_sorted.h"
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

constexpr size_t PREFETCH_STEP = 8;   // 预取多少个向量（尝试 4/8/16 找最佳）

/* ---------- 工具宏 ---------- */
#if defined(__GNUC__) || defined(__clang__)
#  define LIKELY(x)   __builtin_expect(!!(x), 1)
#  define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define LIKELY(x)   (x)
#  define UNLIKELY(x) (x)
#endif

// #ifdef FAISS_USE_AVX2
//     #  pragma message("Faiss AVX2 ON")
// #else
//     #  pragma message("Faiss AVX2 OFF")
// #endif

// #ifdef FAISS_USE_AVX512
//     #  pragma message("Faiss AVX512 ON")
// #else
//     #  pragma message("Faiss AVX512 OFF")
// #endif


namespace vlsm{

/* ---------- 构造 ---------- */
IndexIVFFlatSorted::IndexIVFFlatSorted(faiss::Index* quantizer,
                                       size_t d,
                                       size_t nlist,
                                       faiss::MetricType metric)
    : faiss::IndexIVFFlat(quantizer, d, nlist, metric),
      dists_(nlist),
      lambdas(nlist, -0.f) {}

/* 重写 add 即可（把向量插进倒排表），train 直接调用算聚类中心 */
/* 先量化→只存索引→排序索引→整块 memcpy 写, 比排序的时候直接写要快 */
void IndexIVFFlatSorted::add(faiss::idx_t n, const float* x) {
    if (n == 0) return;

    /* ---------- 1. 预分配桶（只存索引） ---------- */
    std::vector<std::vector<uint32_t>> order_bucket(nlist); // 存一下按照距离排序后的id
    std::vector<std::vector<float>>    dis_bucket(nlist);
    for (size_t l = 0; l < nlist; ++l) {
        order_bucket[l].reserve(n / nlist + 256);
        dis_bucket[l].reserve(n / nlist + 256);
    }

    /* ====== Faiss OpenMP 探测 ====== */
#ifdef _OPENMP
#  pragma message("OpenMP is ON in index_ivfflat_sorted.cpp")
    printf("Faiss compiled WITH OpenMP, max threads = %d\n", omp_get_max_threads());
#else
#  pragma message("OpenMP is OFF in index_ivfflat_sorted.cpp")
    printf("Faiss compiled WITHOUT OpenMP!\n");
#endif

    /* ====== OpenMP 并行分块 ====== */
    const int nthread = std::min(omp_get_max_threads(), int(n / 1000 + 1));
    std::cout << "nthread:" << nthread << std::endl;

    /* 每个线程私有桶，避免临界区 */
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
            const faiss::IndexFlat *q = dynamic_cast<const faiss::IndexFlat*>(quantizer);
            quantizer->search(1, x + i * d, 1, dis.data(), list_no.data());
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


    /* ---------- 3. 数据分桶（不搬向量） ---------- */
    /* 单线程把各线程桶拼接成全局桶（轻量指针拼接） */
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

    /* ---------- 4. 逐 list 排序 + 连续写 ---------- */
    for (size_t l = 0; l < nlist; ++l) {
        size_t cnt = order_bucket[l].size();
        if (cnt == 0) continue;

        /* 4.1 对索引排序 */
        std::vector<uint32_t> ord(cnt);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(),
                  [&](uint32_t a, uint32_t b) { return dis_bucket[l][a] < dis_bucket[l][b]; });

        /* 4.2 一次性分配连续块 */
        std::vector<float> codes(cnt * d); // 分配向量空间，按照排序写入向量
        std::vector<faiss::idx_t> ids(cnt);
        std::vector<float> sorted_dis(cnt);
        for (size_t j = 0; j < cnt; ++j) {
            uint32_t src = order_bucket[l][ord[j]];
            std::memcpy(codes.data() + j * d, x + src * d, d * sizeof(float));
            ids[j]        = src;              // 这里用序号，可换成外部 id
            sorted_dis[j] = dis_bucket[l][ord[j]];
        }

        /* 4.3 写进 Faiss（一次连续 memcpy） */
        invlists->add_entries(l, cnt, ids.data(),
                               reinterpret_cast<const uint8_t*>(codes.data()));


        /* 4.4 保存距离表（距离的平方） */
        dists_[l].insert(dists_[l].end(), sorted_dis.begin(), sorted_dis.end());
    }

    ntotal += n;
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
    constexpr float eps = 1e-8f;
    if (norm_cq < eps || norm_cv < eps || std::abs(norm_cq - norm_cv) < eps) {
        return 0.f;
    }
    // if (norm_cq < eps || norm_cv < eps) {
    //     return 0.f;
    // }
    return faiss::fvec_inner_product(cq.data(), cv.data(), d) / std::sqrt(norm_cq * norm_cv);
}

inline float cos_theta_with_cq(const float* c,
                               const float* q,
                               const float* v,
                               int d, const float* cq)
{

    std::vector<float> cv(d);
    faiss::fvec_sub(d, v, c, cv.data());

    float norm_cq = faiss::fvec_norm_L2sqr(cq, d);
    float norm_cv = faiss::fvec_norm_L2sqr(cv.data(), d);
    constexpr float eps = 1e-8f;
    if (norm_cq < eps || norm_cv < eps || std::abs(norm_cq - norm_cv) < eps) {
        return 0.f;
    }
    // if (norm_cq < eps || norm_cv < eps) {
    //     return 0.f;
    // }
    return faiss::fvec_inner_product(cq, cv.data(), d) / std::sqrt(norm_cq * norm_cv);
}

void IndexIVFFlatSorted::compute_lambda(faiss::idx_t nq, const float* q)
{
    lambdas.assign(nlist, -1.f);
    const faiss::IndexFlat* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer);
    const float* centroids = quant->get_xb();

    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));

    #pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (faiss::idx_t l = 0; l < nlist; ++l) {
        faiss::idx_t sz = invlists->list_size(l);
        if (sz == 0) continue;

        const float* c  = centroids + l * d;
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(l));

        float gmax = -2.f;
        /* 全部点，不采样 */
        for (faiss::idx_t qi = 0; qi < nq; ++qi)
        {
            const float* q_val = q + qi * d;
            const float dist_qc = faiss::fvec_L2sqr(c, q_val, d);
            std::vector<float> cq(d);
            faiss::fvec_sub(d, q_val, c, cq.data());

            for (faiss::idx_t pid = 0; pid < sz; ++pid) {
                const float* v = codes + pid * d;
                float cth = cos_theta_with_cq(c, q_val, v, d, cq.data());
                if (cth > gmax) gmax = cth;
            }
        }
        lambdas[l] = gmax;
    }
}

void IndexIVFFlatSorted::compute_lambda_quantile(faiss::idx_t nq, const float* q, float ratio)
{
    lambdas.assign(nlist, -1.f);
    const faiss::IndexFlat* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer);
    const float* centroids = quant->get_xb();

    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));

    #pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (faiss::idx_t l = 0; l < nlist; ++l) {
        faiss::idx_t sz = invlists->list_size(l);
        if (sz == 0) continue;

        const float* c  = centroids + l * d;
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(l));

        /* 1. 收集所有 cos_theta 值 */
        std::vector<float> buf;
        buf.reserve(sz * nq);          // 提前 reserve，避免反复扩容
        for (faiss::idx_t qi = 0; qi < nq; ++qi){
            const float* q_val = q + qi * d;
            const float dist_qc = faiss::fvec_L2sqr(c, q_val, d);
            std::vector<float> cq(d);
            faiss::fvec_sub(d, q_val, c, cq.data());

            for (faiss::idx_t pid = 0; pid < sz; ++pid) {
                const float* v = codes + pid * d;
                buf.push_back(cos_theta_with_cq(c, q_val, v, d, cq.data()));
            }
        }

        /* 2. 取分位数 */
        std::sort(buf.begin(), buf.end());
        // size_t k = static_cast<size_t>(buf.size() * ratio + 0.5);
        // if (k >= buf.size()) k = buf.size() - 1;
        // std::nth_element(buf.begin(), buf.begin() + k, buf.end());   // O(N)
        lambdas[l] = buf[buf.size()-2];
    }
}

/* ---------- 2. 随机点入口 ---------- */
void IndexIVFFlatSorted::compute_lambda_rand(int n_samples)
{
    if (ntotal == 0) return;
    /* 1. 全局随机下标 */
    std::vector<faiss::idx_t> sid;
    sid.reserve(n_samples);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<faiss::idx_t> dist(0, ntotal - 1);
    for (int i = 0; i < n_samples; ++i) 
        sid.push_back(dist(rng));

    /* 2. 把对应向量拷出来 */
    std::vector<float> queries(n_samples * d);
    #pragma omp parallel for
    for (int i = 0; i < n_samples; ++i) {
        faiss::idx_t offset = sid[i];
        // 快速定位：list_no + 内部偏移
        faiss::idx_t li = 0, off = 0;
        for (; li < nlist; ++li) {
            faiss::idx_t sz = invlists->list_size(li);
            if (off + sz > offset) { offset -= off; break; }
            off += sz;
        }
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(li));
        std::memcpy(queries.data() + i * d, codes + offset * d, d * sizeof(float));
    }

    // compute_lambda(n_samples, queries.data());
    compute_lambda_quantile(n_samples, queries.data(), 0.999999);
    // /* ===== 新增：打印 lambdas ===== */
    // fprintf(stderr, "DEBUG lambdas[%zd]: ", nlist);
    // for (size_t i = 0; i < nlist; ++i)
    //     fprintf(stderr, "%.4f ", lambdas[i]);
    // fprintf(stderr, "\n");
}


void IndexIVFFlatSorted::compute_lambda_by_par( int nq, /*query 的长度*/
                                                const float* q, /*query*/
                                                int n_q, /*随机 query 数量*/
                                                int n_c, /*随机数据量*/
                                                int N_, /*分片数量*/
                                                float quantile){
    if (ntotal == 0) return;

    std::vector<faiss::idx_t> sqid;
    sqid.reserve(n_q);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<faiss::idx_t> dist(0,  nq - 1);
    for (int i = 0; i < n_q; ++i) 
        sqid.push_back(dist(rng));
    
    using DistancePair = std::pair<float, float>; // (a^2, cos)
    std::vector<DistancePair> collect_pairs(nlist * n_q);

    const faiss::IndexFlat* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer);
    const float* centroids = quant->get_xb();

    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));

    #pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (faiss::idx_t l = 0; l < nlist; ++l) {
        faiss::idx_t sz = invlists->list_size(l);
        if (sz == 0) continue;

        const float* c  = centroids + l * d;
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(l));
        const faiss::idx_t* ids = invlists->get_ids(l);

        for (faiss::idx_t qi = 0; qi < n_q; ++qi){

            int qid = sqid[qi];
            const float* q_val = q + qid * d;
            const float dist_qc = faiss::fvec_L2sqr(c, q_val, d);
            std::vector<float> cq(d);
            faiss::fvec_sub(d, q_val, c, cq.data());

            float gmax = -2.f;

            /* 随机数据 */
            std::vector<faiss::idx_t> sid;
            int n_sample = std::min(n_c, (int)sz);
            sid.reserve(n_sample);
            std::mt19937 rng(12345);
            std::uniform_int_distribution<faiss::idx_t> dist(0, sz - 1);
            for (int i = 0; i < n_sample; ++i) 
                sid.push_back(dist(rng));
      
            // std::vector<float> buf;
            // buf.reserve(n_sample);          // 提前 reserve，避免反复扩容
            for (faiss::idx_t pid = 0; pid < n_sample; ++pid) {
                int vid = ids[sid[pid]];
                if(qid == vid)
                    continue;
                const float* v = codes + sid[pid] * d;
                float cth = cos_theta_with_cq(c, q_val, v, d, cq.data());
                // if(std::abs(cth - 1.f) < 1e-8){
                //     std::cout << "qid: " << qid << ", vid:" << vid << ", cid: " << l  << ", cos: " << cth << std::endl;
                    
                //     std::vector<float> cv(d);
                //     faiss::fvec_sub(d, v, c, cv.data());
                //     float norm_cq = faiss::fvec_norm_L2sqr(cq.data(), d);
                //     float norm_cv = faiss::fvec_norm_L2sqr(cv.data(), d);
                //     std::cout << "norm_cq: " << norm_cq << ", norm_cv:" << norm_cv << std::endl;
                //     std::cout << "inner_product:" << faiss::fvec_inner_product(cq.data(), cv.data(), d) << std::endl;
                // }
                if (cth > gmax) gmax = cth;
                // buf.push_back(cos_theta_with_cq(c, q_val, v, d, cq.data()));
            }

            collect_pairs[l * n_q + qi] = {dist_qc, gmax};
            // std::sort(buf.begin(), buf.end());
            // collect_pairs[l * n_q + qi] = {dist_qc, buf[buf.size()-2]};
        } 
    }

    std::sort(collect_pairs.begin(), collect_pairs.end(),
          [](const DistancePair &a, const DistancePair &b) {
              return a.first < b.first;
          });
    
    // /* ===== 新增：打印 collect_pairs ===== */
    // fprintf(stderr, "collect_pairs: ");
    // for (size_t i = 0; i < collect_pairs.size(); ++i){
    //     if(collect_pairs[i].second >= 0.9999f)
    //         fprintf(stderr, "(%.4f, %.4f)", collect_pairs[i].first, collect_pairs[i].second);
    // }
    // fprintf(stderr, "\n");

    N = N_;
    minDist = collect_pairs[0].first;
    maxDist = collect_pairs[collect_pairs.size()-1].first;
    lambdas.resize(N);
    step = (maxDist - minDist) / N;
    if (step <= 1e-6) step = 1e-6;
    
    /* ---------- 分桶 + 分位数 ---------- */
    const int64_t M = collect_pairs.size();
    if (M == 0) { 
        return;
    }
    std::fill(lambdas.begin(), lambdas.end(), -2.0f);

    std::vector<std::vector<float>> buf(N);
    for (int64_t i = 0; i < M; ++i) {
        double pos = (collect_pairs[i].first - minDist) / step;
        int b = (int)pos;                // 桶编号
        if (b >= N) b = N - 1;
        buf[b].push_back(collect_pairs[i].second);
    }

    // const double quantile = 0.9999;
    for (int b = 0; b < N; ++b) {
        auto &v = buf[b];
        if (v.empty()) {                 // 桶为空
            continue;
        }
        int64_t k = (int64_t)(quantile * (v.size() - 1));
        std::nth_element(v.begin(),
                         v.begin() + k,
                         v.end());
        lambdas[b] = v[k];
    }

    // 处理空桶
    if(buf[0].empty()){
        lambdas[0] = std::abs(lambdas[1] - 2.0f) < 1e-6 ? 1.0f : lambdas[1]; 
    }
    if(buf[N-1].empty()){
        lambdas[N-1] = std::abs(lambdas[N-2] - 2.0f) < 1e-6 ? 1.0f : lambdas[N-2]; 
    }
    for (int b = 1; b < N-1; ++b) {
        auto &v = buf[b];
        if (v.empty()) {  
            int non_empty_idx = b-1;
            while(std::abs(lambdas[non_empty_idx] - 2.0f) < 1e-6){
                non_empty_idx--;
            }
            lambdas[b] = lambdas[non_empty_idx];    
        }
    }

    // /* ---------- 新增：打印每个分片 [0.9999 分位, 最大值] ---------- */
    // fprintf(stderr, "\n==== 每个分片 0.9999 分位 → 最大值 ====\n");
    // for (int b = 0; b < N; ++b) {
    //     auto &v = buf[b];
    //     if (v.empty()) {
    //         fprintf(stderr, "bucket %3d : empty! get-%.6f\n", b, lambdas[b]);
    //         continue;
    //     }
    //     /* 先求 0.9999 分位 */
    //     int64_t k = (int64_t)(quantile * (v.size() - 1));
    //     std::nth_element(v.begin(), v.begin() + k, v.end());
    //     float q9999 = v[k];
    //     /* 再求最大值 */
    //     float vmax = *std::max_element(v.begin(), v.end());
    //     fprintf(stderr, "bucket %3d : [%.6f , %.6f]  (count=%zu)\n",
    //             b, q9999, vmax, v.size());
    // }
    // fprintf(stderr, "========================================\n");

    std::cout << "lambdas: ";
    for(int i=0; i<N; i++){
        std::cout << std::fixed << std::setprecision(3) << lambdas[i] << ", ";
    }
    std::cout << std::endl;

    // 改成单调递增的
    for (int b = N - 2; b >= 0; --b) {
        if (lambdas[b] >= lambdas[b + 1]) 
            continue;
        // 否则 lambdas[b] <= lambdas[b+1] ，需要抬升前面一段
        float floor = (b == 0 ? lambdas[b + 1]      // 前面没数据了，就用后面的数据
                              : lambdas[b - 1]); // 用“前面一个”当底线
        for (int i = 0; i <= b; ++i)
            if (lambdas[i] < floor)
                lambdas[i] = floor;
    }

    std::cout << "lambdas (monotonic): ";
    for(int i=0; i<N; i++){
        std::cout << std::fixed << std::setprecision(3) << lambdas[i] << ", ";
    }
    std::cout << std::endl;


}


static inline bool cpu_has_avx512() {
    return __builtin_cpu_supports("avx512f");
}

#ifdef __AVX2__
#  pragma message("AVX2 macro is ON in index_ivfflat_sorted.cpp")
#else
#  pragma message("AVX2 macro is OFF in index_ivfflat_sorted.cpp")
#endif // __AVX2__

/* ---------- AVX512 ---------- */
#ifdef __AVX512F__
#  pragma message("AVX512F macro is ON in index_ivfflat_sorted.cpp")
/* 一次性处理 16 个距离，返回满足 lower<=heap0 的个数 */
static int simd_lower_bound_batch(const float* dist_tab,
                                    float coarse_d2,
                                    float coarse_d2_sqrt,
                                    float lambda,
                                    float heap0,
                                    const faiss::idx_t* ids_in)
{
    const __m512 v_sj      = _mm512_loadu_ps(dist_tab);
    const __m512 v_cq      = _mm512_set1_ps(coarse_d2);
    const __m512 v_sqrt_cq = _mm512_set1_ps(coarse_d2_sqrt);
    const __m512 v_lam     = _mm512_set1_ps(lambda);
    const __m512 v_two_lam = _mm512_set1_ps(2.0f * lambda);
    const __m512 v_heap0   = _mm512_set1_ps(heap0);

    const __m512 v_sqrt_sj = _mm512_sqrt_ps(v_sj);
    const __m512 v_lower   = _mm512_sub_ps(
            _mm512_add_ps(v_sj, v_cq),
            _mm512_mul_ps(v_two_lam,
                        _mm512_mul_ps(v_sqrt_sj, v_sqrt_cq)));

    const __mmask16 mask = _mm512_cmple_ps_mask(v_lower, v_heap0);   // 1: 合格
    return _mm_popcnt_u32(static_cast<unsigned>(mask));
}

/* 一次性计算 16 个 lower-bound 并写回 lb_out */
static void simd_lower_bound_batch_withLB(const float* dist_tab,
                                            float coarse_d2,
                                            float coarse_d2_sqrt,
                                            float lambda,
                                            const faiss::idx_t* ids_in,
                                            float* __restrict lb_out)
{
    const __m512 v_sj      = _mm512_loadu_ps(dist_tab);         // 16 个距离
    const __m512 v_cq      = _mm512_set1_ps(coarse_d2);
    const __m512 v_sqrt_cq = _mm512_set1_ps(coarse_d2_sqrt);
    const __m512 v_two_lam = _mm512_set1_ps(2.0f * lambda);

    const __m512 v_sqrt_sj = _mm512_sqrt_ps(v_sj);
    const __m512 v_lower   = _mm512_sub_ps(
            _mm512_add_ps(v_sj, v_cq),
            _mm512_mul_ps(v_two_lam,
                        _mm512_mul_ps(v_sqrt_sj, v_sqrt_cq)));

    _mm512_storeu_ps(lb_out, v_lower);
}

/* 加速距离计算 */
static float fvec_L2sqr(const float* x, 
                        const float* y, 
                        size_t d) 
{
    __m512 sum = _mm512_setzero_ps();
    size_t i;

    for (i = 0; i + 15 < d; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m512 y_vec = _mm512_loadu_ps(y + i);
        __m512 diff = _mm512_sub_ps(x_vec, y_vec);
        __m512 sq = _mm512_mul_ps(diff, diff);
        sum = _mm512_add_ps(sum, sq);
    }

    float res[16];
    _mm512_storeu_ps(res, sum);
    float result = 0;
    for (int j = 0; j < 16; ++j) result += res[j];

    for (; i < d; ++i) {
        float tmp = x[i] - y[i];
        result += tmp * tmp;
    }

    return result;
}

static inline void fvec_L2sqr_batch_8(const float* q, const float* x, size_t d, float* dists8) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps();
    __m512 acc5 = _mm512_setzero_ps();
    __m512 acc6 = _mm512_setzero_ps();
    __m512 acc7 = _mm512_setzero_ps();

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        __m512 qv = _mm512_loadu_ps(q + i);  // 加载查询向量的16维

        // 加载8个向量的16维块
        __m512 x0 = _mm512_loadu_ps(x + 0 * d + i);
        __m512 x1 = _mm512_loadu_ps(x + 1 * d + i);
        __m512 x2 = _mm512_loadu_ps(x + 2 * d + i);
        __m512 x3 = _mm512_loadu_ps(x + 3 * d + i);
        __m512 x4 = _mm512_loadu_ps(x + 4 * d + i);
        __m512 x5 = _mm512_loadu_ps(x + 5 * d + i);
        __m512 x6 = _mm512_loadu_ps(x + 6 * d + i);
        __m512 x7 = _mm512_loadu_ps(x + 7 * d + i);

        // 计算差值并累积平方
        __m512 diff0 = _mm512_sub_ps(x0, qv);
        __m512 diff1 = _mm512_sub_ps(x1, qv);
        __m512 diff2 = _mm512_sub_ps(x2, qv);
        __m512 diff3 = _mm512_sub_ps(x3, qv);
        __m512 diff4 = _mm512_sub_ps(x4, qv);
        __m512 diff5 = _mm512_sub_ps(x5, qv);
        __m512 diff6 = _mm512_sub_ps(x6, qv);
        __m512 diff7 = _mm512_sub_ps(x7, qv);

        acc0 = _mm512_fmadd_ps(diff0, diff0, acc0);
        acc1 = _mm512_fmadd_ps(diff1, diff1, acc1);
        acc2 = _mm512_fmadd_ps(diff2, diff2, acc2);
        acc3 = _mm512_fmadd_ps(diff3, diff3, acc3);
        acc4 = _mm512_fmadd_ps(diff4, diff4, acc4);
        acc5 = _mm512_fmadd_ps(diff5, diff5, acc5);
        acc6 = _mm512_fmadd_ps(diff6, diff6, acc6);
        acc7 = _mm512_fmadd_ps(diff7, diff7, acc7);
    }

    // 每个acc求和到标量
    float tmp[16];
    auto hsum512 = [&](const __m512& v) {
        _mm512_storeu_ps(tmp, v);
        float sum = 0;
        for (int k = 0; k < 16; ++k) sum += tmp[k];
        return sum;
    };

    dists8[0] = hsum512(acc0);
    dists8[1] = hsum512(acc1);
    dists8[2] = hsum512(acc2);
    dists8[3] = hsum512(acc3);
    dists8[4] = hsum512(acc4);
    dists8[5] = hsum512(acc5);
    dists8[6] = hsum512(acc6);
    dists8[7] = hsum512(acc7);

    // 处理剩余维度
    for (; i < d; ++i) {
        float qv = q[i];
        float diff0 = x[0 * d + i] - qv;
        float diff1 = x[1 * d + i] - qv;
        float diff2 = x[2 * d + i] - qv;
        float diff3 = x[3 * d + i] - qv;
        float diff4 = x[4 * d + i] - qv;
        float diff5 = x[5 * d + i] - qv;
        float diff6 = x[6 * d + i] - qv;
        float diff7 = x[7 * d + i] - qv;
        dists8[0] += diff0 * diff0;
        dists8[1] += diff1 * diff1;
        dists8[2] += diff2 * diff2;
        dists8[3] += diff3 * diff3;
        dists8[4] += diff4 * diff4;
        dists8[5] += diff5 * diff5;
        dists8[6] += diff6 * diff6;
        dists8[7] += diff7 * diff7;
    }
}

#else
#  pragma message("AVX512F macro is OFF in index_ivfflat_sorted.cpp")
static int simd_lower_bound_batch(const float* dist_tab,
                                    float coarse_d2,
                                    float coarse_d2_sqrt,
                                    float lambda,
                                    float heap0,
                                    const faiss::idx_t* ids_in)
{
    int cnt = 0;
    for (int j = 0; j < 16; ++j) {
    float lower = dist_tab[j] + coarse_d2
        - 2.0f * lambda * std::sqrt(dist_tab[j]) * coarse_d2_sqrt;
    if (lower <= heap0) ++cnt;
    }
    return cnt;
}

void simd_lower_bound_batch_withLB(const float* dist_tab,
                                        float coarse_d2,
                                        float coarse_d2_sqrt,
                                        float lambda,
                                        const faiss::idx_t* ids_in,
                                        float* __restrict lb_out)
{
    for (int j = 0; j < 16; ++j) {
        lb_out[j] = dist_tab[j] + coarse_d2
            - 2.0f * lambda * std::sqrt(dist_tab[j]) * coarse_d2_sqrt;
    }
}

static float fvec_L2sqr(const float* x, 
                        const float* y, 
                        size_t d) 
{    
    size_t i;
    float res = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (i = 0; i < d; i++) {
        const float tmp = x[i] - y[i];
        res += tmp * tmp;
    }
    
    return res;
}

#endif // __AVX512F__

static size_t get_scan_idx(const float* dist_tab, 
                            float max_dis, 
                            float lower_lb,
                            size_t center_vector_idx, 
                            float center_value,
                            size_t last_nkeep){
    
    if(last_nkeep <= center_vector_idx) 
        return center_vector_idx;

    const float D = max_dis - lower_lb;
    if(UNLIKELY(D <= 0.f)) return 0;
    const float cutoff_dis = center_value + std::sqrt(D);
    const float cutoff_dis_d2 = cutoff_dis * cutoff_dis;

    /* 线性收缩：从 last_nkeep 往回走到 center_vector_idx */
    size_t n_keep = last_nkeep;
    while(n_keep != center_vector_idx && dist_tab[n_keep - 1] > cutoff_dis_d2)  {
        n_keep--;
    }  
    return n_keep;        
}

static int get_updated_ub_idx(const float* dist_tab, 
                                    const size_t list_size,
                                    int center_b_idx,
                                    const float ub_b,
                                    int last_ub_idx){
    if(ub_b >= dist_tab[list_size - 1])
    return list_size;

    if(last_ub_idx <= center_b_idx)
    return center_b_idx;

    /* 线性收缩：从 last_ub_idx 往回走到 center_vector_idx */
    size_t ub_idx = last_ub_idx;
    while(ub_idx != center_b_idx && dist_tab[ub_idx - 1] > ub_b) {
        ub_idx--;
    }  
    return ub_idx;        
}

static int get_updated_lb_idx(const float* dist_tab, 
                                int center_b_idx,
                                const float lb_b,
                                int last_lb_idx){
    if(lb_b <= dist_tab[0])
    return 0;

    if(last_lb_idx >= center_b_idx)
    return center_b_idx;

    /* 线性收缩：从 last_lb_idx 走到 center_b_idx */
    size_t lb_idx = last_lb_idx;
    while(lb_idx != center_b_idx && dist_tab[lb_idx] <= lb_b) {
        lb_idx++;
    }  
    return lb_idx;        
}

/* ---------- 统一封装：批量计算 lower_lb ---------- */
static inline void simd_lower_lb_batch(const float* __restrict coarse,
                                        int64_t n,
                                        float factor,
                                        float* __restrict lower)
{
    int64_t j = 0;

#ifdef __AVX512F__
    const __m512 vfact = _mm512_set1_ps(factor);
    for (; j + 15 < n; j += 16)
    {
        __m512 vcoarse = _mm512_loadu_ps(coarse + j);
        __m512 vlower  = _mm512_mul_ps(vcoarse, vfact);
        _mm512_storeu_ps(lower + j, vlower);
    }
#endif
    /* 尾部 scalar */
    for (; j < n; ++j)
        lower[j] = coarse[j] * factor;
}


/* ===============================================================
 *  自适应 nprobe 的 search_adaptive
 * =============================================================== */
 void IndexIVFFlatSorted::search_adaptive(
    faiss::idx_t n,                    // batch size
    const float *x,             // n×d 查询矩阵
    faiss::idx_t k,                    // Top-k
    float *distances,           // out: n×k 距离
    faiss::idx_t *labels,              // out: n×k 编号
    const faiss::IVFSearchParameters *params,
    faiss::IndexIVFStats *stats) const
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const faiss::IDSelector *sel   = params ? params->sel : nullptr;

    if (stats) stats->reset();
    int64_t total_scanlist = 0, total_scanobj = 0, actual_scanobj = 0;

    /* 一次性申请缓冲区，线程外复用 */
    std::vector<faiss::idx_t> all_keys(n * nlist);
    std::vector<float> all_coarse(n * nlist);

    /* ========== 1. 批量 coarse quantization ========== */
    quantizer->search(n, x, nlist, all_coarse.data(), all_keys.data());

    /* ========== 2. 逐查询并行 ========== */
#pragma omp parallel for reduction(+:total_scanlist, total_scanobj, actual_scanobj) if(n>1)
    for (faiss::idx_t bi = 0; bi < n; ++bi)
    {
        const float *q      = x + bi * d;
        const float *coarse_dis = all_coarse.data() + bi * nlist;
        const faiss::idx_t *keys = all_keys.data() + bi * nlist;

        /* ----- 2.3 初始化 heap ----- */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        int64_t nscan_list = 0, nscan_totalobj = 0, nscan_actualobj = 0;
        
        float cur_maxDist = simi[0];

        // 单独算一下
        for (size_t ik = 0; ik < nprobe; ++ik){
            const size_t list_size = invlists->list_size(keys[ik]);
            nscan_totalobj += list_size;
        }

        /* ----- 2.4 按 lower_lb 也是递增的，lower_lb 升序访问倒排 ----- */
        for (int64_t ik = 0; ik < nlist; ++ik)
        {
            const faiss::idx_t list_no = keys[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);

            const float coarse_d2      = coarse_dis[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            float lambda = this->get_lambda_by_par(coarse_d2);
            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
        
            if(lower_lb > cur_maxDist)
                break;
                // continue;
            
            nscan_list++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict dist_tab     = dists_[list_no].data();
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- 预取第一条 cache line ---------- */
           _mm_prefetch((const char*)dist_tab, _MM_HINT_T0);
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);

            /* ---------- 得到 lb <= cur_maxDist 的数据下标 ---------- */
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

        /* 写回全局数组 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + bi * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + bi * k, idxi.data(),   k * sizeof(faiss::idx_t));

        total_scanlist += nscan_list;
        total_scanobj  += nscan_totalobj;
        actual_scanobj += nscan_actualobj;

    } // batch loop

    /* ========== 3. 统计 ========== */
     if (stats) {
        stats->nq           += n;
        stats->nlist        += total_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scan += total_scanobj;  
    }
}

void IndexIVFFlatSorted::search_preassigned_origin(
    faiss::idx_t n,                    // 【in】查询向量个数（batch size）
    const float* x,                    // 【in】查询向量矩阵，大小 n × d，行主序
    faiss::idx_t k,                    // 【in】Top-k 返回结果
    const faiss::idx_t* keys,          // 【in】n × nprobe 个倒排列表编号，行主序
    const float* coarse_dis,           // 【in】n × nprobe 个查询到聚类中心的距离的平方，行主序（前一个函数算过了）
    float* distances,                  // 【out】n × k 的最近距离数组，行主序
    faiss::idx_t* labels,              // 【out】n × k 的最近向量 ID，行主序
    bool store_pairs,                  // 【in】是否把 (list_no, offset) 当标签返回（通常 false）
    const faiss::IVFSearchParameters* params, // 【in】可覆盖 nprobe/max_codes/sel 等参数，nullptr 用类成员
    faiss::IndexIVFStats* stats               // 【out】统计扫描量、heap 更新次数等，可 nullptr
    ) const 
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;

    /* ---------- 查询级并行 ---------- */
    #pragma omp parallel for reduction(+ : total_scanlist, total_scanobj, actual_scanobj) if (n > 1)
    for (faiss::idx_t i = 0; i < n; ++i) {
        const float* q = x + i * d;
        const faiss::idx_t* key = keys + i * nprobe;
        const float* coarse_d = coarse_dis + i * nprobe;

        /* 单查询唯一堆 */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t nscan_list = nprobe, nscan_actualobj = 0, nscan_totalobj = 0;

        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            const size_t list_size = invlists->list_size(list_no);
            nscan_totalobj += list_size;
        }

        /* ========= nprobe 级循环 ========= */
        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- 预取第一条 cache line ---------- */
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);
 
            for(size_t j = 0; j < list_size; j++){ 
                if (j + PREFETCH_STEP < list_size) {
                    _mm_prefetch((const char*)(codes + (j + PREFETCH_STEP) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + PREFETCH_STEP), _MM_HINT_T0);
                }
                nscan_actualobj++;
                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 
                if (exact < cur_maxDist){ 
                    faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]); 
                    cur_maxDist = simi[0]; 
                } 
            }

        }  // nprobe over

        /* 写回结果 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + i * k, idxi.data(), k * sizeof(faiss::idx_t));

        total_scanlist += nscan_list;
        total_scanobj  += nscan_totalobj;
        actual_scanobj += nscan_actualobj;
    }  // omp over

    if (stats) {
        stats->nq           += n;
        stats->nlist        += total_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scan += total_scanobj;  
    }
}


static float get_lambda(float coarse_d2, float coarse_d2_sqrt){
    // float x3 = coarse_d2 * coarse_d2_sqrt;
    float x4 = coarse_d2 * coarse_d2;
    // float result = (-1.811859) * x4 + 5.916722 * x3 - 7.507623 * coarse_d2 + 3.632205 * coarse_d2_sqrt + 0.401559;
    // return std::min(1.0f, result);
    float result = 0.891013 - 0.461381 * coarse_d2;
    return std::min(1.0f, result);
}

float IndexIVFFlatSorted::get_lambda_by_par(float coarse_d2) const{
    int idx = (int)((coarse_d2 - minDist) / step);
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    return this->lambdas[idx];
}

/* ---------- 重写查询算法 search_preassigned (lb up)---------- */
void IndexIVFFlatSorted::search_preassigned(
    faiss::idx_t n,                    // 【in】查询向量个数（batch size）
    const float* x,                    // 【in】查询向量矩阵，大小 n × d，行主序
    faiss::idx_t k,                    // 【in】Top-k 返回结果
    const faiss::idx_t* keys,          // 【in】n × nprobe 个倒排列表编号，行主序
    const float* coarse_dis,           // 【in】n × nprobe 个查询到聚类中心的距离的平方，行主序（前一个函数算过了）
    float* distances,                  // 【out】n × k 的最近距离数组，行主序
    faiss::idx_t* labels,              // 【out】n × k 的最近向量 ID，行主序
    bool store_pairs,                  // 【in】是否把 (list_no, offset) 当标签返回（通常 false）
    const faiss::IVFSearchParameters* params, // 【in】可覆盖 nprobe/max_codes/sel 等参数，nullptr 用类成员
    faiss::IndexIVFStats* stats               // 【out】统计扫描量、heap 更新次数等，可 nullptr
    ) const 
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;

    /* ---------- 查询级并行 ---------- */
    #pragma omp parallel for reduction(+ : total_scanlist, total_scanobj, actual_scanobj) if (n > 1)
    for (faiss::idx_t i = 0; i < n; ++i) {
        const float* q = x + i * d;
        const faiss::idx_t* key = keys + i * nprobe;
        const float* coarse_d = coarse_dis + i * nprobe;

        /* 单查询唯一堆 */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        alignas(64) std::vector<float>       simi(k, HUGE_VALF);
        alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

        size_t nscan_list = 0, nscan_actualobj = 0, nscan_totalobj = 0;

        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            const size_t list_size = invlists->list_size(list_no);
            nscan_totalobj += list_size;
        }

        /* ========= nprobe 级循环 ========= */
        for (size_t ik = 0; ik < nprobe; ++ik)
        {
            const faiss::idx_t list_no = key[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);

            const float coarse_d2      = coarse_d[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            // float lambda = lambdas[list_no];
            // float lambda = get_lambda(coarse_d2, coarse_d2_sqrt);
            float lambda = this->get_lambda_by_par(coarse_d2);

            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if(lower_lb > cur_maxDist)
                break;
                // continue;
            
            nscan_list++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict dist_tab     = dists_[list_no].data();
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- 预取第一条 cache line ---------- */
           _mm_prefetch((const char*)dist_tab, _MM_HINT_T0);
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);

            /* ---------- 得到 lb <= cur_maxDist 的数据下标 ---------- */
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

        }  // nprobe over

        /* 写回结果 */
        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels   + i * k, idxi.data(), k * sizeof(faiss::idx_t));

        total_scanlist += nscan_list;
        total_scanobj  += nscan_totalobj;
        actual_scanobj += nscan_actualobj;
    }  // omp over

    if (stats) {
        stats->nq           += n;
        stats->nlist        += total_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scan += total_scanobj;  
    }
}


// /* ---------- 重写查询算法 search_preassigned (lb) ---------- */
// void IndexIVFFlatSorted::search_preassigned(
//     faiss::idx_t n,                    // 【in】查询向量个数（batch size）
//     const float* x,                    // 【in】查询向量矩阵，大小 n × d，行主序
//     faiss::idx_t k,                    // 【in】Top-k 返回结果
//     const faiss::idx_t* keys,          // 【in】n × nprobe 个倒排列表编号，行主序
//     const float* coarse_dis,           // 【in】n × nprobe 个查询到聚类中心的距离的平方，行主序（前一个函数算过了）
//     float* distances,                  // 【out】n × k 的最近距离数组，行主序
//     faiss::idx_t* labels,              // 【out】n × k 的最近向量 ID，行主序
//     bool store_pairs,                  // 【in】是否把 (list_no, offset) 当标签返回（通常 false）
//     const faiss::IVFSearchParameters* params, // 【in】可覆盖 nprobe/max_codes/sel 等参数，nullptr 用类成员
//     faiss::IndexIVFStats* stats               // 【out】统计扫描量、heap 更新次数等，可 nullptr
//     ) const 
// {
//     const size_t nprobe = params ? params->nprobe : this->nprobe;
//     const size_t max_codes = params ? params->max_codes : this->max_codes;
//     const faiss::IDSelector* sel = params ? params->sel : nullptr;

//     if (stats) stats->reset();

//     faiss::idx_t total_scanlist = 0;
//     faiss::idx_t total_scan = 0;
//     faiss::idx_t actual_scan = 0;
//     faiss::idx_t total_wrongLB = 0;

//     /* ---------- 查询级并行 ---------- */
//     #pragma omp parallel for reduction(+ : total_scanlist, total_scan, actual_scan, total_wrongLB) if (n > 1)
//     for (faiss::idx_t i = 0; i < n; ++i) {
//         const float* q = x + i * d;
//         const faiss::idx_t* key = keys + i * nprobe;
//         const float* coarse_d = coarse_dis + i * nprobe;

//         /* 单查询唯一堆 */
//         using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
//         alignas(64) std::vector<float>       simi(k, HUGE_VALF);
//         alignas(64) std::vector<faiss::idx_t> idxi(k, -1);
//         faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());

//         size_t nscan_list = 0, nscan_actual = 0, nscan_total = 0, wrong_num = 0;

//         /* ========= nprobe 级循环 ========= */
//         for (size_t ik = 0; ik < nprobe; ++ik)
//         {
//             const faiss::idx_t list_no = key[ik];
//             if (UNLIKELY(list_no < 0)) continue;
//             const size_t list_size     = invlists->list_size(list_no);
//             nscan_total += list_size;

//             const float coarse_d2      = coarse_d[ik];
//             const float coarse_d2_sqrt = std::sqrt(coarse_d2);
//             float lambda = lambdas[list_no];
//             float lower_lb = coarse_d2 * (1 - lambda * lambda);
//             if(lower_lb > simi[0]) 
//                 continue;
            
//             nscan_list++;
//             if (UNLIKELY(list_size == 0)) continue;

//             const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
//             const float* __restrict dist_tab     = dists_[list_no].data();
//             const float* __restrict codes        =
//                 reinterpret_cast<const float*>(invlists->get_codes(list_no));

//             /* ---------- 预取第一条 cache line ---------- */
//             _mm_prefetch(dist_tab, _MM_HINT_T0);
//             _mm_prefetch(ids,   _MM_HINT_T0);
//             _mm_prefetch(codes, _MM_HINT_T0);

//             /* ---------- 主循环 16 一批 ---------- */
//             size_t j = 0;
//             bool skip = false;
//             for (; j + 15 < list_size; j += 16)
//             {
//                 /* 提前预取下一批 */
//                 _mm_prefetch(dist_tab + j + 32, _MM_HINT_T0);
//                 _mm_prefetch(ids   + j + 32, _MM_HINT_T0);
//                 _mm_prefetch(codes + (j + 32) * d, _MM_HINT_T0);

//                 /* 堆未满 -> 必须精算 */
//                 if (UNLIKELY(idxi[0] == -1))
//                 {
//                     for (int u = 0; u < 16; ++u)
//                     {
//                         if (UNLIKELY(sel && !sel->is_member(ids[j + u]))) continue;
//                         float exact = faiss::fvec_L2sqr(q, codes + (j + u) * d, d);
//                         if (exact < simi[0])
//                             faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j + u]);
//                     }
//                     nscan_actual += 16;
//                     continue;
//                 }

//                 /* 堆已满 -> 先下界过滤 */
//                 alignas(64) float lbs[16];
//                 simd_lower_bound_batch_withLB(dist_tab + j, coarse_d2, coarse_d2_sqrt, lambda, ids + j, lbs);
//                 for (int u = 0; u < 16; ++u)
//                 {
//                     if (UNLIKELY(sel && !sel->is_member(ids[j + u]))) continue;
//                     const float cur_heap0 = simi[0];
//                     if (lbs[u] > cur_heap0) {
//                         skip = true;
//                         break;
//                     }
//                     nscan_actual++;
//                     float exact = faiss::fvec_L2sqr(q, codes + (j + u) * d, d);
//                     if (exact < cur_heap0)
//                         faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j + u]);
//                 }

//                 if(skip) break;

//             }   // 16-batch over

//             if(skip) continue;

//             for (; j < list_size; ++j)
//             {
//                 if (UNLIKELY(sel && !sel->is_member(ids[j]))) continue;
//                 float lb = dist_tab[j] + coarse_d2
//                          - 2.0f * lambda * std::sqrt(dist_tab[j]) * coarse_d2_sqrt;
//                 if (lb > simi[0]) break;

//                 nscan_actual++;
//                 float exact = faiss::fvec_L2sqr(q, codes + j * d, d);
//                 if (exact < simi[0])
//                     faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]);
//             }
//         }  // nprobe over

//         /* 写回结果 */
//         faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
//         std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
//         std::memcpy(labels   + i * k, idxi.data(), k * sizeof(faiss::idx_t));

//         total_scanlist += nscan_list;
//         total_scan    += nscan_total;
//         actual_scan   += nscan_actual;
//         total_wrongLB += wrong_num;
//     }  // omp over

//     if (stats) {
//         stats->nq           += n;
//         stats->nlist        += total_scanlist;
//         stats->ndis         += actual_scan;
//         stats->nheap_updates += n * k;

//         auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
//         my_st->total_scan += total_scan;  
//         my_st->total_wrongLB += total_wrongLB;  

//     }
// }


void IndexIVFFlatSorted::save_index(const std::string& bin_path) const {
    FILE* f = std::fopen(bin_path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_index(): can not open " + bin_path);

    /* 1. 元信息 */
    faiss::idx_t ncent = quantizer->ntotal;

    // 自动选择版本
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
        // 64-bit 存储
        size_t N64 = N;
        vlsm::utils::_write(f, &minDist);
        vlsm::utils::_write(f, &maxDist);
        vlsm::utils::_write(f, &step);
        vlsm::utils::_write(f, &N64);

        size_t d64 = d;
        size_t nlist64 = nlist;
        faiss::idx_t ncent64 = ncent;
        vlsm::utils::_write(f, &d64);
        vlsm::utils::_write(f, &nlist64);
        vlsm::utils::_write(f, lambdas.data(), N64);
        vlsm::utils::_write(f, &ncent64);

    } else {
        // version=2, 32-bit 存储
        uint32_t N32 = (uint32_t)N;
        vlsm::utils::_write(f, &minDist);
        vlsm::utils::_write(f, &maxDist);
        vlsm::utils::_write(f, &step);
        vlsm::utils::_write(f, &N32);

        uint32_t d32     = (uint32_t)d;
        uint32_t nlist32 = (uint32_t)nlist;
        uint32_t ncent32 = (uint32_t)ncent;
        vlsm::utils::_write(f, &d32);
        vlsm::utils::_write(f, &nlist32);
        vlsm::utils::_write(f, lambdas.data(), N32);
        vlsm::utils::_write(f, &ncent32);

    }

    /* 2. quantizer 中心（仅 nlist×d 个 float） */
    const float* centroids = nullptr;
    if (auto* flat = dynamic_cast<const faiss::IndexFlat*>(quantizer))
        centroids = reinterpret_cast<const float*>(flat->get_xb());
    if (!centroids) throw std::runtime_error("quantizer is not IndexFlat");
    vlsm::utils::_write(f, centroids, ncent * d);

    /* 3. 倒排列表：只写 list-size + ids + dists_ （不写 codes） */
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


std::unique_ptr<IndexIVFFlatSorted>
IndexIVFFlatSorted::load_index(const std::string& bin_path,
                               const float* xb,
                               faiss::idx_t nb_,
                               std::unique_ptr<faiss::IndexFlat>& quantizer_out) {
    FILE* f = std::fopen(bin_path.c_str(), "rb");
    if (!f) throw std::runtime_error("load_index(): can not open " + bin_path);

    /* 1. 读元信息 ------------------------------------------------*/
    uint32_t version, q_type;
    vlsm::utils::_read(f, &version);
    if (version != 2 && version != 3)
        throw std::runtime_error("load_index(): unsupported version");

    vlsm::utils::_read(f, &q_type);
    faiss::MetricType mt = (q_type == 1) ? faiss::METRIC_INNER_PRODUCT
                                         : faiss::METRIC_L2;

    size_t d_, nlist_, N_;
    faiss::idx_t ncent;
    std::vector<float> lambdas;
    float minDist_, maxDist_, step_;


    if (version == 3) {
        vlsm::utils::_read(f, &minDist_);
        vlsm::utils::_read(f, &maxDist_);
        vlsm::utils::_read(f, &step_);
        vlsm::utils::_read(f, &N_);

        vlsm::utils::_read(f, &d_);
        vlsm::utils::_read(f, &nlist_);
        lambdas.resize(N_);
        vlsm::utils::_read(f, lambdas.data(), N_);
        vlsm::utils::_read(f, &ncent);

    } else {
        uint32_t d32, nlist32, ncent32, N32;
        vlsm::utils::_read(f, &minDist_);
        vlsm::utils::_read(f, &maxDist_);
        vlsm::utils::_read(f, &step_);
        vlsm::utils::_read(f, &N32);  N_ = N32;

        vlsm::utils::_read(f, &d32);      d_ = d32;
        vlsm::utils::_read(f, &nlist32);  nlist_ = nlist32;
        lambdas.resize(N32);
        vlsm::utils::_read(f, lambdas.data(), N32); 
        vlsm::utils::_read(f, &ncent32);  ncent = ncent32;

    }

    printf("load_index(): version=%u, d_=%zu, nlist_=%zu, ncent=%lld\n",
           version, d_, nlist_, (long long)ncent);
    printf("lambdas: ");
    for (size_t i = 0; i < std::min(size_t(nlist_), lambdas.size()); ++i)
        printf("%.3f ", lambdas[i]);
    if (lambdas.size() > 20) printf("... 共 %zu 个\n", lambdas.size());
    else printf("\n");

    /* 2. 合理性检查 ----------------------------------------------*/
    constexpr size_t MAX_CENT = 1ULL << 30;   // 1G 中心
    if (ncent > MAX_CENT || d_ > 65536 || ncent <= 0 || d_ == 0)
        throw std::runtime_error("load_index(): ncent/d_ looks insane");

    /* 3. 重建 quantizer ------------------------------------------*/
    std::vector<float> centroids(ncent * d_);
    vlsm::utils::_read(f, centroids.data(), ncent * d_);

    auto quantizer = new faiss::IndexFlat(d_, mt);
    quantizer->add(ncent, centroids.data());

    /* 4. 新建空索引 ----------------------------------------------*/
    auto* idx = new IndexIVFFlatSorted(quantizer, d_, nlist_, mt);
    idx->lambdas = std::move(lambdas);
    idx->resize_dists(nlist_);
    idx->code_size = d_ * sizeof(float);
    idx->minDist = minDist_;
    idx->maxDist = maxDist_;
    idx->step = step_;
    idx->N = N_;

    /* 5. 倒排列表恢复 --------------------------------------------*/
    for (size_t i = 0; i < nlist_; ++i) {
        size_t sz;
        vlsm::utils::_read(f, &sz);
        if (std::feof(f)) throw std::runtime_error("unexpected EOF");

        if (sz == 0) continue;

        std::vector<faiss::idx_t> ids(sz);
        vlsm::utils::_read(f, ids.data(), sz);

        idx->resize_dists(i, sz);
        std::vector<float> dis_buf(sz);           
        vlsm::utils::_read(f, dis_buf.data(), sz);
        std::vector<float> dists_i = idx->get_dists(i);
        std::copy(dis_buf.begin(), dis_buf.end(), idx->get_dists(i).begin());
        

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

    quantizer_out.reset(quantizer);
    return std::unique_ptr<IndexIVFFlatSorted>(idx);
}

}