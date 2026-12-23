#include "index_ivf_clip.h"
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
#include <chrono>
#include <x86intrin.h>
#include <immintrin.h>
#include <random>
#include <unordered_set>
#include <limits>

constexpr size_t PREFETCH_STEP = 8;
constexpr size_t BATCH_SIZE = 8; 

/* ---------- Utility Macros ---------- */
#if defined(__GNUC__) || defined(__clang__)
#  define LIKELY(x)   __builtin_expect(!!(x), 1)
#  define UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define LIKELY(x)   (x)
#  define UNLIKELY(x) (x)
#endif


namespace vlsm{

/* ---------- Constructor ---------- */
IndexIVFCLIP::IndexIVFCLIP(std::unique_ptr<faiss::Index> q,
                                       size_t d,
                                       size_t nlist,
                                       faiss::MetricType metric)
    : faiss::IndexIVFFlat(q.get(), d, nlist, metric),
      quantizer_holder(std::move(q)),
      dists_(nlist),
      minDist(-1.f),
      N(100),
      step(-1.f),
      lambdas(N, -2.f)
      {
        this->own_fields = false;
      }

/* Override add (insert vectors into inverted lists), train directly calls to calculate cluster centers */
/* Quantize first -> store indices -> sort indices -> bulk memcpy write, faster than writing directly during sorting */
void IndexIVFCLIP::add(faiss::idx_t n, const float* x) {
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
#  pragma message("OpenMP is ON in index_ivf_clip.cpp")
    printf("Faiss compiled WITH OpenMP, max threads = %d\n", omp_get_max_threads());
#else
#  pragma message("OpenMP is OFF in index_ivf_clip.cpp")
    printf("Faiss compiled WITHOUT OpenMP!\n");
#endif

    /* ====== OpenMP Parallel Partitioning ====== */
    const int nthread = std::min(omp_get_max_threads(), int(n / 1000 + 1));
    std::cout << "nthread:" << nthread << std::endl;

    /* Private buckets per thread to avoid critical sections */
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


    /* ---------- 3. Data Partitioning (no vector movement) ---------- */
    /* Single-threaded concatenation of thread-local buckets into global buckets (lightweight pointer concatenation) */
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

    /* ---------- 4. Per-list Sorting + Sequential Write ---------- */
    for (size_t l = 0; l < nlist; ++l) {
        size_t cnt = order_bucket[l].size();
        if (cnt == 0) continue;

        /* 4.1 Sort indices */
        std::vector<uint32_t> ord(cnt);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(),
                  [&](uint32_t a, uint32_t b) { return dis_bucket[l][a] < dis_bucket[l][b]; });

        /* 4.2 Allocate contiguous blocks at once */
        std::vector<float> codes(cnt * d); // Allocate vector space, write vectors in sorted order
        std::vector<faiss::idx_t> ids(cnt);
        std::vector<float> sorted_dis(cnt);
        for (size_t j = 0; j < cnt; ++j) {
            uint32_t src = order_bucket[l][ord[j]];
            std::memcpy(codes.data() + j * d, x + src * d, d * sizeof(float));
            ids[j]        = src;              // Use sequence number here, can be replaced with external ID
            sorted_dis[j] = dis_bucket[l][ord[j]];
        }

        /* 4.3 Write into Faiss (one contiguous memcpy) */
        invlists->add_entries(l, cnt, ids.data(),
                               reinterpret_cast<const uint8_t*>(codes.data()));


        /* 4.4 Save distance table (squared distances) */
        dists_[l].insert(dists_[l].end(), sorted_dis.begin(), sorted_dis.end());
    }

    ntotal += n;
}


void IndexIVFCLIP::merge_sort(faiss::idx_t n, const float* x) {
    if (n == 0) return;

    auto* ail = dynamic_cast<faiss::ArrayInvertedLists*>(invlists);
    FAISS_THROW_IF_NOT_MSG(ail, "This add() override requires invlists to be ArrayInvertedLists to support overwrite.");

    const size_t code_size = ail->code_size;
    FAISS_THROW_IF_NOT_MSG(code_size == d * sizeof(float),
        "Unexpected code_size: this implementation assumes IVFFlat raw float codes.");

    std::vector<std::vector<uint32_t>> order_bucket(nlist);
    std::vector<std::vector<float>>    dis_bucket(nlist);

    for (size_t l = 0; l < nlist; ++l) {
        order_bucket[l].reserve(n / nlist + 256);
        dis_bucket[l].reserve(n / nlist + 256);
    }

    const int max_threads = omp_get_max_threads();
    const int nthread = std::min(max_threads, int(n / 1000 + 1));

    std::vector<std::vector<std::vector<uint32_t>>> order_buf(nthread);
    std::vector<std::vector<std::vector<float>>>    dis_buf(nthread);

    for (int t = 0; t < nthread; ++t) {
        order_buf[t].resize(nlist);
        dis_buf[t].resize(nlist);
        for (size_t l = 0; l < nlist; ++l) {
            order_buf[t][l].reserve(n / nlist / nthread + 64);
            dis_buf[t][l].reserve(n / nlist / nthread + 64);
        }
    }

    #pragma omp parallel num_threads(nthread)
    {
        int tid = omp_get_thread_num();
        faiss::idx_t i0 = (n * tid) / nthread;
        faiss::idx_t i1 = (n * (tid + 1)) / nthread;

        std::vector<faiss::idx_t> list_no(1);
        std::vector<float> dis(1);

        for (faiss::idx_t i = i0; i < i1; ++i) {
            quantizer_holder->search(1, x + i * d, 1, dis.data(), list_no.data());

            if (metric_type == faiss::METRIC_INNER_PRODUCT) {
                dis[0] = -std::sqrt(dis[0]);
            } else {
                dis[0] = std::sqrt(dis[0]);
            }

            const size_t l = (size_t)list_no[0];
            order_buf[tid][l].push_back((uint32_t)i);
            dis_buf[tid][l].push_back(dis[0]);
        }
    }

    for (size_t l = 0; l < nlist; ++l) {
        size_t total = 0;
        for (int t = 0; t < nthread; ++t) total += order_buf[t][l].size();
        if (total == 0) continue;

        order_bucket[l].reserve(total);
        dis_bucket[l].reserve(total);

        for (int t = 0; t < nthread; ++t) {
            order_bucket[l].insert(order_bucket[l].end(),
                                   order_buf[t][l].begin(), order_buf[t][l].end());
            dis_bucket[l].insert(dis_bucket[l].end(),
                                 dis_buf[t][l].begin(), dis_buf[t][l].end());
        }
    }

    const faiss::idx_t base_id = ntotal;

    // For each list：sort(new) + merge(old,new) + overwrite
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthread)
    for (faiss::idx_t li = 0; li < (faiss::idx_t)nlist; ++li) {
        const size_t l = (size_t)li;
        const size_t new_cnt = order_bucket[l].size();
        if (new_cnt == 0) continue;

        // sort new list
        std::vector<uint32_t> perm(new_cnt);
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(),
                  [&](uint32_t a, uint32_t b) { return dis_bucket[l][a] < dis_bucket[l][b]; });

        std::vector<faiss::idx_t> new_ids(new_cnt);
        std::vector<float>        new_dis(new_cnt);
        std::vector<uint8_t>      new_codes(new_cnt * code_size); // byte buffer

        for (size_t j = 0; j < new_cnt; ++j) {
            const uint32_t src_local = order_bucket[l][perm[j]];
            const float* src_vec = x + (size_t)src_local * d;

            new_ids[j] = base_id + (faiss::idx_t)src_local;
            new_dis[j] = dis_bucket[l][perm[j]];

            std::memcpy(new_codes.data() + j * code_size,
                        (const uint8_t*)src_vec,
                        code_size);
        }

        // 5.2 read old list
        const size_t old_cnt = ail->list_size(l);
        const faiss::idx_t* old_ids_ptr = (old_cnt ? ail->get_ids(l) : nullptr);
        const uint8_t*      old_codes_ptr = (old_cnt ? ail->get_codes(l) : nullptr);

        // dists_[l] 必须存在且长度 == old_cnt
        FAISS_THROW_IF_NOT_MSG(dists_.size() > l, "dists_ not initialized for this list.");
        FAISS_THROW_IF_NOT_MSG(dists_[l].size() == old_cnt, "dists_[l] size mismatch with invlists list_size(l).");

        const float* old_dis_ptr = (old_cnt ? dists_[l].data() : nullptr);

        // 5.3 merge
        const size_t tot = old_cnt + new_cnt;
        std::vector<faiss::idx_t> merged_ids(tot);
        std::vector<float>        merged_dis(tot);
        std::vector<uint8_t>      merged_codes(tot * code_size);

        size_t i = 0, j = 0, k = 0;
        while (i < old_cnt && j < new_cnt) {
            const float di = old_dis_ptr[i];
            const float dj = new_dis[j];
            const bool take_old = (di <= dj);

            if (take_old) {
                merged_ids[k] = old_ids_ptr[i];
                merged_dis[k] = di;
                std::memcpy(merged_codes.data() + k * code_size,
                            old_codes_ptr + i * code_size,
                            code_size);
                ++i;
            } else {
                merged_ids[k] = new_ids[j];
                merged_dis[k] = dj;
                std::memcpy(merged_codes.data() + k * code_size,
                            new_codes.data() + j * code_size,
                            code_size);
                ++j;
            }
            ++k;
        }
        while (i < old_cnt) {
            merged_ids[k] = old_ids_ptr[i];
            merged_dis[k] = old_dis_ptr[i];
            std::memcpy(merged_codes.data() + k * code_size,
                        old_codes_ptr + i * code_size,
                        code_size);
            ++i; ++k;
        }
        while (j < new_cnt) {
            merged_ids[k] = new_ids[j];
            merged_dis[k] = new_dis[j];
            std::memcpy(merged_codes.data() + k * code_size,
                        new_codes.data() + j * code_size,
                        code_size);
            ++j; ++k;
        }

        // 5.4 rewrite（resize + memcpy）
        ail->resize(l, tot);

        // const faiss::idx_t* ids_dst = ail->get_ids(l);
        // uint8_t*      codes_dst = (uint8_t*)ail->get_codes(l);
        auto& ids_vec   = ail->ids[l];    // std::vector<idx_t>
        auto& codes_vec = ail->codes[l];  // std::vector<uint8_t>

        FAISS_THROW_IF_NOT_MSG(ids_vec.size() == tot, "resize ids failed");
        FAISS_THROW_IF_NOT_MSG(codes_vec.size() == tot * code_size, "resize codes failed");

        std::memcpy(ids_vec.data(), merged_ids.data(), tot * sizeof(faiss::idx_t));
        std::memcpy(codes_vec.data(), merged_codes.data(), tot * code_size);

        // 5.5 update dist_
        dists_[l].swap(merged_dis);

        // 释放（ArrayInvertedLists 的 get_* 通常不要求 release；若你换成其他 InvertedLists 实现，需要按 Faiss API release）
        // ail->release_ids(l, ids_dst);  // ArrayInvertedLists 没有这个
        // ail->release_codes(l, codes_dst);
    }

    ntotal += n;
}


void IndexIVFCLIP::compute_lambda_from_history(
    int nq, const float* history, int vectors_per_list, int bins,
    unsigned int sampling_seed)
{
    compute_lambda_from_history_quantile(nq, history, vectors_per_list, bins, 1.0, sampling_seed);
}

void IndexIVFCLIP::compute_lambda_from_history_quantile(
    int nq, const float* history, int vectors_per_list, int bins,
    double quantile, unsigned int sampling_seed)
{
    if (!(quantile > 0 && quantile <= 1))
        throw std::invalid_argument("History quantile must be in (0, 1]");
    if (nq <= 0 || !history || vectors_per_list <= 0 || bins <= 0 || ntotal <= 0)
        throw std::invalid_argument("History calibration requires nonempty queries, index and positive budgets");
    const auto* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get());
    if (!quant || quant->ntotal != faiss::idx_t(nlist))
        throw std::invalid_argument("History calibration requires flat centroids matching NList");
    for (size_t i = 0; i < size_t(nq) * d; ++i)
        if (!std::isfinite(history[i]))
            throw std::invalid_argument("History queries must be finite");

    using Pair = std::pair<float, float>;
    // NaN marks empty lists and invalid angles; they cannot affect bin boundaries.
    const float missing = std::numeric_limits<float>::quiet_NaN();
    std::vector<Pair> pairs(nlist * size_t(nq), {missing, missing});
    const float* centroids = quant->get_xb();
    const int nthread = std::min(omp_get_max_threads(), int(nlist / 20 + 1));
    #pragma omp parallel for schedule(dynamic) num_threads(nthread)
    for (faiss::idx_t l = 0; l < faiss::idx_t(nlist); ++l) {
        const size_t size = invlists->list_size(l);
        if (!size) continue;
        const float* center = centroids + l * d;
        const float* codes = reinterpret_cast<const float*>(invlists->get_codes(l));
        std::vector<size_t> samples(size);
        std::iota(samples.begin(), samples.end(), 0);
        std::seed_seq sequence{sampling_seed, unsigned(l)};
        std::mt19937 rng(sequence);
        const size_t count = std::min(size, size_t(vectors_per_list));
        // Partial Fisher-Yates: reference vectors are sampled without replacement.
        for (size_t i = 0; i < count; ++i) {
            std::uniform_int_distribution<size_t> pick(i, size - 1);
            std::swap(samples[i], samples[pick(rng)]);
        }
        std::vector<float> cq(d);
        for (int qi = 0; qi < nq; ++qi) {
            const float* query = history + size_t(qi) * d;
            const float distance = faiss::fvec_L2sqr(center, query, d);
            faiss::fvec_sub(d, query, center, cq.data());
            float maximum = -2.f;
            for (size_t i = 0; i < count; ++i) {
                const float cosine = utils::cos_theta_with_cq(center, query, codes + samples[i] * d, d, cq.data());
                if (std::isfinite(cosine)) maximum = std::max(maximum, std::clamp(cosine, -1.f, 1.f));
            }
            if (maximum >= -1.f && std::isfinite(distance))
                pairs[size_t(l) * nq + qi] = {distance, maximum};
        }
    }
    pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [](const Pair& pair) {
        return !std::isfinite(pair.first) || !std::isfinite(pair.second);
    }), pairs.end());
    if (pairs.empty()) throw std::runtime_error("No valid query/list observations for history calibration");
    const auto range = std::minmax_element(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
        return a.first < b.first;
    });
    N = bins;
    minDist = range.first->first;
    step = std::max(1e-6f, (range.second->first - minDist) / bins);
    lambdas.assign(bins, -1.f);
    std::vector<size_t> counts(bins, 0);
    std::vector<std::vector<float>> observations(quantile < 1 ? bins : 0);
    for (const auto& pair : pairs) {
        const int bin = std::clamp(int((pair.first - minDist) / step), 0, bins - 1);
        lambdas[bin] = std::max(lambdas[bin], pair.second);
        ++counts[bin];
        if (quantile < 1) observations[bin].push_back(pair.second);
    }
    // There is no evidence for pruning in an unobserved distance bucket.
    for (int bin = 0; bin < bins; ++bin) {
        if (!counts[bin]) lambdas[bin] = 1.f;
        else if (quantile < 1) {
            auto& values = observations[bin];
            const size_t rank = size_t(std::ceil(quantile * values.size())) - 1;
            std::nth_element(values.begin(), values.begin() + rank, values.end());
            lambdas[bin] = values[rank];
        }
    }
    std::cout << "History calibration: quantile=" << quantile << " queries=" << nq << " observations=" << pairs.size() << " lambdas=";
    for (float value : lambdas) std::cout << value << ' ';
    std::cout << std::endl;
}

void IndexIVFCLIP::compute_lambda_by_par( int nq, /*query length*/
                                                const float* q, /*query*/
                                                int n_q, /*number of random queries*/
                                                int n_c, /*number of random data points*/
                                                int N_, /*number of slices*/
                                                float quantile,
                                                unsigned int sampling_seed,
                                                bool query_ids_match_base)
{
    if (ntotal == 0) return;

    if(n_q > nq){
        n_q = nq;
    }
    
    std::vector<faiss::idx_t> sqid;
    sqid.reserve(n_q);
    std::mt19937 rng(sampling_seed);
    std::uniform_int_distribution<faiss::idx_t> dist(0,  nq - 1);
    for (int i = 0; i < n_q; ++i) 
        sqid.push_back(dist(rng));
    
    using DistancePair = std::pair<float, float>; // (a^2, cos)
    std::vector<DistancePair> collect_pairs(nlist * n_q);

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
            std::mt19937 rng(sampling_seed);
            std::uniform_int_distribution<faiss::idx_t> dist(0, sz - 1);
            for (int i = 0; i < n_sample; ++i) 
                sid.push_back(dist(rng));
      
            // std::vector<float> buf;
            // buf.reserve(n_sample);          // Pre-reserve to avoid repeated reallocations
            for (faiss::idx_t pid = 0; pid < n_sample; ++pid) {
                int vid = ids[sid[pid]];
                if(query_ids_match_base && qid == vid)
                    continue;
                const float* v = codes + sid[pid] * d;
                float cth = vlsm::utils::cos_theta_with_cq(c, q_val, v, d, cq.data());
                if (cth > gmax) gmax = cth;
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
    
    // /* ===== New: Print collect_pairs ===== */
    // fprintf(stderr, "collect_pairs: ");
    // for (size_t i = 0; i < collect_pairs.size(); ++i){
    //     if(collect_pairs[i].second >= 0.9999f)
    //         fprintf(stderr, "(%.4f, %.4f)", collect_pairs[i].first, collect_pairs[i].second);
    // }
    // fprintf(stderr, "\n");

    N = N_;
    minDist = collect_pairs[0].first;
    float maxDist = collect_pairs[collect_pairs.size()-1].first;
    lambdas.resize(N);
    step = (maxDist - minDist) / N;
    if (step <= 1e-6) step = 1e-6;
    
    /* ---------- Bucketing + Quantiles ---------- */
    const int64_t M = collect_pairs.size();
    if (M == 0) { 
        return;
    }
    std::fill(lambdas.begin(), lambdas.end(), -2.0f);

    std::vector<std::vector<float>> buf(N);
    for (int64_t i = 0; i < M; ++i) {
        double pos = (collect_pairs[i].first - minDist) / step;
        int b = (int)pos;                // Bucket ID
        if (b >= N) b = N - 1;
        buf[b].push_back(collect_pairs[i].second);
    }

    for (int b = 0; b < N; ++b) {
        auto &v = buf[b];
        if (v.empty()) {                 // Bucket is empty
            continue;
        }
        int64_t k = std::ceil(quantile * (v.size() - 1));
        std::nth_element(v.begin(),
                         v.begin() + k,
                         v.end());
        lambdas[b] = v[k];
        // if(std::abs(lambdas[b]) < 1e-6){
        //     std::cout << "v.size: " << v.size() << ", k = " << k << std::endl;
        // }
    }

    // Handle empty buckets
    if(std::abs(lambdas[0] + 2.0f) < 1e-6){
        lambdas[0] = std::abs(lambdas[1] + 2.0f) < 1e-6 ? 1.0f : lambdas[1]; 
    }
    if(std::abs(lambdas[N-1]) + 2.0f < 1e-6){
        lambdas[N-1] = std::abs(lambdas[N-2] + 2.0f) < 1e-6 ? 1.0f : lambdas[N-2]; 
    }
    for (int b = 1; b < N-1; ++b) {
        auto &v = buf[b];
        if (v.empty()) {  
            int non_empty_idx = b-1;
            while(std::abs(lambdas[non_empty_idx] + 2.0f) < 1e-6){
                non_empty_idx--;
            }
            lambdas[b] = lambdas[non_empty_idx];    
        }
    }

    // Resolve lambda=0
    float current_threshold = std::abs(lambdas[0]) < 1e-6 ? 1.0f : lambdas[0];
    for (int i = 0; i < N; i++) {
        if(std::abs(lambdas[i]) < 1e-6)
            lambdas[i] = current_threshold;
        else
            current_threshold = lambdas[i];
    }

    // /* ---------- New: Print [0.9999 quantile, max value] for each partition ---------- */
    // fprintf(stderr, "\n==== Each partition 0.9999 quantile -> max value ====\n");
    // for (int b = 0; b < N; ++b) {
    //     auto &v = buf[b];
    //     if (v.empty()) {
    //         fprintf(stderr, "bucket %3d : empty! get-%.6f\n", b, lambdas[b]);
    //         continue;
    //     }
    //     /* First find 0.9999 quantile */
    //     int64_t k = (int64_t)(quantile * (v.size() - 1));
    //     std::nth_element(v.begin(), v.begin() + k, v.end());
    //     float q9999 = v[k];
    //     /* Then find max value */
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

    // // Make it monotonically increasing
    // float current_threshold = lambdas[N - 1];
    //     for (int i = N - 2; i >= 0; --i) {
    //         if (lambdas[i] < current_threshold) 
    //             lambdas[i] = current_threshold;
    //         else 
    //             current_threshold = lambdas[i];
            
    // }

    // std::cout << "lambdas (monotonic): ";
    // for(int i=0; i<N; i++){
    //     std::cout << std::fixed << std::setprecision(3) << lambdas[i] << ", ";
    // }
    // std::cout << std::endl;


}


static inline bool cpu_has_avx512() {
    return __builtin_cpu_supports("avx512f");
}

#ifdef __AVX2__
#  pragma message("AVX2 macro is ON in index_ivf_clip.cpp")
#else
#  pragma message("AVX2 macro is OFF in index_ivf_clip.cpp")
#endif // __AVX2__

/* ---------- AVX512 ---------- */
#ifdef __AVX512F__
#  pragma message("AVX512F macro is ON in index_ivf_clip.cpp")
#else
#  pragma message("AVX512F macro is OFF in index_ivf_clip.cpp")
#endif // __AVX512F__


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
    /* Tail scalar */
    for (; j < n; ++j)
        lower[j] = coarse[j] * factor;
}

float IndexIVFCLIP::get_lambda_by_par(float coarse_d2) const{
    int idx = (int)((coarse_d2 - minDist) / step);
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    return this->lambdas[idx];
}

void IndexIVFCLIP::clear()
{
    // 1. Clear distance records (but don't shrink, keep capacity)
    for (auto& vec : dists_) {
        vec.clear();
    }

    // 2. Clear lambdas (usually reassigned after compute_lambda_xxx)
    lambdas.clear();

    // 3. Clear inverted lists: reset size but keep allocated memory
    auto* ail = dynamic_cast<faiss::ArrayInvertedLists*>(this->invlists);
    if (!ail) {
        throw std::runtime_error(
            "clear_for_readd requires ArrayInvertedLists backend");
    }

    for (size_t l = 0; l < this->nlist; l++) {
        ail->resize(l, 0);   // Don't free, just set length=0
    }

    // 4. Reset ntotal
    this->ntotal = 0;

}


 void IndexIVFCLIP::search_adaptive(
    faiss::idx_t n,                    // batch size
    const float *x,             // n x d query matrix
    faiss::idx_t k,                    // Top-k
    float *distances,           // out: n x k distances
    faiss::idx_t *labels,              // out: n x k IDs
    const faiss::IVFSearchParameters *params,
    faiss::IndexIVFStats *stats) const
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const faiss::IDSelector *sel   = params ? params->sel : nullptr;

    if (stats) stats->reset();
    int64_t actual_scanlist = 0, total_scanobj = 0, actual_scanobj = 0;

    /* Allocate buffers once, reuse outside threads */
    std::vector<faiss::idx_t> all_keys(n * nlist);
    std::vector<float> all_coarse(n * nlist);

    /* ========== 1. Batch coarse quantization ========== */
    quantizer_holder->search(n, x, nlist, all_coarse.data(), all_keys.data());

    /* ========== 2. Per-query parallelism ========== */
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

        /* ----- 2.4 Check each probed list's (potentially non-monotonic) lower bound ----- */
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
                continue;
            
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


void IndexIVFCLIP::search_preassigned_origin(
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

    // if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    // faiss::idx_t actual_scanobj = 0;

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
                if (scan_prefetch_step && scan_prefetch_step < list_size - j) {
                    _mm_prefetch((const char*)(codes + (j + scan_prefetch_step) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + scan_prefetch_step), _MM_HINT_T0);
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

/* ---------- Override search_preassigned (lb up) ---------- */
void IndexIVFCLIP::search_preassigned(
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

    // if (stats) stats->reset();

    faiss::idx_t total_scanlist = 0;
    faiss::idx_t actual_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;
    double exact_distance_time_ms = 0.0;
    double pruning_time_ms = 0.0;

    /* ---------- Query-level parallelism ---------- */
    #pragma omp parallel for reduction(+ : total_scanlist, actual_scanlist, total_scanobj, actual_scanobj, exact_distance_time_ms, pruning_time_ms) if (n > 1)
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
        double exact_distance_time_ms_i = 0.0;
        double pruning_time_ms_i = 0.0;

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
            const auto pruning_t0 = std::chrono::steady_clock::now();
            const faiss::idx_t list_no = key[ik];
            if (UNLIKELY(list_no < 0)) continue;
            const size_t list_size = invlists->list_size(list_no);

            const float coarse_d2      = coarse_d[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            float lambda = this->get_lambda_by_par(coarse_d2);

            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if(lower_lb > cur_maxDist) {
                pruning_time_ms_i += vlsm::utils::ms_elapsed(pruning_t0, std::chrono::steady_clock::now());
                continue;
            }
            
            actual_scanlist_i++;
            if (UNLIKELY(list_size == 0)) {
                pruning_time_ms_i += vlsm::utils::ms_elapsed(pruning_t0, std::chrono::steady_clock::now());
                continue;
            }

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
                if(UNLIKELY(D <= 0.f)) {
                    pruning_time_ms_i += vlsm::utils::ms_elapsed(pruning_t0, std::chrono::steady_clock::now());
                    continue;
                }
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
            pruning_time_ms_i += vlsm::utils::ms_elapsed(pruning_t0, std::chrono::steady_clock::now());

            size_t vecn_num = (ub_b_idx - lb_b_idx);
            actual_scanobj_i += vecn_num;

            // Batch update heap
            float tmp_dists[BATCH_SIZE];
            faiss::idx_t tmp_ids[BATCH_SIZE];
            int n_tmp = 0;
            const auto exact_t0 = std::chrono::steady_clock::now();

            for(size_t j = lb_b_idx; j < ub_b_idx; j++){ 

                if (scan_prefetch_step && scan_prefetch_step < size_t(ub_b_idx) - j) {
                    _mm_prefetch((const char*)(codes + (j + scan_prefetch_step) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + scan_prefetch_step), _MM_HINT_T0);
                }

                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 
                // if (exact < cur_maxDist){ 
                //     faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]); 
                //     cur_maxDist = simi[0]; 
                // } 

                if (exact < simi[0]) {
                    if (immediate_heap_update) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]);
                        cur_maxDist = simi[0];
                        continue;
                    }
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
            exact_distance_time_ms_i += vlsm::utils::ms_elapsed(exact_t0, std::chrono::steady_clock::now());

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
        exact_distance_time_ms += exact_distance_time_ms_i;
        pruning_time_ms += pruning_time_ms_i;
    }  // omp over

    if (stats) {
        stats->nq           += n;
        stats->nlist        += actual_scanlist;
        stats->ndis         += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->total_scanlist += total_scanlist;
        my_st->total_scanobj += total_scanobj;
        my_st->exact_distance_time_ms += exact_distance_time_ms;
        my_st->pruning_time_ms += pruning_time_ms;
    }
}

void IndexIVFCLIP::search_preassigned_global(
    faiss::idx_t n,                    // [in] number of query vectors (batch size)
    const float* x,                    // [in] query vector matrix, size n x d, row-major
    faiss::idx_t k,                    // [in] Top-k results to return
    const faiss::idx_t* keys,          // [in] n x nprobe inverted list IDs, row-major
    const float* coarse_dis,           // [in] n x nprobe squared distances from query to centroids, row-major
    float* distances,                  // [in & out] current nearest k distances
    faiss::idx_t* labels,              // [in & out] current nearest k IDs       
    faiss::idx_t* map_ids,             // [in] global id map
    bool store_pairs,                  // [in] whether to return (list_no, offset) as labels (usually false)
    const faiss::IVFSearchParameters* params, // [in] can override nprobe/max_codes/sel, nullptr uses class members
    faiss::IndexIVFStats* stats               // [out] statistics for scan volume, heap updates, etc., can be nullptr
    ) const 
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    // if (stats) stats->reset();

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

        /* Unique heap for single query */
        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        float* simi = distances + i * k;
        faiss::idx_t* idxi = labels + i * k;
        float cur_maxDist = simi[0];

        size_t total_scanlist_i = nprobe, actual_scanlist_i = 0, total_scanobj_i = 0, actual_scanobj_i = 0;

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
            float lambda = this->get_lambda_by_par(coarse_d2);

            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if(lower_lb > cur_maxDist)
                continue;
            
            actual_scanlist_i++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict dist_tab     = dists_[list_no].data();
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- Prefetch first cache line ---------- */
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
                //     faiss::heap_replace_top<HeapForL2>(k, simi, idxi, exact, map_ids[ids[j]]); 
                //     cur_maxDist = simi[0]; 
                // } 

                if (exact < simi[0]) {
                    tmp_dists[n_tmp] = exact;
                    tmp_ids[n_tmp] = map_ids[ids[j]];
                    n_tmp++;
            
                    if (n_tmp == BATCH_SIZE) {
                        faiss::heap_addn<HeapForL2>(k, simi, idxi,
                                                    tmp_dists, tmp_ids, n_tmp);
                        n_tmp = 0;
                        cur_maxDist = simi[0]; 
                    }
                }
            
            }

            if (n_tmp > 0) {
                faiss::heap_addn<HeapForL2>(k, simi, idxi, tmp_dists, tmp_ids, n_tmp);
                cur_maxDist = simi[0]; 
            }

        }  // nprobe over

        /* Write back results */
        // faiss::heap_reorder<HeapForL2>(k, simi, idxi);

        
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

void IndexIVFCLIP::search_preassigned_alabation(
        faiss::idx_t n,                    // [in] number of query vectors (batch size)
        const float* x,                    // [in] query vector matrix, size n x d, row-major
        faiss::idx_t k,                    // [in] Top-k results to return
        const faiss::idx_t* keys,          // [in] n x nprobe inverted list IDs, row-major
        const float* coarse_dis,           // [in] n x nprobe squared distances from query to centroids, row-major
        float* distances,                  // [out] n x k nearest distances array, row-major
        faiss::idx_t* labels,              // [out] n x k nearest vector IDs, row-major
        bool store_pairs,                  // [in] whether to return (list_no, offset) as labels (usually false)
        const faiss::IVFSearchParameters* params,  // [in] can override nprobe/max_codes/sel, nullptr uses class members
        faiss::IndexIVFStats* stats,               // [out] statistics for scan volume, heap updates, etc., can be nullptr
        size_t control                    // [in] 0-default both prunings used, 1-only inter-cluster pruning 2-only intra-cluster pruning
        ) const
{
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    const size_t max_codes = params ? params->max_codes : this->max_codes;
    const faiss::IDSelector* sel = params ? params->sel : nullptr;

    // if (stats) stats->reset();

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

        /* Unique heap for single query */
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
            float lambda = this->get_lambda_by_par(coarse_d2);
            const float lower_lb = coarse_d2 * (1 - lambda * lambda);

            if(control !=2 && lower_lb > cur_maxDist)
                // break;
                continue;
            
            actual_scanlist_i++;
            if (UNLIKELY(list_size == 0)) continue;

            const faiss::idx_t* __restrict ids   = invlists->get_ids(list_no);
            const float* __restrict codes        = reinterpret_cast<const float*>(invlists->get_codes(list_no));

            /* ---------- Prefetch first cache line ---------- */
           _mm_prefetch((const char*)ids, _MM_HINT_T0);
           _mm_prefetch((const char*)codes, _MM_HINT_T0);

            /* ---------- Get data indices where lb <= cur_maxDist ---------- */
            int lb_b_idx = 0;
            int ub_b_idx = list_size;
            if(idxi[0] != -1 && control != 1 && lower_lb <= cur_maxDist) {
                // Inter-cluster-only scans do not need the intra-cluster table.
                const float* __restrict dist_tab = dists_[list_no].data();
                _mm_prefetch(reinterpret_cast<const char*>(dist_tab), _MM_HINT_T0);
                const float coarse_d2_sqrt = std::sqrt(coarse_d2);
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

                if (scan_prefetch_step && scan_prefetch_step < size_t(ub_b_idx) - j) {
                    _mm_prefetch((const char*)(codes + (j + scan_prefetch_step) * d), _MM_HINT_T0);
                    _mm_prefetch((const char*)(ids + j + scan_prefetch_step), _MM_HINT_T0);
                }

                float exact = faiss::fvec_L2sqr(q, codes + j * d, d); 

                if (exact < simi[0]) {
                    if (immediate_heap_update) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]);
                        cur_maxDist = simi[0];
                        continue;
                    }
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

void IndexIVFCLIP::search(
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

    if (stats) {
        const auto coarse_t0 = std::chrono::steady_clock::now();
        quantizer_holder->search(n, x, nprobe, coarse_dis.data(), keys.data());
        const auto coarse_t1 = std::chrono::steady_clock::now();
        auto* my_st = reinterpret_cast<MyIVFStats*>(stats);
        my_st->coarse_quantization_time_ms += vlsm::utils::ms_elapsed(coarse_t0, coarse_t1);
    } else {
        quantizer_holder->search(n, x, nprobe, coarse_dis.data(), keys.data());
    }

    search_preassigned(n, x, k, keys.data(), coarse_dis.data(),
                       distances, labels, false, nullptr, stats);
}

void IndexIVFCLIP::search_global(faiss::idx_t n,                    
                                        const float *x,                    
                                        faiss::idx_t k,                    
                                        float *distances,                  
                                        faiss::idx_t *labels,
                                        faiss::idx_t* map_ids,          
                                        const faiss::IVFSearchParameters *params,
                                        faiss::IndexIVFStats *stats) const
{
    
    std::vector<faiss::idx_t> keys(nprobe);
    std::vector<float> coarse_dis(nprobe);

    quantizer_holder->search(n, x, nprobe,
                            coarse_dis.data(), keys.data());

    search_preassigned_global(n, x, k, keys.data(), coarse_dis.data(), distances, labels, map_ids, false, nullptr, stats);
}

void IndexIVFCLIP::search_origin(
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

void IndexIVFCLIP::search_alabation(faiss::idx_t n,
                                          const float *x,
                                          faiss::idx_t k,
                                          float *distances,
                                          faiss::idx_t *labels,             
                                          const faiss::IVFSearchParameters *params,
                                          faiss::IndexIVFStats *stats, 
                                          size_t control) const
{
    std::vector<faiss::idx_t> keys(nprobe);
    std::vector<float> coarse_dis(nprobe);

    quantizer_holder->search(n, x, nprobe,
                            coarse_dis.data(), keys.data());

    search_preassigned_alabation(n, x, k, keys.data(), coarse_dis.data(),
                       distances, labels, false, nullptr, stats, control); 
}

LowerBoundCountStats IndexIVFCLIP::analyze_lower_bound_counts(
    faiss::idx_t n,
    const float* x,
    const float* cur_max_dists,
    size_t nprobe_eval) const
{
    auto percentile = [](std::vector<double> values, double p) -> double {
        if (values.empty()) {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const double pos = p * static_cast<double>(values.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        if (lo == hi) {
            return values[lo];
        }
        const double w = pos - static_cast<double>(lo);
        return values[lo] * (1.0 - w) + values[hi] * w;
    };

    auto summarize_ranks = [&](const std::vector<double>& ranks)
        -> LowerBoundCountStats::RankSummary {
        LowerBoundCountStats::RankSummary summary;
        if (ranks.empty()) {
            return summary;
        }

        double sum = 0.0;
        for (double rank : ranks) {
            sum += rank;
        }
        summary.min = percentile(ranks, 0.0);
        summary.q1 = percentile(ranks, 0.25);
        summary.mean = sum / static_cast<double>(ranks.size());
        summary.q3 = percentile(ranks, 0.75);
        summary.max = percentile(ranks, 1.0);
        return summary;
    };

    LowerBoundCountStats stats_out;
    if (n <= 0 || !cur_max_dists) {
        return stats_out;
    }

    const size_t total_lists = this->nlist;
    const size_t eval_nprobe = std::min(nprobe_eval, total_lists);

    std::vector<faiss::idx_t> all_keys(n * total_lists);
    std::vector<float> all_coarse(n * total_lists);
    quantizer_holder->search(n, x, total_lists, all_coarse.data(), all_keys.data());

    double total_all_clusters = 0.0;
    double total_topnprobe_clusters = 0.0;
    std::vector<double> all_ranks;

    for (faiss::idx_t qi = 0; qi < n; ++qi) {
        const float cur_maxDist = cur_max_dists[qi];
        const float* coarse_row = all_coarse.data() + qi * total_lists;

        size_t all_clusters_le = 0;
        size_t topnprobe_clusters_le = 0;

        for (size_t li = 0; li < total_lists; ++li) {
            const float coarse_d2 = coarse_row[li];
            const float lambda = this->get_lambda_by_par(coarse_d2);
            const float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if (lower_lb <= cur_maxDist) {
                ++all_clusters_le;
                all_ranks.push_back(static_cast<double>(li + 1));
                if (li < eval_nprobe) {
                    ++topnprobe_clusters_le;
                }
            }
        }

        total_all_clusters += all_clusters_le;
        total_topnprobe_clusters += topnprobe_clusters_le;
    }

    stats_out.avg_all_clusters_le_cur_maxdist = total_all_clusters / n;
    stats_out.avg_topnprobe_clusters_le_cur_maxdist = total_topnprobe_clusters / n;
    stats_out.all_rank_summary = summarize_ranks(all_ranks);
    return stats_out;
}


void IndexIVFCLIP::save_index(const std::string& bin_path) const 
{
    FILE* f = std::fopen(bin_path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_index(): can not open " + bin_path);

    /* 1. Meta information */
    faiss::idx_t ncent = quantizer_holder->ntotal;

    // Automatically select version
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
        size_t N64 = N;
        vlsm::utils::_write(f, &minDist);
        // vlsm::utils::_write(f, &maxDist);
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
        // version=2, 32-bit storage
        uint32_t N32 = (uint32_t)N;
        vlsm::utils::_write(f, &minDist);
        // vlsm::utils::_write(f, &maxDist);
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

    /* 2. Quantizer centroids (only nlist x d floats) */
    const float* centroids = nullptr;
    if (auto* flat = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get()))
        centroids = reinterpret_cast<const float*>(flat->get_xb());
    if (!centroids) throw std::runtime_error("quantizer is not IndexFlat");
    vlsm::utils::_write(f, centroids, ncent * d);

    /* 3. Inverted lists: only write list-size + ids + dists_ (not codes) */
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


std::unique_ptr<IndexIVFCLIP>
IndexIVFCLIP::load_index(const std::string& bin_path,
                               const float* xb,
                               faiss::idx_t nb_) 
{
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
    std::vector<float> lambdas;
    // float minDist_, maxDist_, step_;
    float minDist_, step_;


    if (version == 3) {
        vlsm::utils::_read(f, &minDist_);
        // vlsm::utils::_read(f, &maxDist_);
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
        // vlsm::utils::_read(f, &maxDist_);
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
    if (lambdas.size() > 20) printf("... total %zu items\n", lambdas.size());
    else printf("\n");

    /* 2. Sanity check ----------------------------------------------*/
    constexpr size_t MAX_CENT = 1ULL << 30;   // 1G centroids
    if (ncent > MAX_CENT || d_ > 65536 || ncent <= 0 || d_ == 0)
        throw std::runtime_error("load_index(): ncent/d_ looks insane");

    /* 3. Rebuild quantizer ------------------------------------------*/
    std::vector<float> centroids(ncent * d_);
    vlsm::utils::_read(f, centroids.data(), ncent * d_);

    auto quantizer = std::make_unique<faiss::IndexFlat>(d_, mt);
    quantizer->add(ncent, centroids.data());

    /* 4. Create new empty index ----------------------------------------------*/
    auto* idx = new IndexIVFCLIP(std::move(quantizer), d_, nlist_, mt);
    idx->lambdas = std::move(lambdas);
    idx->dists_.resize(nlist_);
    idx->code_size = d_ * sizeof(float);
    idx->minDist = minDist_;
    // idx->maxDist = maxDist_;
    idx->step = step_;
    idx->N = N_;

    /* 5. Restore inverted lists --------------------------------------------*/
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
        // std::vector<float> dists_i = idx->get_dists(i);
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

    return std::unique_ptr<IndexIVFCLIP>(idx);
}

}
