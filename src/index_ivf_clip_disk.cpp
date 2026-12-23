#include "index_ivf_clip_disk.h"
#include "utils/utils.h"
#include <faiss/utils/Heap.h>
#include <algorithm>
#include <immintrin.h>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <sys/types.h>

namespace vlsm {

namespace {

struct AddTempRecordHeader {
    uint32_t list_no;
    float dist;
    faiss::idx_t id;
};

struct AddShardBucket {
    std::vector<uint8_t> codes;
    std::vector<faiss::idx_t> ids;
    std::vector<float> dists;
};

#if (defined(__GNUC__) || defined(__clang__)) && \
        (defined(__x86_64__) || defined(__i386__))
#define VLSM_X86_TARGET(name) __attribute__((target(name)))
#define VLSM_HAS_X86_TARGETS 1
#else
#define VLSM_X86_TARGET(name)
#define VLSM_HAS_X86_TARGETS 0
#endif

float byte_vec_l2sqr_scalar(const uint8_t* a, const uint8_t* b, size_t d) {
    float sum = 0.f;
    for (size_t i = 0; i < d; ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

float mixed_vec_l2sqr_scalar(const float* a, const uint8_t* b, size_t d) {
    float sum = 0.f;
    for (size_t i = 0; i < d; ++i) {
        const float diff = a[i] - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

void cos_components_scalar(const float* c,
                           const uint8_t* v,
                           const float* cq,
                           size_t d,
                           float& dot,
                           float& norm_cv) {
    dot = 0.f;
    norm_cv = 0.f;
    for (size_t i = 0; i < d; ++i) {
        const float cv_i = static_cast<float>(v[i]) - c[i];
        dot += cq[i] * cv_i;
        norm_cv += cv_i * cv_i;
    }
}

#if VLSM_HAS_X86_TARGETS
VLSM_X86_TARGET("avx2")
float byte_vec_l2sqr_avx2(const uint8_t* a, const uint8_t* b, size_t d) {
    size_t i = 0;
    __m256i acc = _mm256_setzero_si256();
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 31 < d; i += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i diff_lo = _mm256_sub_epi16(
            _mm256_unpacklo_epi8(va, zero), _mm256_unpacklo_epi8(vb, zero));
        const __m256i diff_hi = _mm256_sub_epi16(
            _mm256_unpackhi_epi8(va, zero), _mm256_unpackhi_epi8(vb, zero));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff_lo, diff_lo));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(diff_hi, diff_hi));
    }
    alignas(32) int partial[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(partial), acc);
    float sum = 0.f;
    for (int lane = 0; lane < 8; ++lane) sum += static_cast<float>(partial[lane]);
    for (; i < d; ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

VLSM_X86_TARGET("avx2")
float mixed_vec_l2sqr_avx2(const float* a, const uint8_t* b, size_t d) {
    size_t i = 0;
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7 < d; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b + i));
        const __m256 vb = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
        const __m256 diff = _mm256_sub_ps(va, vb);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
    }
    alignas(32) float partial[8];
    _mm256_store_ps(partial, acc);
    float sum = 0.f;
    for (float value : partial) sum += value;
    for (; i < d; ++i) {
        const float diff = a[i] - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

VLSM_X86_TARGET("avx2")
void cos_components_avx2(const float* c,
                         const uint8_t* v,
                         const float* cq,
                         size_t d,
                         float& dot,
                         float& norm_cv) {
    size_t i = 0;
    __m256 dot_acc = _mm256_setzero_ps();
    __m256 norm_acc = _mm256_setzero_ps();
    for (; i + 7 < d; i += 8) {
        const __m256 cv = _mm256_sub_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(v + i)))),
            _mm256_loadu_ps(c + i));
        dot_acc = _mm256_add_ps(dot_acc, _mm256_mul_ps(_mm256_loadu_ps(cq + i), cv));
        norm_acc = _mm256_add_ps(norm_acc, _mm256_mul_ps(cv, cv));
    }
    alignas(32) float dot_partial[8];
    alignas(32) float norm_partial[8];
    _mm256_store_ps(dot_partial, dot_acc);
    _mm256_store_ps(norm_partial, norm_acc);
    dot = 0.f;
    norm_cv = 0.f;
    for (int lane = 0; lane < 8; ++lane) {
        dot += dot_partial[lane];
        norm_cv += norm_partial[lane];
    }
    for (; i < d; ++i) {
        const float cv_i = static_cast<float>(v[i]) - c[i];
        dot += cq[i] * cv_i;
        norm_cv += cv_i * cv_i;
    }
}

VLSM_X86_TARGET("avx512f,avx512bw")
float byte_vec_l2sqr_avx512(const uint8_t* a, const uint8_t* b, size_t d) {
    size_t i = 0;
    __m512i acc = _mm512_setzero_si512();
    for (; i + 31 < d; i += 32) {
        const __m512i va = _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        const __m512i vb = _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m512i diff = _mm512_sub_epi16(va, vb);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(diff, diff));
    }
    alignas(64) int partial[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(partial), acc);
    float sum = 0.f;
    for (int lane = 0; lane < 16; ++lane) sum += static_cast<float>(partial[lane]);
    for (; i < d; ++i) {
        const float diff = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

VLSM_X86_TARGET("avx512f,avx512bw")
float mixed_vec_l2sqr_avx512(const float* a, const uint8_t* b, size_t d) {
    size_t i = 0;
    __m512 acc = _mm512_setzero_ps();
    for (; i + 15 < d; i += 16) {
        const __m512 va = _mm512_loadu_ps(a + i);
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m512 vb = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes));
        const __m512 diff = _mm512_sub_ps(va, vb);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(diff, diff));
    }
    alignas(64) float partial[16];
    _mm512_store_ps(partial, acc);
    float sum = 0.f;
    for (float value : partial) sum += value;
    for (; i < d; ++i) {
        const float diff = a[i] - static_cast<float>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

VLSM_X86_TARGET("avx512f,avx512bw")
void cos_components_avx512(const float* c,
                           const uint8_t* v,
                           const float* cq,
                           size_t d,
                           float& dot,
                           float& norm_cv) {
    size_t i = 0;
    __m512 dot_acc = _mm512_setzero_ps();
    __m512 norm_acc = _mm512_setzero_ps();
    for (; i + 15 < d; i += 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        const __m512 cv = _mm512_sub_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)), _mm512_loadu_ps(c + i));
        dot_acc = _mm512_add_ps(dot_acc, _mm512_mul_ps(_mm512_loadu_ps(cq + i), cv));
        norm_acc = _mm512_add_ps(norm_acc, _mm512_mul_ps(cv, cv));
    }
    alignas(64) float dot_partial[16];
    alignas(64) float norm_partial[16];
    _mm512_store_ps(dot_partial, dot_acc);
    _mm512_store_ps(norm_partial, norm_acc);
    dot = 0.f;
    norm_cv = 0.f;
    for (int lane = 0; lane < 16; ++lane) {
        dot += dot_partial[lane];
        norm_cv += norm_partial[lane];
    }
    for (; i < d; ++i) {
        const float cv_i = static_cast<float>(v[i]) - c[i];
        dot += cq[i] * cv_i;
        norm_cv += cv_i * cv_i;
    }
}
#endif

} // namespace

IndexIVFCLIPDisk::IndexIVFCLIPDisk(std::unique_ptr<faiss::Index> q,
                                   size_t d,
                                   size_t nlist,
                                   const std::string& data_path,
                                   size_t page_size,
                                   faiss::MetricType metric,
                                   SimdMode simd_mode)
    : faiss::IndexIVFFlat(q.get(), d, nlist, metric),
      minDist(-1.f),
      N(20),
      step(-1.f),
      lambdas(N, -2.f),
      quantizer_holder(std::move(q)),
      data_path(data_path),
      list_sizes(nlist, 0),
      list_ids(nlist),
      page_size(page_size),
      vectors_per_page(0),
      list_page_offsets(nlist, 0),
      list_page_counts(nlist, 0),
      dists_(nlist) {
    this->own_fields = false;
    this->code_size = d;
    if (page_size == 0) {
        throw std::runtime_error("page_size must be > 0");
    }
    if (page_size % d != 0) {
        throw std::runtime_error("page_size must be a multiple of d");
    }
    vectors_per_page = page_size / d;
    if (vectors_per_page == 0) {
        throw std::runtime_error("page_size too small for one vector");
    }
    set_simd_mode(simd_mode);
}

bool IndexIVFCLIPDisk::is_simd_mode_supported(SimdMode mode) {
    if (mode == SimdMode::Auto || mode == SimdMode::Scalar) return true;
#if VLSM_HAS_X86_TARGETS
    __builtin_cpu_init();
    if (mode == SimdMode::AVX2) return __builtin_cpu_supports("avx2");
    if (mode == SimdMode::AVX512) {
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw");
    }
#endif
    return false;
}

const char* IndexIVFCLIPDisk::simd_mode_name(SimdMode mode) {
    switch (mode) {
        case SimdMode::Auto: return "auto";
        case SimdMode::Scalar: return "scalar";
        case SimdMode::AVX2: return "avx2";
        case SimdMode::AVX512: return "avx512";
    }
    return "unknown";
}

void IndexIVFCLIPDisk::set_simd_mode(SimdMode mode) {
    if (!is_simd_mode_supported(mode)) {
        throw std::invalid_argument(
            std::string("SIMD mode '") + simd_mode_name(mode) +
            "' is not supported by this CPU/build");
    }
    simd_mode_ = mode;
    if (mode != SimdMode::Auto) {
        effective_simd_mode_ = mode;
    } else if (is_simd_mode_supported(SimdMode::AVX512)) {
        effective_simd_mode_ = SimdMode::AVX512;
    } else if (is_simd_mode_supported(SimdMode::AVX2)) {
        effective_simd_mode_ = SimdMode::AVX2;
    } else {
        effective_simd_mode_ = SimdMode::Scalar;
    }
}

SimdMode IndexIVFCLIPDisk::simd_mode() const {
    return simd_mode_;
}

SimdMode IndexIVFCLIPDisk::effective_simd_mode() const {
    return effective_simd_mode_;
}

uint8_t IndexIVFCLIPDisk::float_to_byte(float value) {
    if (value <= 0.f) return 0;
    if (value >= 255.f) return 255;
    return static_cast<uint8_t>(std::lround(value));
}

std::vector<uint8_t> IndexIVFCLIPDisk::float_to_bytes(faiss::idx_t n, size_t d, const float* x) {
    std::vector<uint8_t> out(static_cast<size_t>(n) * d);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = float_to_byte(x[i]);
    }
    return out;
}

float IndexIVFCLIPDisk::byte_vec_l2sqr(
        const uint8_t* a, const uint8_t* b, size_t d) const {
#if VLSM_HAS_X86_TARGETS
    switch (effective_simd_mode()) {
        case SimdMode::AVX512: return byte_vec_l2sqr_avx512(a, b, d);
        case SimdMode::AVX2: return byte_vec_l2sqr_avx2(a, b, d);
        default: break;
    }
#endif
    return byte_vec_l2sqr_scalar(a, b, d);
}

float IndexIVFCLIPDisk::mixed_vec_l2sqr(
        const float* a, const uint8_t* b, size_t d) const {
#if VLSM_HAS_X86_TARGETS
    switch (effective_simd_mode()) {
        case SimdMode::AVX512: return mixed_vec_l2sqr_avx512(a, b, d);
        case SimdMode::AVX2: return mixed_vec_l2sqr_avx2(a, b, d);
        default: break;
    }
#endif
    return mixed_vec_l2sqr_scalar(a, b, d);
}

float IndexIVFCLIPDisk::cos_theta_with_cq_byte(const float* c,
                                               const uint8_t* q,
                                               const uint8_t* v,
                                               const std::vector<float>& cq,
                                               float norm_cq) const {
    float dot = 0.f;
    float norm_cv = 0.f;
#if VLSM_HAS_X86_TARGETS
    switch (effective_simd_mode()) {
        case SimdMode::AVX512:
            cos_components_avx512(c, v, cq.data(), d, dot, norm_cv);
            break;
        case SimdMode::AVX2:
            cos_components_avx2(c, v, cq.data(), d, dot, norm_cv);
            break;
        default:
            cos_components_scalar(c, v, cq.data(), d, dot, norm_cv);
            break;
    }
#else
    cos_components_scalar(c, v, cq.data(), d, dot, norm_cv);
#endif

    constexpr float eps = 1e-8f;
    if (norm_cq < eps || norm_cv < eps) {
        return 0.f;
    }
    (void)q;
    return dot / std::sqrt(norm_cq * norm_cv);
}

void IndexIVFCLIPDisk::reset() {
    faiss::IndexIVFFlat::reset();
    for (auto& v : dists_) v.clear();
    for (auto& v : list_ids) v.clear();
    std::fill(list_sizes.begin(), list_sizes.end(), 0);
    std::fill(list_page_offsets.begin(), list_page_offsets.end(), 0);
    std::fill(list_page_counts.begin(), list_page_counts.end(), 0);
    ntotal = 0;

    if (!data_path.empty()) {
        FILE* fp = std::fopen(data_path.c_str(), "wb");
        if (fp) std::fclose(fp);
    }
}

void IndexIVFCLIPDisk::rebuild_offsets() {
    list_page_offsets.resize(nlist);
    list_page_counts.resize(nlist);
    uint64_t offset = 0;
    for (size_t l = 0; l < nlist; ++l) {
        size_t pages = 0;
        if (vectors_per_page > 0) {
            pages = (list_sizes[l] + vectors_per_page - 1) / vectors_per_page;
        }
        list_page_offsets[l] = offset;
        list_page_counts[l] = pages;
        offset += static_cast<uint64_t>(pages) * page_size;
    }
}

void IndexIVFCLIPDisk::read_list_page(FILE* fp,
                                      size_t list_no,
                                      size_t page_no,
                                      std::vector<uint8_t>& out) const {
    out.clear();
    out.resize(vectors_per_page * d);
    uint64_t offset = list_page_offsets[list_no] +
                      static_cast<uint64_t>(page_no) * page_size;
    if (fseeko(fp, static_cast<off_t>(offset), SEEK_SET) != 0) {
        throw std::runtime_error("read_list_page(): fseeko failed");
    }
    size_t nread = std::fread(out.data(), sizeof(uint8_t), out.size(), fp);
    if (nread != out.size()) {
        throw std::runtime_error("read_list_page(): fread failed");
    }
}

void IndexIVFCLIPDisk::read_list_vector(FILE* fp,
                                        size_t list_no,
                                        size_t idx,
                                        uint8_t* out) const {
    size_t page_no = idx / vectors_per_page;
    size_t offset_in_page = idx % vectors_per_page;
    std::vector<uint8_t> page;
    read_list_page(fp, list_no, page_no, page);
    std::memcpy(out, page.data() + offset_in_page * d, d * sizeof(uint8_t));
}

void IndexIVFCLIPDisk::train(faiss::idx_t n, const uint8_t* x) {
    std::vector<float> x_float(static_cast<size_t>(n) * d);
    for (size_t i = 0; i < x_float.size(); ++i) {
        x_float[i] = static_cast<float>(x[i]);
    }
    faiss::IndexIVFFlat::train(n, x_float.data());
}

void IndexIVFCLIPDisk::add(faiss::idx_t n, const float* x) {
    std::vector<uint8_t> x_byte = float_to_bytes(n, d, x);
    add(n, x_byte.data());
}

void IndexIVFCLIPDisk::add(faiss::idx_t n, const uint8_t* x) {
    if (n == 0) return;
    if (ntotal != 0) {
        throw std::runtime_error("IndexIVFCLIPDisk::add only supports initial build; call reset() first");
    }
    if (data_path.empty()) {
        throw std::runtime_error("IndexIVFCLIPDisk::add requires a valid data_path");
    }

    namespace fs = std::filesystem;

    const fs::path temp_dir = data_path + ".add_tmp";
    const size_t num_shards = std::max<size_t>(1, std::min<size_t>(nlist, 32));
    std::vector<std::vector<fs::path>> shard_paths;
    std::vector<std::vector<FILE*>> shard_fps;
    FILE* fp = nullptr;

    auto cleanup = [&]() {
        for (auto& thread_files : shard_fps) {
            for (FILE*& shard_fp : thread_files) {
                if (shard_fp) {
                    std::fclose(shard_fp);
                    shard_fp = nullptr;
                }
            }
        }
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
        std::error_code ec;
        if (fs::exists(temp_dir, ec)) {
            fs::remove_all(temp_dir, ec);
        }
    };

    try {
        std::error_code ec;
        if (fs::exists(temp_dir, ec)) {
            fs::remove_all(temp_dir, ec);
        }
        if (!fs::create_directories(temp_dir, ec) && ec) {
            throw std::runtime_error("IndexIVFCLIPDisk::add failed to create temp dir");
        }

        std::fill(list_sizes.begin(), list_sizes.end(), 0);
        std::fill(list_page_offsets.begin(), list_page_offsets.end(), 0);
        std::fill(list_page_counts.begin(), list_page_counts.end(), 0);
        for (auto& ids : list_ids) ids.clear();
        for (auto& dis : dists_) dis.clear();

        std::printf("[add] pass 1/2: assigning %" PRId64 " vectors to coarse lists\n", static_cast<int64_t>(n));
        constexpr size_t add_float_budget_bytes = 64ull * 1024ull * 1024ull;
        const size_t elems_per_chunk = std::max<size_t>(1, add_float_budget_bytes / (sizeof(float) * d));
        const size_t chunk_size = std::min<size_t>(static_cast<size_t>(n), elems_per_chunk);
        const size_t nchunks = (static_cast<size_t>(n) + chunk_size - 1) / chunk_size;
        const int max_threads = std::max(1, omp_get_max_threads());
        const int nthreads = std::max(1, std::min<int>(max_threads, static_cast<int>(nchunks)));
        const faiss::idx_t base_id = ntotal;

        shard_paths.assign(static_cast<size_t>(nthreads), std::vector<fs::path>(num_shards));
        shard_fps.assign(static_cast<size_t>(nthreads), std::vector<FILE*>(num_shards, nullptr));
        for (int tid = 0; tid < nthreads; ++tid) {
            for (size_t s = 0; s < num_shards; ++s) {
                shard_paths[tid][s] = temp_dir / ("thread_" + std::to_string(tid) +
                                                  "_shard_" + std::to_string(s) + ".bin");
                shard_fps[tid][s] = std::fopen(shard_paths[tid][s].string().c_str(), "wb");
                if (!shard_fps[tid][s]) {
                    throw std::runtime_error("IndexIVFCLIPDisk::add failed to open thread shard temp file");
                }
            }
        }

        std::vector<std::vector<size_t>> thread_list_sizes(static_cast<size_t>(nthreads),
                                                           std::vector<size_t>(nlist, 0));
        std::atomic<size_t> processed_vectors{0};
        std::atomic<int> next_report_pct{5};

        #pragma omp parallel num_threads(nthreads)
        {
            const int tid = omp_get_thread_num();
            std::vector<float> x_float(chunk_size * d);
            std::vector<faiss::idx_t> assigned(chunk_size);
            std::vector<float> coarse_dis(chunk_size);
            auto& local_counts = thread_list_sizes[static_cast<size_t>(tid)];
            auto& local_fps = shard_fps[static_cast<size_t>(tid)];

            #pragma omp for schedule(static)
            for (size_t chunk_idx = 0; chunk_idx < nchunks; ++chunk_idx) {
                const size_t chunk_begin = chunk_idx * chunk_size;
                const size_t chunk_n = std::min(chunk_size, static_cast<size_t>(n) - chunk_begin);
                for (size_t i = 0; i < chunk_n; ++i) {
                    const uint8_t* src = x + (chunk_begin + i) * d;
                    float* dst = x_float.data() + i * d;
                    for (size_t j = 0; j < d; ++j) {
                        dst[j] = static_cast<float>(src[j]);
                    }
                }

                quantizer_holder->search(
                    static_cast<faiss::idx_t>(chunk_n),
                    x_float.data(),
                    1,
                    coarse_dis.data(),
                    assigned.data());

                for (size_t i = 0; i < chunk_n; ++i) {
                    float dis = coarse_dis[i];
                    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
                        dis = -std::sqrt(dis);
                    } else {
                        dis = std::sqrt(dis);
                    }

                    const size_t list_no = static_cast<size_t>(assigned[i]);
                    AddTempRecordHeader hdr{
                        static_cast<uint32_t>(list_no),
                        dis,
                        base_id + static_cast<faiss::idx_t>(chunk_begin + i),
                    };

                    FILE* shard_fp = local_fps[list_no % num_shards];
                    if (std::fwrite(&hdr, sizeof(hdr), 1, shard_fp) != 1 ||
                        std::fwrite(x + (chunk_begin + i) * d, sizeof(uint8_t), d, shard_fp) != d) {
                        throw std::runtime_error("IndexIVFCLIPDisk::add failed to spill shard record");
                    }

                    local_counts[list_no]++;
                }

                const size_t now_processed = processed_vectors.fetch_add(chunk_n) + chunk_n;
                int expected = next_report_pct.load();
                while (expected <= 100 &&
                       now_processed * 100 >= static_cast<size_t>(expected) * static_cast<size_t>(n) &&
                       !next_report_pct.compare_exchange_weak(expected, expected + 5)) {
                }
                if (expected <= 100 &&
                    now_processed * 100 >= static_cast<size_t>(expected) * static_cast<size_t>(n)) {
                    #pragma omp critical(add_progress_log)
                    {
                        std::printf("[add] pass 1/2 progress %d%% (%zu / %zu), thread %d finished chunk %zu / %zu\n",
                                    expected,
                                    now_processed,
                                    static_cast<size_t>(n),
                                    tid,
                                    chunk_idx + 1,
                                    nchunks);
                    }
                }
            }
        }

        for (int tid = 0; tid < nthreads; ++tid) {
            for (size_t l = 0; l < nlist; ++l) {
                list_sizes[l] += thread_list_sizes[static_cast<size_t>(tid)][l];
            }
        }
        std::printf("[add] pass 1/2 finished\n");

        for (auto& thread_files : shard_fps) {
            for (FILE*& shard_fp : thread_files) {
                std::fclose(shard_fp);
                shard_fp = nullptr;
            }
        }

        rebuild_offsets();

        fp = std::fopen(data_path.c_str(), "wb+");
        if (!fp) {
            throw std::runtime_error("IndexIVFCLIPDisk::add can not open data_path for final write");
        }

        const size_t progress_step = std::max<size_t>(1, num_shards / 20);
        std::vector<uint8_t> record_code(d);
        std::vector<uint8_t> page(vectors_per_page * d, 0);

        std::printf("[add] pass 2/2: sorting shard data and writing final pages\n");
        for (size_t s = 0; s < num_shards; ++s) {
            if (s % progress_step == 0 || s + 1 == num_shards) {
                const size_t pct = std::min<size_t>(100, ((s + 1) * 100) / num_shards);
                std::printf("[add] pass 2/2 progress %zu%%, shard %zu / %zu\n", pct, s + 1, num_shards);
            }

            std::vector<size_t> shard_lists;
            for (size_t l = s; l < nlist; l += num_shards) {
                if (list_sizes[l] == 0) continue;
                shard_lists.push_back(l);
                list_ids[l].clear();
                list_ids[l].resize(list_sizes[l]);
                dists_[l].clear();
                dists_[l].resize(list_sizes[l]);
            }
            if (shard_lists.empty()) continue;

            std::vector<AddShardBucket> buckets(nlist);
            std::vector<size_t> fill_counts(nlist, 0);
            for (size_t list_no : shard_lists) {
                buckets[list_no].codes.resize(list_sizes[list_no] * d);
                buckets[list_no].ids.resize(list_sizes[list_no]);
                buckets[list_no].dists.resize(list_sizes[list_no]);
            }

            for (int tid = 0; tid < nthreads; ++tid) {
                FILE* shard_in = std::fopen(shard_paths[static_cast<size_t>(tid)][s].string().c_str(), "rb");
                if (!shard_in) {
                    throw std::runtime_error("IndexIVFCLIPDisk::add failed to reopen shard temp file");
                }

                AddTempRecordHeader hdr{};
                while (std::fread(&hdr, sizeof(hdr), 1, shard_in) == 1) {
                    if (std::fread(record_code.data(), sizeof(uint8_t), d, shard_in) != d) {
                        std::fclose(shard_in);
                        throw std::runtime_error("IndexIVFCLIPDisk::add failed to read shard record");
                    }
                    const size_t list_no = hdr.list_no;
                    const size_t pos = fill_counts[list_no]++;
                    auto& bucket = buckets[list_no];
                    bucket.ids[pos] = hdr.id;
                    bucket.dists[pos] = hdr.dist;
                    std::memcpy(bucket.codes.data() + pos * d, record_code.data(), d * sizeof(uint8_t));
                }
                std::fclose(shard_in);
            }

            for (size_t list_no : shard_lists) {
                const size_t cnt = list_sizes[list_no];
                auto& bucket = buckets[list_no];
                std::vector<uint32_t> ord(cnt);
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(),
                          [&](uint32_t a, uint32_t b) { return bucket.dists[a] < bucket.dists[b]; });

                if (fseeko(fp, static_cast<off_t>(list_page_offsets[list_no]), SEEK_SET) != 0) {
                    throw std::runtime_error("IndexIVFCLIPDisk::add failed to seek final data file");
                }

                size_t page_fill = 0;
                std::fill(page.begin(), page.end(), 0);
                for (size_t j = 0; j < cnt; ++j) {
                    const uint32_t src = ord[j];
                    list_ids[list_no][j] = bucket.ids[src];
                    dists_[list_no][j] = bucket.dists[src];
                    std::memcpy(page.data() + page_fill * d,
                                bucket.codes.data() + static_cast<size_t>(src) * d,
                                d * sizeof(uint8_t));
                    page_fill++;

                    if (page_fill == vectors_per_page) {
                        if (std::fwrite(page.data(), sizeof(uint8_t), page.size(), fp) != page.size()) {
                            throw std::runtime_error("IndexIVFCLIPDisk::add failed to write final page");
                        }
                        page_fill = 0;
                        std::fill(page.begin(), page.end(), 0);
                    }
                }

                if (page_fill != 0) {
                    if (std::fwrite(page.data(), sizeof(uint8_t), page.size(), fp) != page.size()) {
                        throw std::runtime_error("IndexIVFCLIPDisk::add failed to write tail page");
                    }
                }
            }
        }

        ntotal += n;
        cleanup();
        std::printf("[add] finished, ntotal=%" PRId64 "\n", static_cast<int64_t>(ntotal));
    } catch (...) {
        cleanup();
        throw;
    }
}

void IndexIVFCLIPDisk::compute_lambda_by_par(int nq,
                                             const float* q,
                                             int n_q,
                                             int n_c,
                                             int N_,
                                             float quantile) {
    std::vector<uint8_t> q_byte = float_to_bytes(nq, d, q);
    compute_lambda_by_par(nq, q_byte.data(), n_q, n_c, N_, quantile);
}

void IndexIVFCLIPDisk::compute_lambda_by_par(int nq,
                                             const uint8_t* q,
                                             int n_q,
                                             int n_c,
                                             int N_,
                                             float quantile) {
    if (ntotal == 0) return;
    if (n_q > nq) n_q = nq;

    std::vector<faiss::idx_t> sqid;
    sqid.reserve(n_q);
    std::mt19937 rng(12345);
    std::uniform_int_distribution<faiss::idx_t> dist(0, nq - 1);
    for (int i = 0; i < n_q; ++i) sqid.push_back(dist(rng));

    using DistancePair = std::pair<float, float>;
    std::vector<DistancePair> collect_pairs;
    collect_pairs.reserve(nlist * static_cast<size_t>(n_q));

    const faiss::IndexFlat* quant = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get());
    const float* centroids = quant ? quant->get_xb() : nullptr;
    if (!centroids) {
        throw std::runtime_error("compute_lambda_by_par requires IndexFlat quantizer");
    }

    FILE* fp = std::fopen(data_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("compute_lambda_by_par can not open data_path");

    std::vector<uint8_t> page_buf;
    std::vector<float> cq(d);
    for (size_t l = 0; l < nlist; ++l) {
        size_t sz = list_sizes[l];
        if (sz == 0) continue;

        const float* c = centroids + l * d;
        const std::vector<faiss::idx_t>& ids = list_ids[l];
        const int n_sample = std::min(n_c, static_cast<int>(sz));
        if (n_sample <= 0) continue;

        std::uniform_int_distribution<faiss::idx_t> dist_list(0, sz - 1);
        for (int qi = 0; qi < n_q; ++qi) {
            int qid = sqid[qi];
            const uint8_t* q_val = q + static_cast<size_t>(qid) * d;
            float dist_qc = mixed_vec_l2sqr(c, q_val, d);

            for (size_t j = 0; j < d; ++j) {
                cq[j] = static_cast<float>(q_val[j]) - c[j];
            }
            const float norm_cq = faiss::fvec_norm_L2sqr(cq.data(), d);

            std::vector<size_t> sampled_pos;
            sampled_pos.reserve(n_sample);
            for (int i = 0; i < n_sample; ++i) {
                size_t pos = static_cast<size_t>(dist_list(rng));
                if (pos < ids.size() && qid != ids[pos]) {
                    sampled_pos.push_back(pos);
                }
            }
            if (sampled_pos.empty()) {
                collect_pairs.emplace_back(dist_qc, -2.f);
                continue;
            }

            std::sort(sampled_pos.begin(), sampled_pos.end());
            sampled_pos.erase(std::unique(sampled_pos.begin(), sampled_pos.end()), sampled_pos.end());

            float gmax = -2.f;
            size_t idx = 0;
            while (idx < sampled_pos.size()) {
                const size_t page_no = sampled_pos[idx] / vectors_per_page;
                read_list_page(fp, l, page_no, page_buf);

                do {
                    const size_t pos = sampled_pos[idx];
                    const size_t offset_in_page = pos % vectors_per_page;
                    const uint8_t* v = page_buf.data() + offset_in_page * d;
                    float cth = cos_theta_with_cq_byte(c, q_val, v, cq, norm_cq);
                    if (cth > gmax) gmax = cth;
                    ++idx;
                } while (idx < sampled_pos.size() && sampled_pos[idx] / vectors_per_page == page_no);
            }

            collect_pairs.emplace_back(dist_qc, gmax);
        }
    }

    std::fclose(fp);

    N = N_;
    lambdas.assign(N, -2.f);
    if (collect_pairs.empty()) {
        minDist = 0.f;
        step = 1.f;
        return;
    }

    std::sort(collect_pairs.begin(), collect_pairs.end(),
              [](const DistancePair& a, const DistancePair& b) { return a.first < b.first; });

    minDist = collect_pairs.front().first;
    float maxDist = collect_pairs.back().first;
    step = (maxDist - minDist) / N;
    if (step <= 1e-6f) step = 1e-6f;

    const int64_t M = collect_pairs.size();
    std::vector<std::vector<float>> buf(N);
    for (int64_t i = 0; i < M; ++i) {
        double pos = (collect_pairs[i].first - minDist) / step;
        int b = static_cast<int>(pos);
        if (b >= static_cast<int>(N)) b = static_cast<int>(N) - 1;
        buf[b].push_back(collect_pairs[i].second);
    }

    for (size_t b = 0; b < N; ++b) {
        auto& v = buf[b];
        if (v.empty()) continue;
        int64_t k = std::ceil(quantile * (v.size() - 1));
        std::nth_element(v.begin(), v.begin() + k, v.end());
        lambdas[b] = v[k];
    }

    if (N == 1) {
        if (std::abs(lambdas[0] + 2.0f) < 1e-6f) lambdas[0] = 1.0f;
        return;
    }

    if (std::abs(lambdas[0] + 2.0f) < 1e-6f) {
        lambdas[0] = std::abs(lambdas[1] + 2.0f) < 1e-6f ? 1.0f : lambdas[1];
    }
    if (std::abs(lambdas[N - 1]) + 2.0f < 1e-6f) {
        lambdas[N - 1] = std::abs(lambdas[N - 2] + 2.0f) < 1e-6f ? 1.0f : lambdas[N - 2];
    }
    for (size_t b = 1; b + 1 < N; ++b) {
        if (buf[b].empty()) {
            size_t non_empty_idx = b - 1;
            while (non_empty_idx > 0 && std::abs(lambdas[non_empty_idx] + 2.0f) < 1e-6f) {
                --non_empty_idx;
            }
            lambdas[b] = lambdas[non_empty_idx];
        }
    }

    float current_threshold = std::abs(lambdas[0]) < 1e-6f ? 1.0f : lambdas[0];
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(lambdas[i]) < 1e-6f)
            lambdas[i] = current_threshold;
        else
            current_threshold = lambdas[i];
    }

    std::cout << "lambda stats: minDist=" << minDist
              << ", step=" << step
              << ", N=" << N << std::endl;
    std::cout << "lambdas: ";
    for (size_t i = 0; i < N; ++i) {
        std::cout << std::fixed << std::setprecision(6) << lambdas[i];
        if (i + 1 != N) std::cout << ", ";
    }
    std::cout << std::endl;
}

float IndexIVFCLIPDisk::get_lambda_by_par(float coarse_d2) const {
    int idx = static_cast<int>((coarse_d2 - minDist) / step);
    if (idx < 0) idx = 0;
    if (idx >= static_cast<int>(N)) idx = static_cast<int>(N) - 1;
    return lambdas[idx];
}

void IndexIVFCLIPDisk::coarse_search(faiss::idx_t n,
                                     const uint8_t* x,
                                     size_t nprobe,
                                     std::vector<float>& coarse_dis,
                                     std::vector<faiss::idx_t>& keys) const {
    if (quantizer_holder == nullptr) {
        throw std::runtime_error("coarse_search requires a valid quantizer");
    }

    std::vector<float> x_float(static_cast<size_t>(n) * d);
    for (size_t i = 0; i < x_float.size(); ++i) {
        x_float[i] = static_cast<float>(x[i]);
    }

    coarse_dis.resize(static_cast<size_t>(n) * nprobe);
    keys.resize(static_cast<size_t>(n) * nprobe);
    quantizer_holder->search(
        n,
        x_float.data(),
        static_cast<faiss::idx_t>(nprobe),
        coarse_dis.data(),
        keys.data());
}

void IndexIVFCLIPDisk::search(faiss::idx_t n,
                              const float* x,
                              faiss::idx_t k,
                              float* distances,
                              faiss::idx_t* labels,
                              const faiss::IVFSearchParameters* params,
                              faiss::IndexIVFStats* stats) const {
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    std::vector<faiss::idx_t> keys(static_cast<size_t>(n) * nprobe);
    std::vector<float> coarse_dis(static_cast<size_t>(n) * nprobe);
    quantizer_holder->search(n, x, static_cast<faiss::idx_t>(nprobe), coarse_dis.data(), keys.data());

    std::vector<uint8_t> x_byte = float_to_bytes(n, d, x);
    search_preassigned_uint8(n, x_byte.data(), k, keys.data(), coarse_dis.data(), distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search(faiss::idx_t n,
                              const uint8_t* x,
                              faiss::idx_t k,
                              float* distances,
                              faiss::idx_t* labels,
                              const faiss::IVFSearchParameters* params,
                              faiss::IndexIVFStats* stats) const {
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    std::vector<faiss::idx_t> keys;
    std::vector<float> coarse_dis;
    coarse_search(n, x, nprobe, coarse_dis, keys);
    search_preassigned_uint8(n, x, k, keys.data(), coarse_dis.data(), distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search_origin(faiss::idx_t n,
                                     const float* x,
                                     faiss::idx_t k,
                                     float* distances,
                                     faiss::idx_t* labels,
                                     const faiss::IVFSearchParameters* params,
                                     faiss::IndexIVFStats* stats) const {
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    std::vector<faiss::idx_t> keys(static_cast<size_t>(n) * nprobe);
    std::vector<float> coarse_dis(static_cast<size_t>(n) * nprobe);
    quantizer_holder->search(n, x, static_cast<faiss::idx_t>(nprobe), coarse_dis.data(), keys.data());

    std::vector<uint8_t> x_byte = float_to_bytes(n, d, x);
    search_preassigned_origin_uint8(n, x_byte.data(), k, keys.data(), coarse_dis.data(), distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search_origin(faiss::idx_t n,
                                     const uint8_t* x,
                                     faiss::idx_t k,
                                     float* distances,
                                     faiss::idx_t* labels,
                                     const faiss::IVFSearchParameters* params,
                                     faiss::IndexIVFStats* stats) const {
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    std::vector<faiss::idx_t> keys;
    std::vector<float> coarse_dis;
    coarse_search(n, x, nprobe, coarse_dis, keys);
    search_preassigned_origin_uint8(n, x, k, keys.data(), coarse_dis.data(), distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search_preassigned_origin(
    faiss::idx_t n,
    const float* x,
    faiss::idx_t k,
    const faiss::idx_t* keys,
    const float* coarse_dis,
    float* distances,
    faiss::idx_t* labels,
    bool store_pairs,
    const faiss::IVFSearchParameters* params,
    faiss::IndexIVFStats* stats) const {
    (void)store_pairs;
    std::vector<uint8_t> x_byte = float_to_bytes(n, d, x);
    search_preassigned_origin_uint8(n, x_byte.data(), k, keys, coarse_dis, distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search_preassigned_origin_uint8(
    faiss::idx_t n,
    const uint8_t* x,
    faiss::idx_t k,
    const faiss::idx_t* keys,
    const float* coarse_dis,
    float* distances,
    faiss::idx_t* labels,
    const faiss::IVFSearchParameters* params,
    faiss::IndexIVFStats* stats) const {
    (void)coarse_dis;

    const size_t nprobe = params ? params->nprobe : this->nprobe;
    faiss::idx_t total_scanlist = 0;
    faiss::idx_t actual_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;
    size_t io_pages = 0;

    FILE* fp = std::fopen(data_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("search_preassigned_origin can not open data_path");

    for (faiss::idx_t i = 0; i < n; ++i) {
        const uint8_t* q = x + static_cast<size_t>(i) * d;
        const faiss::idx_t* key = keys + i * nprobe;

        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        std::vector<float> simi(k, HUGE_VALF);
        std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik) {
            faiss::idx_t list_no = key[ik];
            if (list_no < 0 || list_no >= static_cast<faiss::idx_t>(nlist)) continue;
            size_t list_size = list_sizes[list_no];
            total_scanlist++;
            actual_scanlist++;
            total_scanobj += list_size;
            actual_scanobj += list_size;
            if (list_size == 0) continue;

            size_t pages = list_page_counts[list_no];
            std::vector<uint8_t> page;
            const std::vector<faiss::idx_t>& ids = list_ids[list_no];
            for (size_t p = 0; p < pages; ++p) {
                read_list_page(fp, list_no, p, page);
                io_pages++;
                size_t page_start = p * vectors_per_page;
                size_t page_end = std::min(page_start + vectors_per_page, list_size);
                for (size_t j = page_start; j < page_end; ++j) {
                    size_t local = j - page_start;
                    float exact = byte_vec_l2sqr(q, page.data() + local * d, d);
                    if (exact < cur_maxDist) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]);
                        cur_maxDist = simi[0];
                    }
                }
            }
        }

        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels + i * k, idxi.data(), k * sizeof(faiss::idx_t));
    }

    std::fclose(fp);

    if (stats) {
        stats->nq += n;
        stats->nlist += actual_scanlist;
        stats->ndis += actual_scanobj;
        stats->nheap_updates += n * k;

        auto* disk_stats = reinterpret_cast<DiskIVFStats*>(stats);
        disk_stats->total_scanlist += total_scanlist;
        disk_stats->total_scanobj += total_scanobj;
        disk_stats->io_pages_read += io_pages;
    }
}

void IndexIVFCLIPDisk::search_preassigned(
    faiss::idx_t n,
    const float* x,
    faiss::idx_t k,
    const faiss::idx_t* keys,
    const float* coarse_dis,
    float* distances,
    faiss::idx_t* labels,
    bool store_pairs,
    const faiss::IVFSearchParameters* params,
    faiss::IndexIVFStats* stats) const {
    (void)store_pairs;
    std::vector<uint8_t> x_byte = float_to_bytes(n, d, x);
    search_preassigned_uint8(n, x_byte.data(), k, keys, coarse_dis, distances, labels, params, stats);
}

void IndexIVFCLIPDisk::search_preassigned_uint8(
    faiss::idx_t n,
    const uint8_t* x,
    faiss::idx_t k,
    const faiss::idx_t* keys,
    const float* coarse_dis,
    float* distances,
    faiss::idx_t* labels,
    const faiss::IVFSearchParameters* params,
    faiss::IndexIVFStats* stats) const {
    const size_t nprobe = params ? params->nprobe : this->nprobe;
    faiss::idx_t total_scanlist = 0;
    faiss::idx_t actual_scanlist = 0;
    faiss::idx_t total_scanobj = 0;
    faiss::idx_t actual_scanobj = 0;
    size_t io_pages = 0;

    FILE* fp = std::fopen(data_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("search_preassigned can not open data_path");

    for (faiss::idx_t i = 0; i < n; ++i) {
        const uint8_t* q = x + static_cast<size_t>(i) * d;
        const faiss::idx_t* key = keys + i * nprobe;
        const float* coarse_d = coarse_dis + i * nprobe;

        using HeapForL2 = faiss::CMax<float, faiss::idx_t>;
        std::vector<float> simi(k, HUGE_VALF);
        std::vector<faiss::idx_t> idxi(k, -1);
        faiss::heap_heapify<HeapForL2>(k, simi.data(), idxi.data());
        float cur_maxDist = simi[0];

        for (size_t ik = 0; ik < nprobe; ++ik) {
            faiss::idx_t list_no = key[ik];
            if (list_no < 0 || list_no >= static_cast<faiss::idx_t>(nlist)) continue;
            size_t list_size = list_sizes[list_no];
            total_scanlist++;
            total_scanobj += list_size;
            if (list_size == 0) continue;

            const float coarse_d2 = coarse_d[ik];
            const float coarse_d2_sqrt = std::sqrt(coarse_d2);
            float lambda = get_lambda_by_par(coarse_d2);
            float lower_lb = coarse_d2 * (1 - lambda * lambda);
            if (lower_lb > cur_maxDist) continue;

            actual_scanlist++;

            const std::vector<float>& dist_tab = dists_[list_no];
            const std::vector<faiss::idx_t>& ids = list_ids[list_no];

            int lb_b_idx = 0;
            int ub_b_idx = static_cast<int>(list_size);
            if (idxi[0] != -1) {
                const float D = cur_maxDist - lower_lb;
                if (D <= 0.f) continue;
                const float D_sqrt = std::sqrt(D);
                const float center_b = lambda * coarse_d2_sqrt;
                int center_b_idx = center_b <= dist_tab[0]
                                       ? 0
                                       : std::upper_bound(dist_tab.begin(), dist_tab.end(), center_b) -
                                             dist_tab.begin();
                const float lb_b = center_b - D_sqrt;
                const float ub_b = center_b + D_sqrt;
                lb_b_idx = lb_b <= 0 ? 0
                                     : std::upper_bound(dist_tab.begin(),
                                                        dist_tab.begin() + center_b_idx,
                                                        lb_b) -
                                           dist_tab.begin();
                ub_b_idx = ub_b >= dist_tab.back()
                               ? static_cast<int>(list_size)
                               : std::upper_bound(dist_tab.begin() + center_b_idx,
                                                  dist_tab.end(),
                                                  ub_b) -
                                     dist_tab.begin();
            }

            size_t vecn_num = static_cast<size_t>(ub_b_idx - lb_b_idx);
            actual_scanobj += vecn_num;
            if (vecn_num == 0) continue;

            size_t first_page = static_cast<size_t>(lb_b_idx) / vectors_per_page;
            size_t last_page = static_cast<size_t>(ub_b_idx - 1) / vectors_per_page;
            std::vector<uint8_t> page;

            for (size_t p = first_page; p <= last_page; ++p) {
                read_list_page(fp, list_no, p, page);
                io_pages++;
                size_t page_start = p * vectors_per_page;
                size_t page_end = std::min(page_start + vectors_per_page, list_size);
                size_t start_idx = std::max(static_cast<size_t>(lb_b_idx), page_start);
                size_t end_idx = std::min(static_cast<size_t>(ub_b_idx), page_end);
                for (size_t j = start_idx; j < end_idx; ++j) {
                    size_t local = j - page_start;
                    float exact = byte_vec_l2sqr(q, page.data() + local * d, d);
                    if (exact < cur_maxDist) {
                        faiss::heap_replace_top<HeapForL2>(k, simi.data(), idxi.data(), exact, ids[j]);
                        cur_maxDist = simi[0];
                    }
                }
            }
        }

        faiss::heap_reorder<HeapForL2>(k, simi.data(), idxi.data());
        std::memcpy(distances + i * k, simi.data(), k * sizeof(float));
        std::memcpy(labels + i * k, idxi.data(), k * sizeof(faiss::idx_t));
    }

    std::fclose(fp);

    if (stats) {
        stats->nq += n;
        stats->nlist += actual_scanlist;
        stats->ndis += actual_scanobj;
        stats->nheap_updates += n * k;
        auto* disk_stats = reinterpret_cast<DiskIVFStats*>(stats);
        disk_stats->total_scanlist += total_scanlist;
        disk_stats->total_scanobj += total_scanobj;
        disk_stats->io_pages_read += io_pages;
    }
}

void IndexIVFCLIPDisk::save_index(const std::string& meta_path) const {
    FILE* f = std::fopen(meta_path.c_str(), "wb");
    if (!f) throw std::runtime_error("save_index(): can not open " + meta_path);

    uint32_t version = 3;
    uint32_t q_type = (metric_type == faiss::METRIC_INNER_PRODUCT) ? 1 : 0;
    vlsm::utils::_write(f, &version);
    vlsm::utils::_write(f, &q_type);

    uint64_t page_size64 = page_size;
    vlsm::utils::_write(f, &page_size64);

    uint64_t N64 = N;
    vlsm::utils::_write(f, &minDist);
    vlsm::utils::_write(f, &step);
    vlsm::utils::_write(f, &N64);

    uint64_t d64 = d;
    uint64_t nlist64 = nlist;
    faiss::idx_t ncent = quantizer_holder->ntotal;
    vlsm::utils::_write(f, &d64);
    vlsm::utils::_write(f, &nlist64);
    vlsm::utils::_write(f, lambdas.data(), N64);
    vlsm::utils::_write(f, &ncent);

    uint32_t path_len = static_cast<uint32_t>(data_path.size());
    vlsm::utils::_write(f, &path_len);
    if (path_len > 0) {
        vlsm::utils::_write(f, data_path.data(), path_len);
    }

    const float* centroids = nullptr;
    if (auto* flat = dynamic_cast<const faiss::IndexFlat*>(quantizer_holder.get())) {
        centroids = reinterpret_cast<const float*>(flat->get_xb());
    }
    if (!centroids) throw std::runtime_error("quantizer is not IndexFlat");
    vlsm::utils::_write(f, centroids, ncent * d);

    for (size_t i = 0; i < nlist; ++i) {
        size_t sz = list_sizes[i];
        vlsm::utils::_write(f, &sz);
        uint64_t page_off = list_page_offsets[i];
        size_t page_cnt = list_page_counts[i];
        vlsm::utils::_write(f, &page_off);
        vlsm::utils::_write(f, &page_cnt);
        if (sz == 0) continue;
        vlsm::utils::_write(f, list_ids[i].data(), sz);
        vlsm::utils::_write(f, dists_[i].data(), sz);
    }
    std::fclose(f);
}

std::unique_ptr<IndexIVFCLIPDisk>
IndexIVFCLIPDisk::load_index(const std::string& meta_path,
                             const std::string& data_path_override) {
    FILE* f = std::fopen(meta_path.c_str(), "rb");
    if (!f) throw std::runtime_error("load_index(): can not open " + meta_path);

    uint32_t version = 0;
    uint32_t q_type = 0;
    vlsm::utils::_read(f, &version);
    if (version != 3) {
        throw std::runtime_error("load_index(): unsupported version, please rebuild the uint8_t disk index");
    }
    vlsm::utils::_read(f, &q_type);

    uint64_t page_size64 = 0;
    vlsm::utils::_read(f, &page_size64);

    float minDist_ = -1.f;
    float step_ = -1.f;
    uint64_t N_ = 0;
    vlsm::utils::_read(f, &minDist_);
    vlsm::utils::_read(f, &step_);
    vlsm::utils::_read(f, &N_);

    uint64_t d64 = 0;
    uint64_t nlist64 = 0;
    faiss::idx_t ncent = 0;
    vlsm::utils::_read(f, &d64);
    vlsm::utils::_read(f, &nlist64);

    std::vector<float> lambdas(N_);
    vlsm::utils::_read(f, lambdas.data(), N_);
    vlsm::utils::_read(f, &ncent);

    uint32_t path_len = 0;
    vlsm::utils::_read(f, &path_len);
    std::string stored_path(path_len, '\0');
    if (path_len > 0) {
        vlsm::utils::_read(f, stored_path.data(), path_len);
    }

    std::vector<float> centroids(ncent * d64);
    vlsm::utils::_read(f, centroids.data(), ncent * d64);

    faiss::MetricType mt = (q_type == 1) ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;
    auto quantizer = std::make_unique<faiss::IndexFlat>(d64, mt);
    quantizer->add(ncent, centroids.data());

    std::string use_path = stored_path;
    if (!data_path_override.empty() && std::filesystem::exists(data_path_override)) {
        use_path = data_path_override;
    }
    if (use_path.empty() || !std::filesystem::exists(use_path)) {
        const std::string fallback_name = "IVFCLIPDisk_u8_nlist" + std::to_string(nlist64) +
                                          "_page" + std::to_string(page_size64 / 1024) + "kb.data";
        const std::filesystem::path fallback_path = std::filesystem::path(meta_path).parent_path() / fallback_name;
        if (std::filesystem::exists(fallback_path)) {
            use_path = fallback_path.string();
        } else if (!data_path_override.empty()) {
            use_path = data_path_override;
        }
    }
    auto* idx = new IndexIVFCLIPDisk(std::move(quantizer), d64, nlist64, use_path, page_size64, mt);
    idx->minDist = minDist_;
    idx->step = step_;
    idx->N = N_;
    idx->lambdas = std::move(lambdas);
    idx->dists_.assign(nlist64, {});
    idx->list_ids.assign(nlist64, {});
    idx->list_sizes.assign(nlist64, 0);

    for (size_t i = 0; i < nlist64; ++i) {
        size_t sz = 0;
        vlsm::utils::_read(f, &sz);
        idx->list_sizes[i] = sz;

        uint64_t page_off = 0;
        size_t page_cnt = 0;
        vlsm::utils::_read(f, &page_off);
        vlsm::utils::_read(f, &page_cnt);
        idx->list_page_offsets[i] = page_off;
        idx->list_page_counts[i] = page_cnt;

        if (sz == 0) continue;

        idx->list_ids[i].resize(sz);
        idx->dists_[i].resize(sz);
        vlsm::utils::_read(f, idx->list_ids[i].data(), sz);
        vlsm::utils::_read(f, idx->dists_[i].data(), sz);
    }

    idx->ntotal = 0;
    for (size_t i = 0; i < nlist64; ++i) idx->ntotal += idx->list_sizes[i];

    std::fclose(f);
    return std::unique_ptr<IndexIVFCLIPDisk>(idx);
}

} // namespace vlsm
