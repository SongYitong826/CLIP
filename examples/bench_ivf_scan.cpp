#include "index_ivf_clip.h"
#include "utils/io.h"
#include "utils/utils.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <cstring>
#include <cstdint>
#include <omp.h>
#include <faiss/invlists/InvertedLists.h>

void verify_pruning_modes() {
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(2);
    const float centroids[] = {0, 0, 1, 0, 10, 0};
    quantizer->add(3, centroids);
    vlsm::IndexIVFCLIP index(std::move(quantizer), 2, 3);
    index.is_trained = true;
    index.nprobe = 3;
    index.minDist = 0;
    index.step = 1;
    index.N = 1;
    index.lambdas = {0.5f};
    const float vectors[] = {1, 0, 1, 0, 2, 0, 11, 0, 10, 0};
    const faiss::idx_t ids[] = {0, 1, 2, 3, 4};
    index.invlists->add_entries(0, 1, ids, reinterpret_cast<const uint8_t*>(vectors));
    index.invlists->add_entries(1, 3, ids + 1, reinterpret_cast<const uint8_t*>(vectors + 2));
    index.invlists->add_entries(2, 1, ids + 4, reinterpret_cast<const uint8_t*>(vectors + 8));
    index.dists_ = {{1}, {0, 1, 10}, {0}};
    const float query[] = {0, 0};
    for (size_t control : {0, 1, 2}) {
        vlsm::MyIVFStats stats;
        float distance;
        faiss::idx_t label;
        index.search_alabation(1, query, 1, &distance, &label, nullptr, &stats.base, control);
        const size_t expected_ndis = control == 0 ? 3 : 4;
        const size_t expected_nlist = control == 2 ? 3 : 2;
        if (distance != 1 || label != 0 || stats.base.ndis != expected_ndis ||
            stats.base.nlist != expected_nlist || stats.total_scanobj != 5)
            throw std::runtime_error("Pruning mode regression");
    }
    std::cerr << "pruning modes verified: both=3, inter=4, intra=4 distances\n";
}

struct Result {
    std::vector<float> distances;
    std::vector<faiss::idx_t> labels;
    size_t ndis = 0;
    size_t nlist = 0;
};

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: bench_ivf_scan <data_dir> <CLIP_index.bin> [focused|verify]\n";
        return 1;
    }
    const bool focused = argc == 4;
    const bool verify_only = focused && std::string(argv[3]) == "verify";
    if (focused && !verify_only && std::string(argv[3]) != "focused")
        throw std::invalid_argument("Expected focused or verify");
    omp_set_num_threads(1);
    verify_pruning_modes();
    const std::filesystem::path dir(argv[1]);
    const std::string prefix = (dir / dir.filename()).string() + "_";
    std::vector<float> xb, xq;
    size_t nb, nq;
    int d, dq;
    if (!vlsm::utils::read_fvecs_flat(prefix + "base.fvecs", xb, nb, d) ||
        !vlsm::utils::read_fvecs_flat(prefix + "query.fvecs", xq, nq, dq) || d != dq)
        throw std::runtime_error("Cannot read matching base/query data");
    auto index = vlsm::IndexIVFCLIP::load_index(argv[2], xb.data(), nb);
    if (index->d != d || index->lambdas.empty())
        throw std::runtime_error("Expected matching CLIP index with lambdas");
    constexpr size_t k = 10;
    nq = std::min(nq, focused ? size_t(64) : size_t(24));
    if (!nq) throw std::runtime_error("Empty query set");
    std::vector<int32_t> gt;
    size_t ngt = 0;
    int kgt = 0;
    if (focused && (!vlsm::utils::read_ivecs_flat(prefix + "groundtruth.ivecs", gt, ngt, kgt) ||
                    ngt < nq || kgt < int(k)))
        throw std::runtime_error("Ground truth missing or too small for recall comparison");
    struct Config { bool clip; bool immediate; size_t step; size_t control = 1; };
    std::vector<Config> configs{{true, false, 8}};
    for (size_t step : {0, 1, 4, 8, 16}) {
        configs.push_back({false, true, step});
        configs.push_back({true, true, step});
    }
    if (focused) configs = {{false, true, 8}, {true, true, 8}, {true, true, 8, 0}};
    auto run = [&](const Config& config, size_t qi, Result& result, bool full = false) {
        index->immediate_heap_update = config.immediate;
        index->scan_prefetch_step = config.step;
        vlsm::MyIVFStats stats;
        const auto start = std::chrono::steady_clock::now();
        if (full)
            index->search(1, xq.data() + qi * d, k, result.distances.data(), result.labels.data(), nullptr, &stats.base);
        else if (config.clip)
            index->search_alabation(1, xq.data() + qi * d, k, result.distances.data(), result.labels.data(), nullptr, &stats.base, config.control);
        else
            index->search_origin(1, xq.data() + qi * d, k, result.distances.data(), result.labels.data(), nullptr, &stats.base);
        const auto end = std::chrono::steady_clock::now();
        result.ndis = stats.base.ndis;
        result.nlist = stats.base.nlist;
        return std::chrono::duration<double>(end - start).count();
    };
    auto equal = [](const Result& a, const Result& b) {
        return a.labels == b.labels && a.distances == b.distances &&
               a.ndis == b.ndis && a.nlist == b.nlist;
    };
    std::cout << "nprobe,mode,heap,prefetch,median_qps,min_qps,max_qps,queries,verified\n";
    std::mt19937 rng(42);
    for (size_t nprobe : {200, 800}) {
        if (nprobe > index->nlist) continue;
        index->nprobe = nprobe;
        std::vector<Result> flat(nq), clip(nq);
        for (size_t qi = 0; qi < nq; ++qi) {
            flat[qi].distances.resize(k); flat[qi].labels.resize(k);
            clip[qi] = flat[qi];
            run({false, true, 8}, qi, flat[qi]);
            run({true, false, 8}, qi, clip[qi]);
        }
        Result actual{std::vector<float>(k), std::vector<faiss::idx_t>(k)};
        // Also verify the full pruning path against its old heap policy.
        for (size_t qi = 0; qi < nq; ++qi) {
            Result reference = actual;
            run({true, false, 8}, qi, reference, true);
            run({true, true, 8}, qi, actual, true);
            if (!equal(reference, actual)) throw std::runtime_error("Full search changed");
        }
        uint64_t digest = 14695981039346656037ULL;
        auto hash = [&](uint64_t value) { digest = (digest ^ value) * 1099511628211ULL; };
        for (const auto* results : {&flat, &clip}) {
            double scanned = 0;
            for (const auto& result : *results) {
                hash(result.ndis); hash(result.nlist);
                scanned += result.ndis;
                for (size_t j = 0; j < k; ++j) {
                    hash(static_cast<uint64_t>(result.labels[j]));
                    uint32_t bits;
                    std::memcpy(&bits, &result.distances[j], sizeof(bits));
                    hash(bits);
                }
            }
            std::cerr << "nprobe=" << nprobe << " mode=" << (results == &flat ? "flat" : "clip")
                      << " mean_vectors=" << scanned / nq
                      << " vector_MiB=" << scanned / nq * d * sizeof(float) / (1024 * 1024) << '\n';
        }
        std::cerr << "nprobe=" << nprobe << " result_digest=" << digest << '\n';
        std::vector<Result> both = clip;
        if (focused) {
            double scanned = 0;
            for (size_t qi = 0; qi < nq; ++qi) {
                run({true, false, 8, 0}, qi, both[qi]);
                scanned += both[qi].ndis;
            }
            std::cerr << "nprobe=" << nprobe << " mode=both mean_vectors=" << scanned / nq
                      << " vector_MiB=" << scanned / nq * d * sizeof(float) / (1024 * 1024) << '\n';
            for (const auto* results : {&flat, &clip, &both}) {
                double recall = 0;
                for (size_t qi = 0; qi < nq; ++qi)
                    recall += vlsm::utils::recall_at_k(gt.data() + qi * kgt, (*results)[qi].labels.data(), k);
                std::cerr << "nprobe=" << nprobe << " mode="
                          << (results == &flat ? "flat" : results == &clip ? "inter" : "both")
                          << " recall_at_10=" << recall / nq << '\n';
            }
        }
        if (verify_only) continue;
        if (focused) {
            std::vector<faiss::idx_t> keys(nprobe);
            std::vector<float> coarse(nprobe);
            double coarse_seconds = 0;
            for (size_t qi = 0; qi < nq; ++qi) {
                const auto start = std::chrono::steady_clock::now();
                index->quantizer_holder->search(1, xq.data() + qi * d, nprobe, coarse.data(), keys.data());
                coarse_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
            std::cerr << "nprobe=" << nprobe << " isolated_coarse_ms=" << coarse_seconds * 1000 / nq << '\n';
        }
        std::vector<std::vector<double>> times(configs.size());
        std::vector<size_t> order(configs.size());
        std::iota(order.begin(), order.end(), 0);
        for (int round = 0; round < 4; ++round) {
            std::vector<double> elapsed(configs.size(), 0);
            for (size_t qi = 0; qi < nq; ++qi) {
                std::shuffle(order.begin(), order.end(), rng);
                for (size_t ci : order) {
                    elapsed[ci] += run(configs[ci], qi, actual);
                    const auto& reference = !configs[ci].clip ? flat[qi] :
                        (configs[ci].control == 0 ? both[qi] : clip[qi]);
                    if (!equal(actual, reference))
                        throw std::runtime_error("Results or scan counts changed");
                }
            }
            if (round) for (size_t ci = 0; ci < configs.size(); ++ci) times[ci].push_back(elapsed[ci]);
            std::cerr << "nprobe=" << nprobe << " round=" << round << " complete\n";
        }
        for (size_t ci = 0; ci < configs.size(); ++ci) {
            auto& t = times[ci];
            std::sort(t.begin(), t.end());
            const auto& c = configs[ci];
            std::cout << nprobe << ',' << (c.clip ? "clip_control" + std::to_string(c.control) : "flat") << ','
                      << (c.immediate ? "immediate" : "batch8") << ',' << c.step << ','
                      << std::fixed << std::setprecision(3) << nq / t[1] << ','
                      << nq / t.back() << ',' << nq / t.front() << ',' << nq << ",yes\n";
        }
        std::cout.flush();
    }
}
