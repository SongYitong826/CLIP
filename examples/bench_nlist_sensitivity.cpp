// Benchmark sensitivity to the number of inverted lists.
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "index_hivf_clip.h"
#include "index_ivf_clip.h"
#include "utils/io.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {
struct Options {
    std::map<std::string, std::string> values;
    explicit Options(int argc, char** argv) {
        if (argc < 3 || argc % 2 != 1)
            throw std::invalid_argument("Pass options as --key value pairs.");
        for (int i = 1; i < argc; i += 2) {
            if (!values.emplace(argv[i], argv[i + 1]).second)
                throw std::invalid_argument("Duplicate option: " + std::string(argv[i]));
        }
    }
    std::string str(const std::string& key) const { return values.at("--" + key); }
    bool has(const std::string& key) const { return values.count("--" + key) != 0; }
    double number(const std::string& key) const {
        const auto value = str(key);
        size_t end = 0;
        const double result = std::stod(value, &end);
        if (end != value.size() || !std::isfinite(result))
            throw std::invalid_argument("Invalid --" + key);
        return result;
    }
    int integer(const std::string& key, int minimum = 1) const {
        const auto value = str(key);
        size_t end = 0;
        const int result = std::stoi(value, &end);
        if (end != value.size() || result < minimum)
            throw std::invalid_argument("Invalid --" + key);
        return result;
    }
    float quantile(const std::string& key) const {
        const auto value = str(key);
        size_t end = 0;
        const float result = std::stof(value, &end);
        if (end != value.size() || !std::isfinite(result) || result <= 0 || result > 1)
            throw std::invalid_argument("Invalid --" + key);
        return result;
    }
};

std::vector<int> probe_grid(const Options& opts) {
    const int nlist = opts.integer("nlist");
    std::vector<int> probes;
    if (!opts.has("nprobes")) return {opts.integer("nprobe")};
    if (opts.str("nprobes") == "auto") {
        probes = {20, 40, 60, 80, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000};
    } else {
        std::istringstream input(opts.str("nprobes"));
        std::string value;
        while (std::getline(input, value, ',')) {
            size_t end = 0;
            const int probe = std::stoi(value, &end);
            if (end != value.size() || probe <= 0)
                throw std::invalid_argument("Invalid nprobe grid");
            probes.push_back(probe);
        }
    }
    probes.erase(std::remove_if(probes.begin(), probes.end(),
        [&](int probe) { return probe > nlist; }), probes.end());
    std::sort(probes.begin(), probes.end());
    probes.erase(std::unique(probes.begin(), probes.end()), probes.end());
    if (probes.empty()) throw std::invalid_argument("No nprobe values are <= NList");
    return probes;
}

std::set<std::string> selected_methods(const Options& opts) {
    const std::set<std::string> supported = {"IVFFLAT", "IVFCLIP", "HIVFCLIP"};
    if (!opts.has("methods")) return supported;
    std::set<std::string> methods;
    std::istringstream input(opts.str("methods"));
    std::string method;
    while (std::getline(input, method, ',')) {
        if (!supported.count(method) || !methods.insert(method).second)
            throw std::invalid_argument("Invalid/duplicate method: " + method);
    }
    if (methods.empty()) throw std::invalid_argument("Select at least one method");
    return methods;
}

// Save to a temporary path so interrupted builds cannot leave a valid cache name.
template <typename Save>
void save_atomic(const fs::path& path, Save save) {
    const fs::path temporary = path.string() + ".tmp";
    save(temporary.string());
    fs::rename(temporary, path);
}

template <typename Search, typename SetProbe>
int tune_nprobe(const std::string& method, Search search, SetProbe set_probe,
                const Options& opts, const std::vector<float>& queries, int dim, size_t nq,
                const std::vector<int32_t>& gt, int kgt, std::ofstream& trace) {
    const int k = opts.integer("k");
    const int nlist = opts.integer("nlist");
    const double target = opts.number("target-recall");
    const double tolerance = opts.number("recall-tolerance");
    if (target <= 0 || target > 1 || tolerance < 0 || tolerance > 1)
        throw std::invalid_argument("Invalid target Recall or tolerance");
    const double minimum_recall = std::max(0.0, target - tolerance);
    const double maximum_recall = std::min(1.0, target + tolerance);
    auto acceptable = [&](double value) {
        return value + 1e-12 >= minimum_recall && value <= maximum_recall + 1e-12;
    };
    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    std::map<int, double> measured;
    auto evaluate = [&](int probe) {
        const auto existing = measured.find(probe);
        if (existing != measured.end()) return existing->second;
        set_probe(probe);
        double hits = 0;
        for (size_t qi = 0; qi < nq; ++qi) {
            search(queries.data() + qi * dim, distances.data(), labels.data());
            for (int i = 0; i < k; ++i)
                if (std::find(labels.begin(), labels.end(), gt[qi * kgt + i]) != labels.end()) ++hits;
        }
        const double recall = hits / (double(nq) * k);
        measured.emplace(probe, recall);
        trace << opts.str("dataset") << ',' << method << ',' << nlist << ',' << probe
              << ',' << nq << ',' << recall << ',' << target << '\n';
        trace.flush();
        if (!trace) throw std::runtime_error("Failed to write tuning trace");
        std::cout << "Tuning " << method << " nprobe=" << probe
                  << " Recall@" << k << '=' << std::setprecision(8) << recall << std::endl;
        return recall;
    };
    int low = 0;
    int high = std::min(nlist, opts.integer("nprobe"));
    double recall = evaluate(high);
    while (recall + 1e-12 < minimum_recall && high < nlist) {
        low = high;
        high = int(std::min(int64_t(nlist), int64_t(high) * 2));
        recall = evaluate(high);
    }
    if (recall > maximum_recall + 1e-12) {
        while (high - low > 1) {
            const int middle = low + (high - low) / 2;
            const double middle_recall = evaluate(middle);
            if (acceptable(middle_recall)) break;
            if (middle_recall > maximum_recall) high = middle;
            else low = middle;
        }
    }
    // Choose from observations only. Approximate pruning need not be strictly
    // monotone, so keep the entire trace and report any observed Recall drops.
    auto best = measured.begin();
    auto rank = [&](const std::pair<const int, double>& point) {
        return std::make_tuple(!acceptable(point.second),
                               std::abs(point.second - target), point.first);
    };
    for (auto it = measured.begin(); it != measured.end(); ++it) {
        if (rank(*it) < rank(*best)) best = it;
        if (it != measured.begin() && it->second + 1e-12 < std::prev(it)->second)
            std::cout << "Warning: " << method << " Recall is not monotone in the observed nprobe trials." << std::endl;
    }
    if (recall + 1e-12 < minimum_recall)
        std::cout << "Warning: " << method << " did not reach the accepted Recall range, even at nprobe="
                  << nlist << ". Consider a more conservative quantile; see tuning trace." << std::endl;
    if (!acceptable(best->second))
        std::cout << "Warning: " << method << " has no measured point inside the recall tolerance." << std::endl;
    set_probe(best->first);
    std::cout << "Selected " << method << " nprobe=" << best->first
              << " Recall=" << best->second << std::endl;
    return best->first;
}

template <typename Search, typename SetProbe>
void measure(const std::string& method, Search search, SetProbe set_probe, const Options& opts,
             const std::vector<float>& queries, int dim, size_t nq,
             const std::vector<int32_t>& gt, int kgt, std::ofstream& csv, std::ofstream& trace) {
    const int k = opts.integer("k");
    const bool automatic = opts.has("auto-nprobe") && opts.integer("auto-nprobe", 0);
    const auto probes = automatic
        ? std::vector<int>{tune_nprobe(method, search, set_probe, opts, queries, dim, nq, gt, kgt, trace)}
        : probe_grid(opts);
    const int repeats = opts.integer("repeats");
    const size_t warmup = std::min(nq, size_t(opts.integer("warmup", 0)));
    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    for (int nprobe : probes) {
        set_probe(nprobe);
        std::cout << "Measuring " << method << " nprobe=" << nprobe << std::endl;
        // All three methods use serial, single-query calls and identical query order.
        for (size_t qi = 0; qi < warmup; ++qi)
            search(queries.data() + qi * dim, distances.data(), labels.data());
        for (int repeat = 1; repeat <= repeats; ++repeat) {
            double seconds = 0;
            double hits = 0;
            for (size_t qi = 0; qi < nq; ++qi) {
                const auto start = Clock::now();
                search(queries.data() + qi * dim, distances.data(), labels.data());
                const auto stop = Clock::now();
                seconds += std::chrono::duration<double>(stop - start).count();
                // Recall and file I/O are outside the timed search interval.
                for (int i = 0; i < k; ++i) {
                    const auto wanted = gt[qi * kgt + i];
                    if (std::find(labels.begin(), labels.end(), wanted) != labels.end()) ++hits;
                }
            }
            if (seconds <= 0) throw std::runtime_error("Nonpositive search duration");
            const double qps = nq / seconds;
            const double recall = hits / (double(nq) * k);
            csv << opts.str("dataset") << ',' << method << ',' << opts.integer("nlist")
                << ',' << nprobe << ',' << k << ',' << nq << ','
                << repeat << ',' << qps << ',' << recall << ',' << seconds * 1000 / nq << '\n';
            csv.flush();
            if (!csv) throw std::runtime_error("Failed to write results");
            std::cout << method << " repeat=" << repeat << " QPS=" << qps
                      << " Recall@" << k << '=' << recall << std::endl;
        }
    }
}

int run(const Options& opts) {
    const auto methods = selected_methods(opts);
    const int nlist = opts.integer("nlist");
    const int nprobe = opts.integer("nprobe");
    const int k = opts.integer("k");
    const int height = opts.integer("height", 2);
    const int slices = opts.integer("slices");
    const int lambda_queries = opts.integer("lambda-queries");
    const int lambda_vectors = opts.integer("lambda-vectors");
    const int upper_queries = opts.integer("upper-queries");
    const int upper_vectors = opts.integer("upper-vectors");
    const float quantile = opts.quantile("quantile");
    if (opts.has("upper-slices") || opts.has("upper-quantile") || opts.has("upper-N"))
        throw std::invalid_argument("Use slices and quantile for both leaf and upper layers");
    if (slices < 2 || height < 2)
        throw std::invalid_argument("slices and height must be at least 2");
    if (nprobe > nlist) throw std::invalid_argument("nprobe must be <= nlist");

    std::vector<float> base, queries;
    std::vector<int32_t> gt;
    size_t nb = 0, nq = 0, ngt = 0;
    int dim = 0, query_dim = 0, kgt = 0;
    if (!vlsm::utils::read_fvecs_flat(opts.str("base"), base, nb, dim) || dim <= 0)
        throw std::runtime_error("Failed to read base fvecs");
    if (!vlsm::utils::read_fvecs_flat(opts.str("query"), queries, nq, query_dim) || query_dim != dim)
        throw std::runtime_error("Failed to read queries or base/query dimensions differ");
    if (!vlsm::utils::read_ivecs_flat(opts.str("groundtruth"), gt, ngt, kgt) || ngt != nq || kgt < k)
        throw std::runtime_error("Ground truth query count must match, with at least k neighbors");
    if (nb < size_t(nlist) || nb > size_t(std::numeric_limits<int>::max()) || nb < size_t(k))
        throw std::runtime_error("Require k <= nb, nlist <= nb <= INT_MAX");
    nq = std::min(nq, size_t(opts.integer("queries")));
    for (size_t qi = 0; qi < nq; ++qi)
        for (int i = 0; i < k; ++i)
            if (gt[qi * kgt + i] < 0 || size_t(gt[qi * kgt + i]) >= nb)
                throw std::runtime_error("Ground truth contains invalid base IDs");
    std::cout << "Dataset=" << opts.str("dataset") << " nb=" << nb << " nq=" << nq
              << " dim=" << dim << " nlist=" << nlist << " nprobe=" << nprobe << std::endl;

    const fs::path cache = opts.str("cache-dir");
    fs::create_directories(cache);
    const fs::path centers_path = cache / "centroids.faissindex";
    const fs::path clip_path = cache / "ivf_clip.bin";
    const fs::path hierarchy_path = cache / "hivf_clip.bin";
    // Explicitly supplied by the runner after checking source run metadata.
    // Copy into this run's cache; never recalibrate or overwrite source indexes.
    if (opts.has("source-cache-dir")) {
        const fs::path source = opts.str("source-cache-dir");
        for (const auto& filename : {"centroids.faissindex", "ivf_clip.bin", "hivf_clip.bin"}) {
            if (std::string(filename) == "hivf_clip.bin" && !methods.count("HIVFCLIP")) continue;
            if (std::string(filename) == "ivf_clip.bin" && opts.integer("recalibrate-leaf", 0)) continue;
            if (std::string(filename) == "hivf_clip.bin" &&
                (opts.integer("rebuild-hierarchy", 0) || opts.integer("recalibrate-leaf", 0) ||
                 (opts.has("recalibrate-upper") && opts.integer("recalibrate-upper", 0)))) continue;
            const fs::path destination = cache / filename;
            if (!fs::exists(destination) && fs::exists(source / filename))
                save_atomic(destination, [&](const std::string& path) {
                    fs::copy_file(source / filename, path, fs::copy_options::overwrite_existing);
                });
        }
    }
    omp_set_dynamic(0);
    omp_set_num_threads(opts.integer("build-threads"));
    std::unique_ptr<faiss::IndexFlatL2> quantizer;
    if (fs::exists(centers_path)) {
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(centers_path.c_str()));
        auto* flat = dynamic_cast<faiss::IndexFlatL2*>(loaded.get());
        if (!flat || flat->d != dim || flat->ntotal != nlist)
            throw std::runtime_error("Cached centroids do not match this experiment");
        loaded.release();
        quantizer.reset(flat);
    } else {
        std::cout << "Training new leaf centroids: no compatible cached centroids" << std::endl;
        quantizer = std::make_unique<faiss::IndexFlatL2>(dim);
        faiss::IndexIVFFlat trainer(quantizer.get(), dim, nlist, faiss::METRIC_L2);
        trainer.cp.seed = opts.integer("seed", 0);
        trainer.cp.niter = opts.integer("train-iterations");
        trainer.cp.max_points_per_centroid = 500;
        trainer.train(nb, base.data());
        save_atomic(centers_path, [&](const std::string& path) {
            faiss::write_index(quantizer.get(), path.c_str());
        });
    }
    const fs::path output = opts.str("output");
    fs::create_directories(output.parent_path());
    std::ofstream csv(output);
    if (!csv) throw std::runtime_error("Cannot open output CSV");
    csv << "dataset,method,nlist,nprobe,k,nqueries,repeat,qps,recall,latency_ms\n"
        << std::setprecision(12);
    std::ofstream trace;
    if (opts.has("auto-nprobe") && opts.integer("auto-nprobe", 0)) {
        trace.open(output.string() + ".tuning.csv");
        if (!trace) throw std::runtime_error("Cannot open tuning trace");
        trace << "dataset,method,nlist,nprobe,nqueries,recall,target_recall\n" << std::setprecision(12);
    }
    omp_set_num_threads(opts.integer("build-threads"));
    std::unique_ptr<vlsm::IndexIVFCLIP> clip;
    if (fs::exists(clip_path)) {
        std::cout << "Loading IVF-CLIP cache: lambda parameters already match" << std::endl;
        clip = vlsm::IndexIVFCLIP::load_index(clip_path.string(), base.data(), nb);
    } else {
        const fs::path source_clip = opts.has("source-cache-dir")
            ? fs::path(opts.str("source-cache-dir")) / "ivf_clip.bin" : fs::path();
        if (!source_clip.empty() && fs::exists(source_clip)) {
            clip = vlsm::IndexIVFCLIP::load_index(source_clip.string(), base.data(), nb);
            if (clip->d != dim || clip->nlist != size_t(nlist) || clip->ntotal != faiss::idx_t(nb))
                throw std::runtime_error("Source CLIP index does not match this experiment");
            std::cout << "Recalibrating leaf lambdas with existing leaf clusters" << std::endl;
        } else {
            std::cout << "Creating new IVF-CLIP lists: no compatible cached leaf index" << std::endl;
            auto clip_quantizer = std::make_unique<faiss::IndexFlatL2>(dim);
            clip_quantizer->add(nlist, quantizer->get_xb());
            clip = std::make_unique<vlsm::IndexIVFCLIP>(std::move(clip_quantizer), dim, nlist);
            clip->is_trained = true;
            clip->add(nb, base.data());
        }
        // Calibrate on base vectors, keeping benchmark queries out of calibration.
        clip->compute_lambda_by_par(int(nb), base.data(), lambda_queries, lambda_vectors, slices, quantile);
        save_atomic(clip_path, [&](const std::string& path) { clip->save_index(path); });
    }
    if (clip->d != dim || clip->nlist != size_t(nlist) || clip->ntotal != faiss::idx_t(nb))
        throw std::runtime_error("Cached CLIP index does not match this experiment");
    if (methods.count("IVFFLAT")) {
        // Native Faiss scanner over the same already-loaded leaf lists. Borrow
        // their storage; no re-training, vector assignment, add(), or full copy.
        std::cout << "IVFFLAT: reusing loaded leaf centers and lists" << std::endl;
        faiss::IndexIVFFlat flat(clip->quantizer, dim, nlist, faiss::METRIC_L2);
        flat.replace_invlists(clip->invlists, false);
        flat.is_trained = true;
        flat.ntotal = clip->ntotal;
        omp_set_num_threads(1);
        measure("IVFFLAT", [&](const float* q, float* dist, faiss::idx_t* ids) {
            flat.search(1, q, k, dist, ids);
        }, [&](int probe) { flat.nprobe = probe; }, opts, queries, dim, nq, gt, kgt, csv, trace);
    }
    clip->nprobe = nprobe;
    omp_set_num_threads(1);
    if (methods.count("IVFCLIP"))
        measure("IVFCLIP", [&](const float* q, float* dist, faiss::idx_t* ids) {
            clip->search_alabation(1, q, k, dist, ids, nullptr, nullptr, 0);
        }, [&](int probe) { clip->nprobe = probe; }, opts, queries, dim, nq, gt, kgt, csv, trace);

    if (!methods.count("HIVFCLIP")) return 0;

    omp_set_num_threads(opts.integer("build-threads"));
    std::unique_ptr<vlsm::IndexHIVFCLIP> hierarchy;
    if (fs::exists(hierarchy_path)) {
        std::cout << "Loading HIVF-CLIP cache: structure and lambda parameters already match" << std::endl;
        clip.reset();
        hierarchy = vlsm::IndexHIVFCLIP::load_index(
            hierarchy_path.string(), clip_path.string(), base.data(), nb);
    } else {
        const fs::path source_hierarchy = opts.has("source-cache-dir")
            ? fs::path(opts.str("source-cache-dir")) / "hivf_clip.bin" : fs::path();
        if (!source_hierarchy.empty() && fs::exists(source_hierarchy) &&
            !opts.integer("rebuild-hierarchy", 0)) {
            clip.reset();
            hierarchy = vlsm::IndexHIVFCLIP::load_index(
                source_hierarchy.string(), clip_path.string(), base.data(), nb);
            if (hierarchy->d != size_t(dim) || hierarchy->height != size_t(height) ||
                hierarchy->nlist != size_t(nlist) || hierarchy->ntotal != faiss::idx_t(nb))
                throw std::runtime_error("Source hierarchy does not match this experiment");
            std::cout << "Reusing existing HIVF hierarchy: centers and child lists unchanged" << std::endl;
            hierarchy->refresh_leaf_lambda_metadata();
            if (opts.has("recalibrate-upper") && opts.integer("recalibrate-upper", 0)) {
                std::cout << "Recalculating upper lambdas only (no clustering)" << std::endl;
                hierarchy->recompute_upper_lambdas(int(nb), base.data(), upper_queries,
                                                  upper_vectors, slices, quantile);
            }
        } else {
            std::cout << "Building upper hierarchy: height changed or no compatible saved tree" << std::endl;
            hierarchy = std::make_unique<vlsm::IndexHIVFCLIP>(dim, faiss::METRIC_L2);
            hierarchy->src_ivf = std::move(clip);
            hierarchy->nlist = nlist;
            hierarchy->buildIndex(nlist, height, int(nb), base.data(),
                                  upper_queries, upper_vectors, slices, quantile);
        }
        save_atomic(hierarchy_path, [&](const std::string& path) {
            hierarchy->save_index(path, clip_path.string());
        });
    }
    if (hierarchy->d != size_t(dim) || hierarchy->nlist != size_t(nlist) ||
        hierarchy->height != size_t(height) || hierarchy->ntotal != faiss::idx_t(nb))
        throw std::runtime_error("Cached hierarchy does not match this experiment");
    hierarchy->nprobe = nprobe;
    omp_set_num_threads(1);
    measure("HIVFCLIP", [&](const float* q, float* dist, faiss::idx_t* ids) {
        hierarchy->search_alabation(1, q, k, dist, ids, nullptr, nullptr, 0);
    }, [&](int probe) { hierarchy->nprobe = probe; }, opts, queries, dim, nq, gt, kgt, csv, trace);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const Options opts(argc, argv);
        if (opts.has("list-nprobes")) {
            const auto probes = probe_grid(opts);
            for (size_t i = 0; i < probes.size(); ++i)
                std::cout << (i ? "," : "") << probes[i];
            std::cout << '\n';
            return 0;
        }
        return run(opts);
    }
    catch (const std::exception& error) {
        std::cerr << "NList benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
