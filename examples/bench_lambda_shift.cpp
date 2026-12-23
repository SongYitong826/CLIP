// Query-distribution shift: fixed index, independently calibrated lambda tables.
#include "index_ivf_clip.h"
#include "utils/io.h"
#include "utils/utils.h"
#include <faiss/IndexFlat.h>
#include <faiss/index_io.h>
#include <omp.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Options {
    std::map<std::string, std::string> values;
    Options(int argc, char** argv) {
        if (argc % 2 != 1) throw std::invalid_argument("Expected --key value pairs");
        for (int i = 1; i < argc; i += 2)
            if (!values.emplace(argv[i], argv[i + 1]).second)
                throw std::invalid_argument("Duplicate option");
    }
    std::string str(const std::string& key) const { return values.at("--" + key); }
    int number(const std::string& key, int minimum = 1) const {
        size_t end;
        const auto value = str(key);
        int n = std::stoi(value, &end);
        if (end != value.size() || n < minimum) throw std::invalid_argument("Invalid " + key);
        return n;
    }
    std::vector<double> list(const std::string& key) const {
        std::vector<double> out;
        std::istringstream stream(str(key));
        std::string part;
        while (std::getline(stream, part, ',')) {
            size_t end;
            double v = std::stod(part, &end);
            if (end != part.size() || !std::isfinite(v)) throw std::invalid_argument("Invalid " + key);
            out.push_back(v);
        }
        if (out.empty()) throw std::invalid_argument("Empty " + key);
        return out;
    }
};

struct Table {
    float min_dist, step;
    std::vector<float> lambda;
    explicit Table(const vlsm::IndexIVFCLIP& index)
        : min_dist(index.minDist), step(index.step), lambda(index.lambdas) {
        if (!(step > 0) || !std::isfinite(step) || lambda.empty())
            throw std::runtime_error("Invalid lambda table");
        for (float v : lambda)
            if (!std::isfinite(v) || v < -1 || v > 1.00001f)
                throw std::runtime_error("Empty/invalid calibration bucket; increase sample budget or reduce slices");
    }
    void apply(vlsm::IndexIVFCLIP& index) const {
        index.minDist = min_dist; index.step = step;
        index.N = lambda.size(); index.lambdas = lambda;
    }
    float at(float d2) const {
        int bin = int((d2 - min_dist) / step);
        return lambda[std::clamp(bin, 0, int(lambda.size()) - 1)];
    }
};

void self_test() {
    omp_set_num_threads(1);
    auto quantizer = std::make_unique<faiss::IndexFlatL2>(2);
    const float center[] = {0, 0}, base[] = {1, 0, 0.6f, 0.8f}, query[] = {1, 0};
    quantizer->add(1, center);
    vlsm::IndexIVFCLIP index(std::move(quantizer), 2, 1);
    index.is_trained = true;
    index.add(2, base);
    index.compute_lambda_by_par(1, query, 1, 2, 1, 1, 1, true);
    const float excluded = index.lambdas[0];
    index.compute_lambda_by_par(1, query, 1, 2, 1, 1, 1, false);
    const float included = index.lambdas[0];
    if (std::abs(excluded - 0.6f) > 1e-5f || std::abs(included - 1) > 1e-5f)
        throw std::runtime_error("Independent-query ID exclusion test failed");
    index.compute_lambda_by_par(1, query, 1, 2, 1, 0.999f);
    const Table defaults(index);
    index.compute_lambda_by_par(1, query, 1, 2, 1, 0.999f, 12345, true);
    const Table explicit_defaults(index);
    if (defaults.lambda != explicit_defaults.lambda || defaults.step != explicit_defaults.step ||
        defaults.min_dist != explicit_defaults.min_dist)
        throw std::runtime_error("Default calibration compatibility test failed");
    // One rare history direction must survive: sampling with replacement or
    // taking a quantile could discard it. Full reference sampling is seed independent.
    std::vector<float> history(200, 0.f);
    for (size_t i = 0; i < 100; ++i) history[2 * i] = -1.f;
    history[198] = 1.f;
    index.compute_lambda_from_history_quantile(100, history.data(), 2, 4, 1, 42);
    if (index.lambdas != std::vector<float>(4, 1.f))
        throw std::runtime_error("History quantile=1 must retain the maximum");
    index.compute_lambda_from_history_quantile(100, history.data(), 2, 4, 0.99, 42);
    if (std::abs(index.lambdas[0] + 0.6f) > 1e-5f || index.lambdas[1] != 1.f)
        throw std::runtime_error("History nearest-rank quantile/empty-bin test failed");
    for (unsigned seed : {1u, 42u, 12345u}) {
        index.compute_lambda_from_history(100, history.data(), 2, 4, seed);
        if (index.lambdas != std::vector<float>(4, 1.f) || std::abs(index.minDist - 1.f) > 1e-6f)
            throw std::runtime_error("History maximum/empty-bucket coverage test failed");
    }
    // Verify the actual observed maximum, rather than always returning a guard of 1.
    const float angled_query[] = {0.f, 1.f};
    index.compute_lambda_from_history(1, angled_query, 2, 1, 42);
    if (std::abs(index.lambdas[0] - 0.8f) > 1e-5f)
        throw std::runtime_error("History maximum cosine value test failed");
    std::vector<float> reordered = history;
    // Reverse whole query records, retaining coordinate order.
    for (size_t i = 0; i < 100; ++i)
        std::copy_n(history.data() + 2 * (99 - i), 2, reordered.data() + 2 * i);
    index.compute_lambda_from_history(100, reordered.data(), 2, 4, 42);
    if (index.lambdas != std::vector<float>(4, 1.f))
        throw std::runtime_error("History order invariance test failed");
    auto sparse_centers = std::make_unique<faiss::IndexFlatL2>(2);
    const float centers_with_empty_list[] = {0.f, 0.f, 100.f, 100.f};
    sparse_centers->add(2, centers_with_empty_list);
    vlsm::IndexIVFCLIP sparse(std::move(sparse_centers), 2, 2);
    sparse.is_trained = true; sparse.add(2, base);
    const float spaced_history[] = {0.f, 1.f, 0.f, 2.f, 0.f, 3.f};
    sparse.compute_lambda_from_history(3, spaced_history, 2, 4, 42);
    const std::vector<float> expected_bins{0.8f, 0.8f, 1.f, 0.8f};
    for (size_t bin = 0; bin < expected_bins.size(); ++bin)
        if (std::abs(sparse.lambdas[bin] - expected_bins[bin]) > 1e-5f)
            throw std::runtime_error("History distance-bucket maximum test failed");
    if (std::abs(sparse.minDist - 1.f) > 1e-6f || std::abs(sparse.step - 2.f) > 1e-6f)
        throw std::runtime_error("Empty lists affected history bin boundaries");
    std::cout << "Calibration self-test passed\n";
}

std::ofstream csv_file(const fs::path& path, const std::string& header) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write " + path.string());
    out << header << '\n' << std::setprecision(12);
    return out;
}

int run(const Options& opts) {
    const int nlist = opts.number("nlist"), k = opts.number("k");
    const int threads = opts.number("build-threads"), repeats = opts.number("repeats");
    const int slices = opts.number("slices"), n_c = opts.number("lambda-vectors");
    const double quantile = opts.list("quantile").at(0);
    const std::string history_mode = opts.values.count("--history-calibration")
        ? opts.str("history-calibration") : "observed_max";
    if (history_mode != "observed_max" && history_mode != "quantile")
        throw std::invalid_argument("Unknown history calibration estimator");
    if (quantile <= 0 || quantile > 1 || slices < 2) throw std::invalid_argument("Require quantile in (0,1], slices >= 2");
    auto shifts = opts.list("shifts"), seeds = opts.list("seeds"), probes = opts.list("nprobes");
    for (auto shift : shifts) if (shift < 0) throw std::invalid_argument("Negative shift");
    for (auto seed : seeds) if (seed < 0 || seed != std::floor(seed) || seed > UINT32_MAX)
        throw std::invalid_argument("Invalid seed");
    for (auto probe : probes) if (probe < 1 || probe > nlist || probe != std::floor(probe))
        throw std::invalid_argument("Invalid nprobe");
    std::vector<float> base, original;
    size_t nb, nq; int dim, dq;
    if (!vlsm::utils::read_fvecs_flat(opts.str("base"), base, nb, dim) ||
        !vlsm::utils::read_fvecs_flat(opts.str("query"), original, nq, dq) || dq != dim || dim <= 0)
        throw std::runtime_error("Cannot read matching base/query fvecs");
    if (nb < size_t(nlist) || nb < size_t(k) || nb > size_t(INT32_MAX)) throw std::runtime_error("Invalid base size");
    const size_t ncq = opts.number("calibration-queries"), ntq = opts.number("queries");
    if (ncq + ntq > nq) throw std::runtime_error("Not enough disjoint calibration/test queries");
    const int n_q = std::min(opts.number("lambda-queries"), int(ncq));
    if (nb < size_t(n_q)) throw std::runtime_error("Base too small for calibration");
    const fs::path output = opts.str("output-dir");
    fs::create_directories(output);
    auto results = csv_file(output / "results.csv", "dataset,shift,seed,method,nprobe,k,nqueries,repeat,qps,recall,latency_ms,scanned_per_query");
    auto perquery = csv_file(output / "per_query.csv", "dataset,shift,seed,method,nprobe,query_id,hits,search_us");
    auto tables = csv_file(output / "lambda_tables.csv", "dataset,shift,seed,method,bin,min_dist,step,lambda,calibration_seconds,n_q,n_c");
    auto sources = csv_file(output / "calibration_sources.csv", "dataset,shift,seed,method,query_role,pool_queries,sampled_queries,query_ids_match_base,query_sampling,reducer");
    auto diagnostics = csv_file(output / "diagnostics.csv", "dataset,shift,seed,method,mean_lambda,signed_lambda_gap,absolute_lambda_gap,outside_range_fraction,cos_exceed_fraction,pair_count");
    const std::string dataset = opts.str("dataset");
    omp_set_dynamic(0); omp_set_num_threads(threads);

    // One immutable clustering and database for all seeds, shifts and lambda sources.
    auto centers = std::make_unique<faiss::IndexFlatL2>(dim);
    const fs::path center_path = opts.str("centroids");
    if (!opts.str("centroids").empty()) {
        std::unique_ptr<faiss::Index> loaded(faiss::read_index(center_path.c_str()));
        auto* flat = dynamic_cast<faiss::IndexFlatL2*>(loaded.get());
        if (!flat || flat->d != dim || flat->ntotal != nlist) throw std::runtime_error("Centroid mismatch");
        centers->add(nlist, flat->get_xb());
    } else {
        faiss::IndexIVFFlat trainer(centers.get(), dim, nlist);
        trainer.cp.seed = opts.number("index-seed", 0);
        trainer.cp.niter = opts.number("train-iterations");
        trainer.train(nb, base.data());
    }
    faiss::write_index(centers.get(), (output / "centroids.faissindex").c_str());
    faiss::IndexIVFFlat flat(centers.get(), dim, nlist);
    flat.is_trained = true; flat.add(nb, base.data());
    auto clip_centers = std::make_unique<faiss::IndexFlatL2>(dim);
    clip_centers->add(nlist, centers->get_xb());
    vlsm::IndexIVFCLIP clip(std::move(clip_centers), dim, nlist);
    clip.is_trained = true; clip.add(nb, base.data());
    faiss::IndexFlatL2 exact(dim); exact.add(nb, base.data());
    std::cout << "dataset=" << dataset << " nb=" << nb << " d=" << dim << " calibration=" << ncq
              << " test=" << ntq << " effective_lambda_queries=" << n_q << std::endl;

    // Shift norm = beta * RMS distance to the database mean; one direction for this dataset.
    std::vector<double> mean(dim, 0);
    for (size_t i = 0; i < nb; ++i) for (int j = 0; j < dim; ++j) mean[j] += base[i * dim + j];
    for (double& v : mean) v /= nb;
    double variance = 0;
    for (size_t i = 0; i < nb; ++i) for (int j = 0; j < dim; ++j) {
        double diff = base[i * dim + j] - mean[j]; variance += diff * diff;
    }
    const double rms = std::sqrt(variance / nb);
    std::mt19937 shift_rng(opts.number("direction-seed", 0));
    std::normal_distribution<float> normal;
    std::vector<float> direction(dim);
    double norm = 0;
    for (float& v : direction) { v = normal(shift_rng); norm += double(v) * v; }
    for (float& v : direction) v /= std::sqrt(norm);
    auto geometry = csv_file(output / "geometry.csv", "dataset,dimension,database_rms,direction_component");
    for (int j = 0; j < dim; ++j) geometry << dataset << ',' << j << ',' << rms << ',' << direction[j] << '\n';

    // The calibration split simulates past query history; test queries are held out.
    // This stationary-history experiment has no timestamps or online update delay.
    std::vector<size_t> order(nq); std::iota(order.begin(), order.end(), 0);
    std::mt19937 split_rng(opts.number("split-seed", 0)); std::shuffle(order.begin(), order.end(), split_rng);
    std::vector<float> calibration(ncq * dim), test(ntq * dim);
    auto split = csv_file(output / "query_split.csv", "role,position,original_query_id");
    for (size_t i = 0; i < ncq + ntq; ++i) {
        const bool cal = i < ncq; const size_t position = cal ? i : i - ncq;
        auto& target = cal ? calibration : test;
        std::copy_n(original.data() + order[i] * dim, dim, target.data() + position * dim);
        split << (cal ? "calibration" : "test") << ',' << position << ',' << order[i] << '\n';
    }
    auto shifted = [&](const std::vector<float>& input, double beta) {
        auto out = input;
        for (size_t i = 0; i < out.size(); ++i) out[i] += beta * rms * direction[i % dim];
        return out;
    };
    auto calibrate = [&](unsigned seed, double shift_label, const std::string& method, const float* q, int count, bool base_ids) {
        // Database vectors are pseudoqueries only for the initial base_lambda.
        // History updates must use the independent calibration/query-history pool.
        if (method != "base_lambda" && (base_ids || q == base.data()))
            throw std::invalid_argument("Query-history recalibration cannot use database pseudoqueries");
        omp_set_num_threads(threads);
        auto start = Clock::now();
        const bool history_max = method != "base_lambda" && history_mode == "observed_max";
        if (history_max) clip.compute_lambda_from_history(count, q, n_c, slices, seed);
        else clip.compute_lambda_by_par(count, q, n_q, n_c, slices, quantile, seed, base_ids);
        double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        Table table(clip);
        for (size_t b = 0; b < table.lambda.size(); ++b)
            tables << dataset << ',' << shift_label << ',' << seed << ',' << method << ',' << b << ','
                   << table.min_dist << ',' << table.step << ',' << table.lambda[b] << ',' << seconds << ','
                   << (history_max ? count : n_q) << ',' << n_c << '\n';
        tables.flush();
        sources << dataset << ',' << shift_label << ',' << seed << ',' << method << ','
                << (base_ids ? "database_initialization" : "held_out_query_history") << ','
                << count << ',' << (history_max ? count : n_q) << ',' << (base_ids ? 1 : 0) << ','
                << (history_max ? "all_once,maximum" : "with_replacement,quantile") << '\n';
        sources.flush();
        return table;
    };
    std::vector<Table> base_tables, query0_tables;
    for (double seed : seeds) {
        base_tables.push_back(calibrate(seed, 0, "base_lambda", base.data(), nb, true));
        if (history_mode == "observed_max") {
            // No distribution change: keep the initial index state, including bin boundaries.
            query0_tables.push_back(base_tables.back());
            const auto& table = query0_tables.back();
            for (size_t b = 0; b < table.lambda.size(); ++b)
                tables << dataset << ",0," << seed << ",query0_lambda," << b << ',' << table.min_dist << ','
                    << table.step << ',' << table.lambda[b] << ",0,0,0\n";
            sources << dataset << ",0," << seed << ",query0_lambda,shared_initial_baseline," << ncq
                    << ",0,1,not_run,preserve_initial\n";
        } else query0_tables.push_back(calibrate(seed, 0, "query0_lambda", calibration.data(), ncq, false));
    }
    for (double beta : shifts) {
        std::cout << "shift=" << beta << " recomputing exact ground truth" << std::endl;
        auto qs = shifted(test, beta), cqs = shifted(calibration, beta);
        std::vector<float> gt_dist(ntq * k);
        std::vector<faiss::idx_t> gt(ntq * k);
        omp_set_num_threads(threads);
        exact.search(ntq, qs.data(), k, gt_dist.data(), gt.data());
        // Save independently computed GT for verification/reuse.
        auto gt_csv = csv_file(output / ("groundtruth_shift" + std::to_string(beta) + ".csv"), "query_id,rank,base_id,distance_squared");
        for (size_t i = 0; i < ntq; ++i) for (int rank = 0; rank < k; ++rank)
            gt_csv << i << ',' << rank << ',' << gt[i * k + rank] << ',' << gt_dist[i * k + rank] << '\n';
        const int diagnostic_probe = int(*std::max_element(probes.begin(), probes.end()));
        const size_t diagnostic_queries = std::min(ntq, size_t(opts.number("diagnostic-queries")));
        std::vector<float> coarse(diagnostic_queries * diagnostic_probe);
        std::vector<faiss::idx_t> keys(coarse.size());
        omp_set_num_threads(1);
        centers->search(diagnostic_queries, qs.data(), diagnostic_probe, coarse.data(), keys.data());
        for (size_t si = 0; si < seeds.size(); ++si) {
            const unsigned seed = seeds[si];
            const Table matched = cqs == calibration ? query0_tables[si]
                : calibrate(seed, beta, "matched_lambda", cqs.data(), ncq, false);
            std::array<Table, 3> selected{base_tables[si], query0_tables[si], matched};
            const std::array<std::string, 4> names{"base_lambda", "query0_lambda", "matched_lambda", "ivfflat"};
            // Diagnostics use identical query/list/vector pairs for all three tables.
            std::array<double, 3> sum{}, signed_gap{}, abs_gap{}, outside{}, exceed{};
            size_t pairs = 0, list_pairs = 0;
            std::mt19937 diagnostic_rng(8128);
            const float* cs = centers->get_xb();
            for (size_t i = 0; i < diagnostic_queries; ++i) for (int p = 0; p < diagnostic_probe; ++p) {
                const size_t loc = i * diagnostic_probe + p; const auto l = keys[loc];
                const size_t sz = clip.invlists->list_size(l);
                if (!sz) continue;
                ++list_pairs;
                const float d2 = coarse[loc], target = matched.at(d2);
                for (size_t m = 0; m < 3; ++m) {
                    const float value = selected[m].at(d2);
                    sum[m] += value; signed_gap[m] += value - target; abs_gap[m] += std::abs(value - target);
                    outside[m] += d2 < selected[m].min_dist || d2 > selected[m].min_dist + slices * selected[m].step;
                }
                const float* codes = reinterpret_cast<const float*>(clip.invlists->get_codes(l));
                const float* q = qs.data() + i * dim; const float* c = cs + l * dim;
                std::vector<float> cq(dim); faiss::fvec_sub(dim, q, c, cq.data());
                std::uniform_int_distribution<size_t> pick(0, sz - 1);
                const size_t count = std::min(sz, size_t(opts.number("diagnostic-vectors")));
                for (size_t vi = 0; vi < count; ++vi) {
                    const float cosine = vlsm::utils::cos_theta_with_cq(c, q, codes + pick(diagnostic_rng) * dim, dim, cq.data());
                    if (!std::isfinite(cosine)) continue;
                    ++pairs;
                    for (size_t m = 0; m < 3; ++m) exceed[m] += cosine > selected[m].at(d2) + 1e-6f;
                }
            }
            const double count = std::max(size_t(1), list_pairs);
            for (size_t m = 0; m < 3; ++m)
                diagnostics << dataset << ',' << beta << ',' << seed << ',' << names[m] << ','
                            << sum[m] / count << ',' << signed_gap[m] / count << ',' << abs_gap[m] / count << ','
                            << outside[m] / count << ',' << exceed[m] / std::max(size_t(1), pairs) << ',' << pairs << '\n';
            diagnostics.flush();

            omp_set_num_threads(1);
            std::vector<float> distances(k); std::vector<faiss::idx_t> labels(k);
            std::vector<std::vector<faiss::idx_t>> zero_reference;
            for (double probe : probes) {
                clip.nprobe = flat.nprobe = probe;
                if (beta == 0) zero_reference.assign(ntq, {});
                for (int repeat = 1; repeat <= repeats; ++repeat) {
                    // Randomized method order reduces systematic cache/thermal bias.
                    std::array<int, 4> methods{0, 1, 2, 3};
                    std::mt19937 method_rng(seed + 104729 * repeat + unsigned(probe));
                    std::shuffle(methods.begin(), methods.end(), method_rng);
                    for (int m : methods) {
                        if (m < 3) selected[m].apply(clip);
                        auto search = [&](size_t qi) {
                            if (m == 3) flat.search(1, qs.data() + qi * dim, k, distances.data(), labels.data());
                            else clip.search_alabation(1, qs.data() + qi * dim, k, distances.data(), labels.data(), nullptr, nullptr, 0);
                        };
                        const size_t warmup = std::min(ntq, size_t(opts.number("warmup", 0)));
                        for (size_t qi = 0; qi < warmup; ++qi) search(qi);
                        double seconds = 0, hits = 0;
                        for (size_t qi = 0; qi < ntq; ++qi) {
                            const auto start = Clock::now(); search(qi);
                            const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                            seconds += elapsed;
                            int query_hits = 0;
                            for (int rank = 0; rank < k; ++rank)
                                query_hits += std::find(labels.begin(), labels.end(), gt[qi * k + rank]) != labels.end();
                            hits += query_hits;
                            if (repeat == 1) {
                                perquery << dataset << ',' << beta << ',' << seed << ',' << names[m] << ',' << probe << ','
                                         << qi << ',' << query_hits << ',' << elapsed * 1e6 << '\n';
                                if (beta == 0 && (m == 1 || m == 2 || (history_mode == "observed_max" && m == 0))) {
                                    if (zero_reference[qi].empty()) zero_reference[qi] = labels;
                                    else if (zero_reference[qi] != labels) throw std::runtime_error("Zero-shift matching calibration changed results");
                                }
                            }
                        }
                        // Instrumentation is a separate untimed pass, so QPS excludes diagnostic overhead.
                        double scanned = 0;
                        if (m < 3 && repeat == 1) {
                            vlsm::MyIVFStats stats;
                            for (size_t qi = 0; qi < ntq; ++qi)
                                clip.search_alabation(1, qs.data() + qi * dim, k, distances.data(), labels.data(), nullptr, &stats.base, 0);
                            scanned = double(stats.base.ndis) / ntq;
                        } else if (m == 3 && repeat == 1) {
                            std::vector<faiss::idx_t> ids(probe); std::vector<float> dists(probe);
                            for (size_t qi = 0; qi < ntq; ++qi) {
                                centers->search(1, qs.data() + qi * dim, probe, dists.data(), ids.data());
                                for (auto id : ids) scanned += flat.invlists->list_size(id);
                            }
                            scanned /= ntq;
                        }
                        results << dataset << ',' << beta << ',' << seed << ',' << names[m] << ',' << probe << ',' << k << ','
                                << ntq << ',' << repeat << ',' << ntq / seconds << ',' << hits / (ntq * k) << ','
                                << seconds * 1000 / ntq << ',' << (repeat == 1 ? std::to_string(scanned) : "") << '\n';
                        results.flush(); perquery.flush();
                        std::cout << "shift=" << beta << " seed=" << seed << " nprobe=" << probe << " repeat=" << repeat
                                  << ' ' << names[m] << " QPS=" << ntq / seconds << " Recall=" << hits / (ntq * k) << std::endl;
                    }
                }
            }
        }
    }
    if (!results || !perquery || !tables || !sources || !diagnostics) throw std::runtime_error("CSV write failed");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        return run(Options(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "lambda shift benchmark: " << error.what() << '\n'; return 1;
    }
}
