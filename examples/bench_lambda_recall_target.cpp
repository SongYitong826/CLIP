// Select a query-calibrated lambda margin and nprobe using independent validation queries.
#include "index_ivf_clip.h"
#include "utils/io.h"
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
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
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Row = std::vector<std::string>;
std::vector<Row> read_csv(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot read " + path.string());
    std::vector<Row> out; std::string line;
    std::getline(stream, line);
    while (std::getline(stream, line)) {
        Row row; std::istringstream parts(line); std::string part;
        while (std::getline(parts, part, ',')) row.push_back(part);
        if (!row.empty()) out.push_back(row);
    }
    return out;
}
std::ofstream output_csv(const fs::path& path, const std::string& header) {
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("Cannot write " + path.string());
    stream << header << '\n' << std::setprecision(12); return stream;
}
struct Table {
    float minimum = 0, step = 0;
    std::vector<float> values;
    void apply(vlsm::IndexIVFCLIP& clip, float margin) const {
        clip.minDist = minimum; clip.step = step; clip.N = values.size(); clip.lambdas = values;
        for (float& value : clip.lambdas) value = std::min(1.0f, value + margin);
    }
};
struct Result { double qps, recall, scans = 0; };

int history_grid(const std::map<std::string, std::string>& options, vlsm::IndexIVFCLIP& clip,
                 const std::vector<float>& base, const std::vector<float>& original,
                 const std::set<size_t>& used, const std::vector<size_t>& history_ids,
                 const std::vector<float>& direction, double rms, const std::vector<double>& shifts,
                 const fs::path& output, const std::string& dataset, int k) {
    const size_t nq = original.size() / clip.d;
    std::vector<size_t> validation_ids;
    for (size_t id = 0; id < nq; ++id) if (!used.count(id)) validation_ids.push_back(id);
    const size_t count = std::stoull(options.at("--validation-queries"));
    if (!count || validation_ids.size() < count) throw std::runtime_error("Insufficient unused validation queries");
    std::mt19937 split_rng(8101); std::shuffle(validation_ids.begin(), validation_ids.end(), split_rng);
    validation_ids.resize(count);
    auto split = output_csv(output / "validation_split.csv", "position,original_query_id");
    for (size_t i = 0; i < count; ++i) split << i << ',' << validation_ids[i] << '\n';
    struct Candidate { int bins; double quantile; Table table; };
    std::vector<Candidate> candidates;
    std::istringstream configurations(options.at("--candidates")); std::string part;
    while (std::getline(configurations, part, ',')) {
        const auto colon = part.find(':');
        if (colon == std::string::npos) throw std::runtime_error("Expected bins:quantile candidates");
        const int bins = std::stoi(part.substr(0, colon)); const double quantile = std::stod(part.substr(colon + 1));
        if (bins < 2 || !(quantile > 0 && quantile <= 1)) throw std::runtime_error("Invalid history grid candidate");
        candidates.push_back({bins, quantile, {}});
    }
    if (candidates.empty()) throw std::runtime_error("No history candidates");
    // Optional database-initializer candidates are fitted once, before any
    // shifted queries are observed. Their tables stay fixed across all shifts.
    const int initial_bins = options.count("--initial-candidate-bins")
        ? std::stoi(options.at("--initial-candidate-bins")) : 0;
    const unsigned seed = std::stoul(options.at("--seeds"));
    const int budget = std::stoi(options.at("--history-vectors"));
    if (initial_bins) for (auto& candidate : candidates) if (candidate.bins == initial_bins) {
        clip.compute_lambda_by_par(clip.ntotal, base.data(), history_ids.size(), budget,
                                   candidate.bins, candidate.quantile, seed, true);
        candidate.table = {clip.minDist, clip.step, clip.lambdas};
    }
    clip.nprobe = std::stoull(options.at("--nprobes"));
    auto grid = output_csv(output / "validation_grid.csv", "dataset,shift,seed,bins,quantile,nprobe,k,nqueries,qps,recall,latency_ms");
    auto tables = output_csv(output / "candidate_tables.csv", "dataset,shift,seed,bins,quantile,bin,min_dist,step,lambda");
    auto perquery = output_csv(output / "validation_per_query.csv", "dataset,shift,seed,bins,quantile,query_id,hits");
    faiss::IndexFlatL2 exact(clip.d); exact.add(clip.ntotal, base.data());
    auto transform = [&](const std::vector<size_t>& ids, double beta) {
        std::vector<float> values(ids.size() * clip.d);
        for (size_t i = 0; i < ids.size(); ++i) for (int j = 0; j < clip.d; ++j)
            values[i * clip.d + j] = original[ids[i] * clip.d + j] + beta * rms * direction[j];
        return values;
    };
    std::vector<float> distances(k); std::vector<faiss::idx_t> labels(k);
    for (double beta : shifts) {
        auto history = transform(history_ids, beta), validation = transform(validation_ids, beta);
        std::vector<float> vd(count * k); std::vector<faiss::idx_t> gt(count * k);
        omp_set_num_threads(16); exact.search(count, validation.data(), k, vd.data(), gt.data());
        auto saved_gt = output_csv(output / ("validation_groundtruth_shift" + std::to_string(beta) + ".csv"), "query_id,rank,base_id,distance_squared");
        for (size_t qi = 0; qi < count; ++qi) for (int rank = 0; rank < k; ++rank)
            saved_gt << qi << ',' << rank << ',' << gt[qi * k + rank] << ',' << vd[qi * k + rank] << '\n';
        for (auto& candidate : candidates) {
            if (!initial_bins || candidate.bins != initial_bins) {
                omp_set_num_threads(16);
                clip.compute_lambda_from_history_quantile(history_ids.size(), history.data(), budget, candidate.bins, candidate.quantile, seed);
                candidate.table = {clip.minDist, clip.step, clip.lambdas};
            }
            candidate.table.apply(clip, 0);
            for (size_t bin = 0; bin < clip.lambdas.size(); ++bin)
                tables << dataset << ',' << beta << ',' << seed << ',' << candidate.bins << ',' << candidate.quantile << ',' << bin
                       << ',' << clip.minDist << ',' << clip.step << ',' << clip.lambdas[bin] << '\n';
        }
        tables.flush(); omp_set_num_threads(1);
        std::mt19937 order_rng(90210); std::shuffle(candidates.begin(), candidates.end(), order_rng);
        for (const auto& candidate : candidates) {
            candidate.table.apply(clip, 0);
            auto search = [&](size_t qi) { clip.search_alabation(1, validation.data() + qi * clip.d, k, distances.data(), labels.data(), nullptr, nullptr, 0); };
            for (size_t qi = 0; qi < std::min(count, size_t(10)); ++qi) search(qi);
            double seconds = 0; size_t hits = 0;
            for (size_t qi = 0; qi < count; ++qi) {
                const auto start = Clock::now(); search(qi);
                seconds += std::chrono::duration<double>(Clock::now() - start).count();
                int found = 0;
                for (int rank = 0; rank < k; ++rank)
                    found += std::find(labels.begin(), labels.end(), gt[qi * k + rank]) != labels.end();
                hits += found;
                perquery << dataset << ',' << beta << ',' << seed << ',' << candidate.bins << ',' << candidate.quantile << ',' << qi << ',' << found << '\n';
            }
            grid << dataset << ',' << beta << ',' << seed << ',' << candidate.bins << ',' << candidate.quantile << ','
                 << clip.nprobe << ',' << k << ',' << count << ',' << count / seconds << ',' << double(hits) / (count * k) << ',' << seconds * 1000 / count << '\n';
            grid.flush(); perquery.flush();
            std::cout << "validation shift=" << beta << " bins=" << candidate.bins << " quantile=" << candidate.quantile
                      << " QPS=" << count / seconds << " Recall=" << double(hits) / (count * k) << std::endl;
        }
    }
    if (!grid || !tables || !perquery || !split) throw std::runtime_error("Failed to save history grid");
    return 0;
}

int run_curve(const std::map<std::string, std::string>& options) {
    const bool scan_diagnostics = options.at("--mode") == "scan_diagnostics";
    const bool history_tune = options.at("--mode") == "history_grid";
    const bool history_max = options.at("--mode") == "history_max" || history_tune;
    const bool fixed_probe = options.at("--mode") == "fixed_probe" || scan_diagnostics;
    const std::vector<std::string> methods = history_max ? std::vector<std::string>{"matched_lambda"} : fixed_probe
        ? std::vector<std::string>{"base_lambda", "matched_lambda", "ivfflat"}
        : std::vector<std::string>{"base_lambda"};
    auto numbers = [&](const std::string& option) {
        std::vector<double> result; std::istringstream parts(options.at(option)); std::string part;
        while (std::getline(parts, part, ',')) {
            size_t end; const double value = std::stod(part, &end);
            if (end != part.size() || !std::isfinite(value)) throw std::runtime_error("Invalid " + option);
            result.push_back(value);
        }
        if (result.empty() || std::set<double>(result.begin(), result.end()).size() != result.size())
            throw std::runtime_error("Empty or duplicate " + option);
        return result;
    };
    const auto shifts = numbers("--shifts"), seed_values = numbers("--seeds"), probe_values = numbers("--nprobes");
    const int k = std::stoi(options.at("--k")), repeats = std::stoi(options.at("--repeats"));
    const int warmup = std::stoi(options.at("--warmup"));
    if (k < 1 || repeats < 1 || warmup < 0) throw std::runtime_error("Invalid timing settings");
    const std::string dataset = options.at("--dataset");
    const fs::path input = options.at("--input-dir"), output = options.at("--output-dir");
    fs::create_directories(output);
    std::vector<float> base, original; size_t nb, nq; int dim, qdim;
    if (!vlsm::utils::read_fvecs_flat(options.at("--base"), base, nb, dim) ||
        !vlsm::utils::read_fvecs_flat(options.at("--query"), original, nq, qdim) || dim != qdim || k > int(nb))
        throw std::runtime_error("Invalid base/query vectors");
    omp_set_dynamic(0); omp_set_num_threads(16);
    std::unique_ptr<faiss::Index> centers(faiss::read_index((input / "centroids.faissindex").c_str()));
    auto* saved = dynamic_cast<faiss::IndexFlat*>(centers.get());
    if (!saved || saved->d != dim) throw std::runtime_error("Invalid source centroids");
    std::unique_ptr<vlsm::IndexIVFCLIP> clip;
    if (options.at("--index").empty()) {
        auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim);
        quantizer->add(saved->ntotal, saved->get_xb());
        clip = std::make_unique<vlsm::IndexIVFCLIP>(std::move(quantizer), dim, saved->ntotal);
        clip->is_trained = true; clip->add(nb, base.data());
    } else clip = vlsm::IndexIVFCLIP::load_index(options.at("--index"), base.data(), nb);
    auto* loaded = dynamic_cast<faiss::IndexFlat*>(clip->quantizer_holder.get());
    if (clip->d != dim || clip->ntotal != faiss::idx_t(nb) || !loaded || saved->ntotal != loaded->ntotal ||
        !std::equal(saved->get_xb(), saved->get_xb() + saved->ntotal * dim, loaded->get_xb()))
        throw std::runtime_error("Cached index differs from source experiment");
    std::unique_ptr<faiss::IndexIVFFlat> flat;
    if (fixed_probe && !scan_diagnostics) {
        flat = std::make_unique<faiss::IndexIVFFlat>(saved, dim, saved->ntotal);
        flat->is_trained = true; flat->add(nb, base.data());
    }
    for (double value : probe_values)
        if (value < 1 || value > clip->nlist || value != std::floor(value)) throw std::runtime_error("Invalid nprobe");
    for (double value : seed_values)
        if (value < 0 || value > UINT32_MAX || value != std::floor(value)) throw std::runtime_error("Invalid seed");
    for (double value : shifts) if (value < 0) throw std::runtime_error("Invalid shift");
    std::vector<size_t> ids; std::set<size_t> seen;
    for (const auto& row : read_csv(input / "query_split.csv")) if (row.at(0) == "test") {
        const size_t id = std::stoull(row.at(2));
        if (id >= nq || !seen.insert(id).second || std::stoull(row.at(1)) != ids.size())
            throw std::runtime_error("Invalid test query IDs/order");
        ids.push_back(id);
    }
    if (ids.empty()) throw std::runtime_error("No test queries");
    std::vector<size_t> history_ids;
    if (history_max) {
        for (const auto& row : read_csv(input / "query_split.csv")) if (row.at(0) == "calibration") {
            const size_t id = std::stoull(row.at(2));
            if (id >= nq || !seen.insert(id).second || std::stoull(row.at(1)) != history_ids.size())
                throw std::runtime_error("History queries must be distinct and disjoint from test queries");
            history_ids.push_back(id);
        }
        if (history_ids.empty()) throw std::runtime_error("No historical queries");
    }
    std::vector<float> direction(dim); std::vector<bool> dimensions(dim, false); double rms = 0;
    for (const auto& row : read_csv(input / "geometry.csv")) {
        const size_t j = std::stoull(row.at(1));
        if (dimensions.at(j)) throw std::runtime_error("Duplicate geometry dimension");
        dimensions[j] = true; direction[j] = std::stof(row.at(3)); rms = std::stod(row.at(2));
    }
    if (!(rms > 0) || std::find(dimensions.begin(), dimensions.end(), false) != dimensions.end())
        throw std::runtime_error("Invalid shift geometry");
    if (history_tune) return history_grid(options, *clip, base, original, seen, history_ids, direction, rms, shifts, output, dataset, k);
    using TableKey = std::tuple<unsigned, std::string, double>;
    std::map<TableKey, Table> tables;
    for (const auto& row : read_csv(input / "lambda_tables.csv"))
        if (row.at(3) == "base_lambda" || fixed_probe) {
            auto& table = tables[{unsigned(std::stoul(row.at(2))), row.at(3), std::stod(row.at(1))}];
            table.minimum = std::stof(row.at(5)); table.step = std::stof(row.at(6));
            const size_t bin = std::stoull(row.at(4));
            if (table.values.size() <= bin) table.values.resize(bin + 1, -2);
            table.values[bin] = std::stof(row.at(7));
        }
    auto table_key = [](unsigned seed, const std::string& method, double shift) {
        if (method == "base_lambda") return TableKey{seed, method, 0};
        return shift == 0 ? TableKey{seed, "query0_lambda", 0} : TableKey{seed, method, shift};
    };
    if (options.count("--history-tables")) {
        for (const auto& row : read_csv(options.at("--history-tables"))) {
            if (row.at(0) != dataset || row.at(3) != "matched_lambda")
                throw std::runtime_error("History supplement dataset/method mismatch");
            auto& table = tables[table_key(unsigned(std::stoul(row.at(2))), row.at(3), std::stod(row.at(1)))];
            table.minimum = std::stof(row.at(5)); table.step = std::stof(row.at(6));
            const size_t bin = std::stoull(row.at(4));
            if (bin == 0) table.values.clear();
            if (table.values.size() != bin) throw std::runtime_error("History bins must be ordered and contiguous");
            table.values.push_back(std::stof(row.at(7)));
        }
    }
    if (options.count("--initial-quantile") || options.count("--initial-tables")) {
        if (options.count("--initial-quantile") && options.count("--initial-tables"))
            throw std::runtime_error("Choose initial quantile or saved initial tables");
        if (options.count("--initial-quantile")) {
            const double quantile = std::stod(options.at("--initial-quantile"));
            if (!(quantile > 0 && quantile <= 1)) throw std::runtime_error("Invalid initial quantile");
            for (double seed : seed_values) {
                const int bins = tables.at(table_key(unsigned(seed), "base_lambda", 0)).values.size();
                clip->compute_lambda_by_par(nb, base.data(), std::stoi(options.at("--initial-queries")),
                    std::stoi(options.at("--initial-vectors")), bins, quantile, unsigned(seed), true);
                tables[table_key(unsigned(seed), "base_lambda", 0)] = {clip->minDist, clip->step, clip->lambdas};
            }
        } else {
            for (const auto& row : read_csv(options.at("--initial-tables"))) {
                if (row.at(0) != dataset || row.at(3) != "base_lambda" || std::stod(row.at(1)) != 0)
                    throw std::runtime_error("Initial supplement dataset/method/shift mismatch");
                auto& table = tables[table_key(unsigned(std::stoul(row.at(2))), "base_lambda", 0)];
                table.minimum = std::stof(row.at(5)); table.step = std::stof(row.at(6));
                const size_t bin = std::stoull(row.at(4));
                if (bin == 0) table.values.clear();
                if (table.values.size() != bin) throw std::runtime_error("Initial bins must be ordered and contiguous");
                table.values.push_back(std::stof(row.at(7)));
            }
        }
        auto initial_output = output_csv(output / "initial_tables.csv", "dataset,shift,seed,method,bin,min_dist,step,lambda");
        for (double seed : seed_values) {
            const auto& table = tables.at(table_key(unsigned(seed), "base_lambda", 0));
            tables[table_key(unsigned(seed), "matched_lambda", 0)] = table;
            for (size_t bin = 0; bin < table.values.size(); ++bin)
                initial_output << dataset << ",0," << seed << ",base_lambda," << bin << ','
                    << table.minimum << ',' << table.step << ',' << table.values[bin] << '\n';
        }
        if (!initial_output) throw std::runtime_error("Failed to save initial tables");
    }
    struct Queries { std::vector<float> vectors; std::vector<faiss::idx_t> gt; };
    std::map<double, Queries> queries;
    for (double beta : shifts) {
        auto& q = queries[beta]; q.vectors.resize(ids.size() * dim); q.gt.resize(ids.size() * k, -1);
        for (size_t i = 0; i < ids.size(); ++i) for (int j = 0; j < dim; ++j)
            q.vectors[i * dim + j] = original[ids[i] * dim + j] + beta * rms * direction[j];
        for (const auto& row : read_csv(input / ("groundtruth_shift" + std::to_string(beta) + ".csv")))
            q.gt.at(std::stoull(row.at(0)) * k + std::stoull(row.at(1))) = std::stoll(row.at(2));
        for (auto id : q.gt) if (id < 0 || id >= faiss::idx_t(nb)) throw std::runtime_error("Invalid saved ground truth");
    }
    std::set<double> unchanged_history;
    if (history_max) {
        const int budget = std::stoi(options.at("--history-vectors"));
        const int bins = std::stoi(options.at("--history-bins"));
        const double history_quantile = options.count("--history-quantile") ? std::stod(options.at("--history-quantile")) : 1;
        if (!(history_quantile > 0 && history_quantile <= 1)) throw std::runtime_error("Invalid history quantile");
        auto table_output = output_csv(output / "lambda_tables.csv",
            "dataset,shift,seed,method,bin,min_dist,step,lambda,calibration_seconds,n_q,n_c");
        auto sources = output_csv(output / "calibration_sources.csv",
            "dataset,shift,seed,method,query_role,pool_queries,unique_queries,query_sampling,vector_sampling,reducer");
        std::vector<float> initial_history(history_ids.size() * dim);
        for (size_t i = 0; i < history_ids.size(); ++i)
            std::copy_n(original.data() + history_ids[i] * dim, dim, initial_history.data() + i * dim);
        for (double beta : shifts) {
            // Beta is only the synthetic experiment's query generator. The
            // estimator receives the observed query vectors and no shift value.
            std::vector<float> history(history_ids.size() * dim);
            for (size_t i = 0; i < history_ids.size(); ++i) for (int j = 0; j < dim; ++j)
                history[i * dim + j] = original[history_ids[i] * dim + j] + beta * rms * direction[j];
            const bool unchanged = history == initial_history;
            if (unchanged) unchanged_history.insert(beta);
            for (double seed : seed_values) {
                const auto start = Clock::now();
                if (unchanged) tables.at(table_key(unsigned(seed), "base_lambda", 0)).apply(*clip, 0);
                else clip->compute_lambda_from_history_quantile(history_ids.size(), history.data(), budget, bins, history_quantile, unsigned(seed));
                const double elapsed = unchanged ? 0 : std::chrono::duration<double>(Clock::now() - start).count();
                auto& table = tables[table_key(unsigned(seed), "matched_lambda", beta)];
                table.minimum = clip->minDist; table.step = clip->step; table.values = clip->lambdas;
                for (size_t bin = 0; bin < table.values.size(); ++bin)
                    table_output << dataset << ',' << beta << ',' << seed << ",matched_lambda," << bin << ','
                        << table.minimum << ',' << table.step << ',' << table.values[bin] << ',' << elapsed << ','
                        << (unchanged ? 0 : history_ids.size()) << ',' << (unchanged ? 0 : budget) << '\n';
                sources << dataset << ',' << beta << ',' << seed << ",matched_lambda,"
                    << (unchanged ? "shared_initial_baseline" : "held_out_query_history") << ',' << history_ids.size()
                    << ',' << (unchanged ? 0 : history_ids.size())
                    << (unchanged ? ",not_run,not_run,preserve_initial\n" : history_quantile == 1 ? ",all_once,without_replacement,maximum\n" : ",all_once,without_replacement,quantile\n");
                table_output.flush(); sources.flush();
            }
        }
        if (!table_output || !sources) throw std::runtime_error("Failed to save history calibration tables");
    }
    for (double seed : seed_values) for (double shift : shifts) for (const auto& method : methods) {
        if (method == "ivfflat") continue;
        const auto& table = tables.at(table_key(unsigned(seed), method, shift));
        if (!(table.step > 0) || !std::isfinite(table.minimum) || table.values.empty())
            throw std::runtime_error("Invalid lambda table");
        for (float value : table.values) if (!std::isfinite(value) || value < -1 || value > 1)
            throw std::runtime_error("Invalid lambda value");
    }
    auto results = output_csv(output / (scan_diagnostics ? "scan_diagnostics.csv" : "results.csv"),
        scan_diagnostics
            ? "dataset,shift,seed,method,nprobe,k,nqueries,scanned_per_query,available_per_query,scan_fraction,recall"
            : "dataset,shift,seed,method,nprobe,k,nqueries,repeat,qps,recall,latency_ms");
    std::ofstream perquery;
    if (!scan_diagnostics) perquery = output_csv(output / "per_query.csv", "dataset,shift,seed,method,nprobe,query_id,hits,search_us");
    std::vector<float> distances(k); std::vector<faiss::idx_t> labels(k);
    struct Job { double shift; unsigned seed; size_t probe; std::string method; };
    std::vector<Job> jobs;
    for (double beta : shifts) for (double seed : seed_values) for (double probe : probe_values)
        for (const auto& method : methods)
            if (!history_max || !unchanged_history.count(beta))
                jobs.push_back({beta, unsigned(seed), size_t(probe), method});
    const bool require_zero_baseline = options.count("--require-zero-baseline") && options.at("--require-zero-baseline") == "1";
    if (require_zero_baseline) for (double seed : seed_values) {
        const auto& base_table = tables.at(table_key(unsigned(seed), "base_lambda", 0));
        const auto& matched = tables.at(table_key(unsigned(seed), "matched_lambda", 0));
        if (base_table.minimum != matched.minimum || base_table.step != matched.step || base_table.values != matched.values)
            throw std::runtime_error("Unchanged-history table differs from the initial baseline");
    }
    std::map<std::tuple<unsigned, size_t, size_t>, std::vector<faiss::idx_t>> zero_labels;
    omp_set_num_threads(1);
    for (int repeat = 1; repeat <= (scan_diagnostics ? 1 : repeats); ++repeat) {
        std::mt19937 rng(90210 + repeat); std::shuffle(jobs.begin(), jobs.end(), rng);
        for (const auto& job : jobs) {
            const auto& q = queries.at(job.shift); clip->nprobe = job.probe;
            if (job.method == "ivfflat" && flat) flat->nprobe = job.probe;
            if (job.method != "ivfflat") tables.at(table_key(job.seed, job.method, job.shift)).apply(*clip, 0);
            if (scan_diagnostics) {
                vlsm::MyIVFStats stats;
                double available = 0;
                size_t hits = 0;
                std::vector<faiss::idx_t> keys(job.probe);
                std::vector<float> coarse(job.probe);
                for (size_t i = 0; i < ids.size(); ++i) {
                    const float* query = q.vectors.data() + i * dim;
                    loaded->search(1, query, job.probe, coarse.data(), keys.data());
                    for (auto key : keys) available += clip->invlists->list_size(key);
                    if (job.method != "ivfflat") {
                        clip->search_alabation(1, query, k, distances.data(), labels.data(), nullptr, &stats.base, 0);
                        if (require_zero_baseline && job.shift == 0) {
                            auto& reference = zero_labels[{job.seed, job.probe, i}];
                            if (reference.empty()) reference = labels;
                            else if (reference != labels) throw std::runtime_error("Zero-shift baseline returned different neighbor IDs");
                        }
                        for (int rank = 0; rank < k; ++rank)
                            hits += std::find(labels.begin(), labels.end(), q.gt[i * k + rank]) != labels.end();
                    }
                }
                const double scanned = job.method == "ivfflat" ? available : stats.base.ndis;
                results << dataset << ',' << job.shift << ',' << job.seed << ',' << job.method << ',' << job.probe
                    << ',' << k << ',' << ids.size() << ',' << scanned / ids.size() << ',' << available / ids.size()
                    << ',' << scanned / available << ',';
                if (job.method != "ivfflat") results << double(hits) / (ids.size() * k);
                results << '\n'; results.flush();
                std::cout << dataset << " shift=" << job.shift << " seed=" << job.seed << " nprobe=" << job.probe
                    << ' ' << job.method << " scan_fraction=" << scanned / available << std::endl;
                continue;
            }
            auto search = [&](size_t i) {
                if (job.method == "ivfflat")
                    flat->search(1, q.vectors.data() + i * dim, k, distances.data(), labels.data());
                else clip->search_alabation(1, q.vectors.data() + i * dim, k, distances.data(), labels.data(), nullptr, nullptr, 0);
            };
            for (size_t i = 0; i < std::min(ids.size(), size_t(warmup)); ++i) search(i);
            double seconds = 0; size_t hits = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                const auto start = Clock::now(); search(i);
                const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
                seconds += elapsed; int found = 0;
                for (int rank = 0; rank < k; ++rank)
                    found += std::find(labels.begin(), labels.end(), q.gt[i * k + rank]) != labels.end();
                hits += found;
                if (repeat == 1) perquery << dataset << ',' << job.shift << ',' << job.seed << ',' << job.method << ','
                    << job.probe << ',' << i << ',' << found << ',' << elapsed * 1e6 << '\n';
            }
            const double qps = ids.size() / seconds, recall = double(hits) / (ids.size() * k);
            results << dataset << ',' << job.shift << ',' << job.seed << ',' << job.method << ',' << job.probe << ',' << k
                << ',' << ids.size() << ',' << repeat << ',' << qps << ',' << recall << ',' << seconds * 1000 / ids.size() << '\n';
            results.flush(); perquery.flush();
            std::cout << dataset << " shift=" << job.shift << " seed=" << job.seed << " nprobe=" << job.probe
                << " method=" << job.method << " repeat=" << repeat << " QPS=" << qps << " Recall=" << recall << std::endl;
        }
    }
    if (!results || (!scan_diagnostics && !perquery)) throw std::runtime_error("Failed to write curve measurements");
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc < 13 || argc % 2 != 1) throw std::runtime_error("Usage: --dataset D --base B --query Q --index I --input-dir R --output-dir O [--validation-cache C] [--policy conservative|guarded] [--mode curve --nprobes P --shifts S --seeds C --k K --repeats N --warmup N]");
        std::map<std::string, std::string> options;
        for (int i = 1; i < argc; i += 2)
            if (!options.emplace(argv[i], argv[i + 1]).second) throw std::runtime_error("Duplicate option");
        if (options.count("--mode")) {
            if (options.at("--mode") != "curve" && options.at("--mode") != "fixed_probe" &&
                options.at("--mode") != "scan_diagnostics" && options.at("--mode") != "history_max" && options.at("--mode") != "history_grid")
                throw std::runtime_error("Unknown benchmark mode");
            return run_curve(options);
        }
        const std::string policy = options.count("--policy") ? options.at("--policy") : "conservative";
        if (policy != "conservative" && policy != "guarded") throw std::runtime_error("Invalid validation policy");
        const std::string dataset = options.at("--dataset");
        const fs::path input = options.at("--input-dir"), output = options.at("--output-dir");
        fs::create_directories(output);
        std::vector<float> base, original; size_t nb, nq; int dim, qdim;
        if (!vlsm::utils::read_fvecs_flat(options.at("--base"), base, nb, dim) ||
            !vlsm::utils::read_fvecs_flat(options.at("--query"), original, nq, qdim) || dim != qdim)
            throw std::runtime_error("Invalid base/query vectors");
        omp_set_dynamic(0); omp_set_num_threads(16);
        std::unique_ptr<faiss::Index> centers(faiss::read_index((input / "centroids.faissindex").c_str()));
        auto* saved = dynamic_cast<faiss::IndexFlat*>(centers.get());
        if (!saved || saved->d != dim) throw std::runtime_error("Invalid source centroids");
        std::unique_ptr<vlsm::IndexIVFCLIP> clip;
        if (options.at("--index").empty()) {
            auto quantizer = std::make_unique<faiss::IndexFlatL2>(dim);
            quantizer->add(saved->ntotal, saved->get_xb());
            clip = std::make_unique<vlsm::IndexIVFCLIP>(std::move(quantizer), dim, saved->ntotal);
            clip->is_trained = true; clip->add(nb, base.data());
        } else clip = vlsm::IndexIVFCLIP::load_index(options.at("--index"), base.data(), nb);
        if (clip->d != dim || clip->ntotal != faiss::idx_t(nb)) throw std::runtime_error("Cached index mismatch");
        auto* loaded = dynamic_cast<faiss::IndexFlat*>(clip->quantizer_holder.get());
        if (!saved || !loaded || saved->ntotal != loaded->ntotal ||
            !std::equal(saved->get_xb(), saved->get_xb() + saved->ntotal * dim, loaded->get_xb()))
            throw std::runtime_error("Index centroids differ from original experiment");
        std::vector<size_t> test_ids; std::set<size_t> used;
        for (const auto& row : read_csv(input / "query_split.csv")) {
            const size_t id = std::stoull(row.at(2));
            if (id >= nq || !used.insert(id).second) throw std::runtime_error("Invalid/duplicate query split");
            if (row.at(0) == "test") test_ids.push_back(id);
        }
        std::vector<size_t> validation_ids;
        for (size_t id = 0; id < nq; ++id) if (!used.count(id)) validation_ids.push_back(id);
        if (validation_ids.size() < 200 || test_ids.empty()) throw std::runtime_error("Need 200 unused validation queries");
        std::mt19937 validation_rng(8101); std::shuffle(validation_ids.begin(), validation_ids.end(), validation_rng);
        validation_ids.resize(200);
        auto split = output_csv(output / "validation_split.csv", "position,original_query_id");
        for (size_t i = 0; i < validation_ids.size(); ++i) split << i << ',' << validation_ids[i] << '\n';
        using CacheKey = std::tuple<double, unsigned, size_t, float>;
        std::map<CacheKey, Result> validation_cache;
        if (options.count("--validation-cache")) {
            const fs::path cache = options.at("--validation-cache");
            const auto cached_ids = read_csv(cache / "validation_split.csv");
            if (cached_ids.size() != validation_ids.size()) throw std::runtime_error("Validation cache split mismatch");
            for (size_t i = 0; i < cached_ids.size(); ++i)
                if (std::stoull(cached_ids[i].at(1)) != validation_ids[i]) throw std::runtime_error("Validation cache IDs changed");
            for (const auto& row : read_csv(cache / "validation_grid.csv")) {
                if (row.size() != 9 || row.at(0) != dataset || std::stoull(row.at(5)) != validation_ids.size())
                    throw std::runtime_error("Expected unguarded validation cache with matching dataset/query count");
                validation_cache[{std::stod(row.at(1)), std::stoul(row.at(2)), std::stoull(row.at(3)), std::stof(row.at(4))}]
                    = {std::stod(row.at(6)), std::stod(row.at(7))};
            }
        }
        std::vector<float> direction(dim); double rms = 0;
        for (const auto& row : read_csv(input / "geometry.csv")) {
            direction.at(std::stoi(row.at(1))) = std::stof(row.at(3)); rms = std::stod(row.at(2));
        }
        using Key = std::tuple<double, unsigned, std::string>;
        std::map<Key, Table> tables;
        std::set<unsigned> seeds; std::set<double> shifts;
        for (const auto& row : read_csv(input / "lambda_tables.csv")) {
            const double beta = std::stod(row.at(1)); const unsigned seed = std::stoul(row.at(2));
            seeds.insert(seed); shifts.insert(beta);
            auto& table = tables[{beta, seed, row.at(3)}];
            table.minimum = std::stof(row.at(5)); table.step = std::stof(row.at(6));
            const size_t bin = std::stoull(row.at(4)); if (table.values.size() <= bin) table.values.resize(bin + 1, -2);
            table.values[bin] = std::stof(row.at(7));
        }
        for (const auto& entry : tables) {
            if (entry.second.step <= 0 || entry.second.values.empty()) throw std::runtime_error("Invalid lambda table");
            for (float value : entry.second.values) if (value < -1 || value > 1) throw std::runtime_error("Invalid lambda entry");
        }
        constexpr int k = 10;
        constexpr double target = 0.99;
        const double validation_target = policy == "conservative" ? 0.995 : 0.99;
        const float lambda_guard = policy == "conservative" ? 0.f : 0.02f;
        auto grid = output_csv(output / "validation_grid.csv", "dataset,shift,seed,nprobe,raw_lambda_margin,guarded_lambda_margin,nqueries,raw_qps,raw_recall,guarded_qps,guarded_recall,feasible");
        auto selected = output_csv(output / "selected.csv", "dataset,shift,seed,nprobe,lambda_margin,validation_qps,validation_recall,validation_target,test_target");
        auto results = output_csv(output / "results.csv", "dataset,shift,seed,method,nprobe,lambda_margin,k,nqueries,repeat,qps,recall,scanned_per_query,target_met");
        auto perquery = output_csv(output / "per_query.csv", "dataset,shift,seed,method,query_id,hits");
        faiss::IndexFlatL2 exact(dim); exact.add(nb, base.data());
        auto transform = [&](const std::vector<size_t>& ids, double beta) {
            std::vector<float> vectors(ids.size() * dim);
            for (size_t i = 0; i < ids.size(); ++i) for (int j = 0; j < dim; ++j)
                vectors[i * dim + j] = original[ids[i] * dim + j] + beta * rms * direction[j];
            return vectors;
        };
        std::vector<float> distances(k); std::vector<faiss::idx_t> labels(k);
        auto measure = [&](const std::vector<float>& queries, const std::vector<faiss::idx_t>& gt, bool stats,
                           double beta, unsigned seed, const std::string& method, bool record) {
            const size_t count = queries.size() / dim;
            auto search = [&](size_t qi, faiss::IndexIVFStats* st = nullptr) {
                clip->search_alabation(1, queries.data() + qi * dim, k, distances.data(), labels.data(), nullptr, st, 0);
            };
            for (size_t qi = 0; qi < std::min(count, size_t(20)); ++qi) search(qi);
            double seconds = 0, hits = 0;
            for (size_t qi = 0; qi < count; ++qi) {
                auto start = Clock::now(); search(qi);
                seconds += std::chrono::duration<double>(Clock::now() - start).count();
                int found = 0;
                for (int rank = 0; rank < k; ++rank)
                    found += std::find(labels.begin(), labels.end(), gt[qi * k + rank]) != labels.end();
                hits += found;
                if (record) perquery << dataset << ',' << beta << ',' << seed << ',' << method << ',' << qi << ',' << found << '\n';
            }
            Result result{count / seconds, hits / (count * k)};
            if (stats) {
                vlsm::MyIVFStats st;
                for (size_t qi = 0; qi < count; ++qi) search(qi, &st.base);
                result.scans = double(st.base.ndis) / count;
            }
            return result;
        };
        for (double beta : shifts) {
            auto validation = transform(validation_ids, beta), test = transform(test_ids, beta);
            std::vector<float> vd(validation_ids.size() * k);
            std::vector<faiss::idx_t> vgt(vd.size()), tgt(test_ids.size() * k, -1);
            omp_set_num_threads(16); exact.search(validation_ids.size(), validation.data(), k, vd.data(), vgt.data());
            for (const auto& row : read_csv(input / ("groundtruth_shift" + std::to_string(beta) + ".csv")))
                tgt.at(std::stoull(row.at(0)) * k + std::stoull(row.at(1))) = std::stoll(row.at(2));
            for (auto id : tgt) if (id < 0 || id >= faiss::idx_t(nb)) throw std::runtime_error("Invalid test ground truth");
            omp_set_num_threads(1);
            for (unsigned seed : seeds) {
                const auto& matched = tables.at({beta, seed, beta == 0 ? "query0_lambda" : "matched_lambda"});
                const auto& original_table = tables.at({0, seed, "base_lambda"});
                struct Candidate { size_t probe; float margin; Result result; };
                std::vector<Candidate> candidates;
                for (size_t probe : {50, 100, 200}) for (float margin : {0.f, 0.02f, 0.04f, 0.08f})
                    if (probe <= clip->nlist)
                    candidates.push_back({probe, margin, {0, 0}});
                std::mt19937 candidate_rng(seed); std::shuffle(candidates.begin(), candidates.end(), candidate_rng);
                Candidate best{0, 0, {0, 0}};
                auto evaluate = [&](Candidate& candidate) {
                    clip->nprobe = candidate.probe; matched.apply(*clip, candidate.margin);
                    const auto cached = validation_cache.find({beta, seed, candidate.probe, candidate.margin});
                    candidate.result = cached == validation_cache.end()
                        ? measure(validation, vgt, false, beta, seed, "", false) : cached->second;
                    const auto raw = candidate.result; const float raw_margin = candidate.margin;
                    const bool feasible = raw.recall >= validation_target;
                    if (feasible) {
                        candidate.margin = std::min(1.f, raw_margin + lambda_guard);
                        if (lambda_guard > 0) {
                            matched.apply(*clip, candidate.margin);
                            candidate.result = measure(validation, vgt, false, beta, seed, "", false);
                        }
                    }
                    grid << dataset << ',' << beta << ',' << seed << ',' << candidate.probe << ',' << raw_margin << ','
                         << (feasible ? std::to_string(candidate.margin) : "") << ',' << validation_ids.size() << ','
                         << raw.qps << ',' << raw.recall << ',' << (feasible ? std::to_string(candidate.result.qps) : "") << ','
                         << (feasible ? std::to_string(candidate.result.recall) : "") << ',' << feasible << '\n';
                    grid.flush();
                    if (feasible && candidate.result.recall >= validation_target && candidate.result.qps > best.result.qps) best = candidate;
                };
                for (auto& candidate : candidates) evaluate(candidate);
                // Lambda=1 gives the conservative geometric bound if the small margin grid is insufficient.
                if (!best.probe) for (size_t probe = std::min(size_t(200), clip->nlist); probe <= clip->nlist; probe = std::min(clip->nlist, probe * 2)) {
                    Candidate fallback{probe, 1.f, {0, 0}}; evaluate(fallback);
                    if (best.probe || probe == clip->nlist) break;
                }
                if (!best.probe) throw std::runtime_error("Validation target could not be reached");
                selected << dataset << ',' << beta << ',' << seed << ',' << best.probe << ',' << best.margin << ','
                         << best.result.qps << ',' << best.result.recall << ',' << validation_target << ',' << target << '\n';
                selected.flush();
                for (int repeat = 1; repeat <= 3; ++repeat) {
                    std::array<int, 2> order{0, 1}; std::mt19937 method_rng(seed + repeat); std::shuffle(order.begin(), order.end(), method_rng);
                    for (int method : order) {
                        const std::string name = method ? "tuned_lambda" : "base_lambda";
                        clip->nprobe = method ? best.probe : std::min(size_t(100), clip->nlist);
                        const float margin = method ? best.margin : 0;
                        (method ? matched : original_table).apply(*clip, margin);
                        const auto result = measure(test, tgt, repeat == 1, beta, seed, name, repeat == 1);
                        results << dataset << ',' << beta << ',' << seed << ',' << name << ',' << clip->nprobe << ',' << margin << ',' << k << ','
                                << test_ids.size() << ',' << repeat << ',' << result.qps << ',' << result.recall << ','
                                << (repeat == 1 ? std::to_string(result.scans) : "") << ',' << (result.recall >= target) << '\n';
                        results.flush(); perquery.flush();
                        std::cout << dataset << " shift=" << beta << " seed=" << seed << ' ' << name
                                  << " nprobe=" << clip->nprobe << " margin=" << margin << " QPS=" << result.qps
                                  << " Recall=" << result.recall << std::endl;
                    }
                }
            }
        }
        if (!results || !grid || !selected || !perquery) throw std::runtime_error("Failed to write tuning results");
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
