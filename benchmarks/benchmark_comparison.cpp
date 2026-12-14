#include "pvs/io.hpp"
#include "pvs/parallel_search.hpp"
#include "pvs/serial_search.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

constexpr unsigned int seed = 42;
constexpr auto usage =
    "Usage: pvs_benchmark ROWS DIMENSIONS K REPETITIONS THREADS [THREADS ...]\n"
    "       pvs_benchmark --csv [--rankings OUTPUT.csv] DATASET.csv QUERIES.csv"
    " K REPETITIONS THREADS [THREADS ...]\n";

struct Workload {
    pvs::Dataset dataset;
    std::vector<pvs::Vector> queries;
};

struct SearchCase {
    const char* strategy;
    const char* schedule;
    pvs::ParallelOptions options;
    bool serial;
};

template <typename Integer>
Integer positive_integer(std::string_view text, const char* name)
{
    Integer value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0)
    {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return value;
}

void verify(const std::vector<pvs::SearchResult>& expected,
            const std::vector<pvs::SearchResult>& actual)
{
    if (actual.size() != expected.size())
    {
        throw std::runtime_error("Search returned the wrong number of results");
    }
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        if (actual[i].id != expected[i].id ||
            std::abs(actual[i].score - expected[i].score) > 1e-12)
        {
            throw std::runtime_error("Search disagrees with the serial reference");
        }
    }
}

Workload generate_workload(std::size_t rows, std::size_t dimensions)
{
    std::mt19937 generator(seed);
    std::vector<float> values(dimensions);
    const auto generate_vector = [&]() {
        for (float& value : values)
        {
            value = static_cast<float>(2.0 * generator() / std::mt19937::max() - 1.0);
        }
        return pvs::Vector(values);
    };
    pvs::Dataset dataset(dimensions);
    dataset.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row)
    {
        dataset.add(generate_vector());
    }
    return {std::move(dataset), {generate_vector()}};
}

Workload read_workload(const char* dataset_path, const char* queries_path)
{
    std::ifstream query_file(queries_path);
    std::ifstream dataset_file(dataset_path);
    if (!query_file || !dataset_file)
    {
        throw std::runtime_error("Could not open the dataset or query CSV");
    }

    std::vector<pvs::Vector> queries;
    while (auto query = pvs::read_query_row_csv(query_file))
    {
        if (!queries.empty() && query->size() != queries.front().size())
        {
            throw std::invalid_argument("Benchmark queries must share a dimension");
        }
        queries.push_back(std::move(*query));
    }
    if (queries.empty())
    {
        throw std::invalid_argument("Benchmark requires at least one query");
    }
    auto dataset = pvs::read_dataset_csv(dataset_file, queries.front().size());
    if (dataset.empty())
    {
        throw std::invalid_argument("Benchmark requires at least one dataset row");
    }
    return {std::move(dataset), std::move(queries)};
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << usage;
        return 0;
    }
    const bool from_csv = argc > 1 && std::string_view(argv[1]) == "--csv";
    const char* rankings_path = nullptr;
    if (from_csv)
    {
        --argc;
        ++argv;
        if (argc > 1 && std::string_view(argv[1]) == "--rankings")
        {
            if (argc < 8)
            {
                std::cerr << usage;
                return 2;
            }
            rankings_path = argv[2];
            argc -= 2;
            argv += 2;
        }
    }
    if (argc < 6)
    {
        std::cerr << usage;
        return 2;
    }

    try
    {
        const auto k = positive_integer<std::size_t>(argv[3], "K");
        const auto repetitions = positive_integer<std::size_t>(argv[4], "REPETITIONS");

        constexpr std::pair<pvs::Schedule, const char*> schedules[] = {
            {pvs::Schedule::Static, "static"},
            {pvs::Schedule::Dynamic, "dynamic"},
            {pvs::Schedule::Guided, "guided"}
        };
        std::vector<SearchCase> cases{{"serial", "none", {}, true}};
        for (int arg = 5; arg < argc; ++arg)
        {
            const int threads = positive_integer<int>(argv[arg], "THREADS");
            for (const auto strategy : {pvs::ParallelStrategy::Shared, pvs::ParallelStrategy::ThreadLocal})
            {
                for (const auto& [schedule, name] : schedules)
                {
                    cases.push_back({
                        strategy == pvs::ParallelStrategy::Shared ? "shared" : "local",
                        name,
                        {threads, strategy, schedule},
                        false
                    });
                }
            }
        }

        const auto workload = from_csv
            ? read_workload(argv[1], argv[2])
            : generate_workload(positive_integer<std::size_t>(argv[1], "ROWS"),
                                positive_integer<std::size_t>(argv[2], "DIMENSIONS"));
        const auto& dataset = workload.dataset;

        std::ofstream rankings;
        if (rankings_path)
        {
            rankings.open(rankings_path);
            if (!rankings)
            {
                throw std::runtime_error("Could not open the rankings output");
            }
            rankings << "query_id,id,score\n"
                     << std::setprecision(std::numeric_limits<double>::max_digits10);
        }
        std::cout << "rows,dimensions,k,seed,strategy,schedule,threads_requested,threads_used,trial,elapsed_ms"
                  << (from_csv ? ",query_id\n" : "\n")
                  << std::fixed << std::setprecision(6);
        for (std::size_t query_id = 0; query_id < workload.queries.size(); ++query_id)
        {
            const auto& query = workload.queries[query_id];
            const auto expected = pvs::serial_search(dataset, query, k);
            for (std::size_t index = 1; index < cases.size(); ++index)
            {
                verify(expected, pvs::parallel_search(dataset, query, k, cases[index].options));
            }
            if (rankings_path)
            {
                for (const auto& hit : expected)
                {
                    rankings << query_id << ',' << hit.id << ',' << hit.score << '\n';
                }
            }
            for (std::size_t trial = 0; trial < repetitions; ++trial)
            {
                for (std::size_t offset = 0; offset < cases.size(); ++offset)
                {
                    const auto& config = cases[(query_id + trial + offset) % cases.size()];
                    int used = 1;
                    const auto start = std::chrono::steady_clock::now();
                    const auto actual = config.serial
                        ? pvs::serial_search(dataset, query, k)
                        : pvs::parallel_search(dataset, query, k, config.options, &used);
                    const auto end = std::chrono::steady_clock::now();
                    verify(expected, actual);

                    const auto elapsed = std::chrono::duration<double, std::milli>(end - start).count();
                    std::cout << dataset.size() << ',' << dataset.dimension() << ',' << k << ','
                              << (from_csv ? 0 : seed) << ',' << config.strategy << ',' << config.schedule << ','
                              << config.options.threads << ',' << used << ',' << trial + 1 << ',' << elapsed;
                    if (from_csv)
                    {
                        std::cout << ',' << query_id;
                    }
                    std::cout << '\n';
                }
            }
        }
        if (rankings_path)
        {
            rankings.close();
            if (!rankings)
            {
                throw std::runtime_error("Could not write the rankings output");
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "pvs_benchmark: " << error.what() << '\n';
        return 1;
    }
}
