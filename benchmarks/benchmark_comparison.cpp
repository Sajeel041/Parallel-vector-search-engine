#include "pvs/parallel_search.hpp"
#include "pvs/serial_search.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

constexpr unsigned int seed = 42;
constexpr auto usage = "Usage: pvs_benchmark ROWS DIMENSIONS K REPETITIONS THREADS [THREADS ...]\n";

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

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << usage;
        return 0;
    }
    if (argc < 6)
    {
        std::cerr << usage;
        return 2;
    }

    try
    {
        const auto rows = positive_integer<std::size_t>(argv[1], "ROWS");
        const auto dimensions = positive_integer<std::size_t>(argv[2], "DIMENSIONS");
        const auto k = positive_integer<std::size_t>(argv[3], "K");
        const auto repetitions = positive_integer<std::size_t>(argv[4], "REPETITIONS");

        std::vector<SearchCase> cases{{"serial", "none", {}, true}};
        for (int arg = 5; arg < argc; ++arg)
        {
            const int threads = positive_integer<int>(argv[arg], "THREADS");
            for (const auto strategy : {pvs::ParallelStrategy::Shared, pvs::ParallelStrategy::ThreadLocal})
            {
                for (const auto schedule : {pvs::Schedule::Static, pvs::Schedule::Dynamic})
                {
                    cases.push_back({
                        strategy == pvs::ParallelStrategy::Shared ? "shared" : "local",
                        schedule == pvs::Schedule::Static ? "static" : "dynamic",
                        {threads, strategy, schedule},
                        false
                    });
                }
            }
        }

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
        const auto query = generate_vector();

        const auto expected = pvs::serial_search(dataset, query, k);
        for (std::size_t index = 1; index < cases.size(); ++index)
        {
            verify(expected, pvs::parallel_search(dataset, query, k, cases[index].options));
        }

        std::cout << "rows,dimensions,k,seed,strategy,schedule,threads_requested,threads_used,trial,elapsed_ms\n"
                  << std::fixed << std::setprecision(6);
        for (std::size_t trial = 0; trial < repetitions; ++trial)
        {
            for (std::size_t offset = 0; offset < cases.size(); ++offset)
            {
                const auto& config = cases[(trial + offset) % cases.size()];
                int used = 1;
                const auto start = std::chrono::steady_clock::now();
                const auto actual = config.serial
                    ? pvs::serial_search(dataset, query, k)
                    : pvs::parallel_search(dataset, query, k, config.options, &used);
                const auto end = std::chrono::steady_clock::now();
                verify(expected, actual);

                const auto elapsed = std::chrono::duration<double, std::milli>(end - start).count();
                std::cout << rows << ',' << dimensions << ',' << k << ',' << seed << ','
                          << config.strategy << ',' << config.schedule << ','
                          << config.options.threads << ',' << used << ','
                          << trial + 1 << ',' << elapsed << '\n';
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "pvs_benchmark: " << error.what() << '\n';
        return 1;
    }
}
