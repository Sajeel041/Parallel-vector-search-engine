#include "pvs/io.hpp"
#include "pvs/parallel_search.hpp"
#include "pvs/serial_search.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

constexpr auto usage =
    "Usage: pvs_search [--batch] DATASET.csv QUERY.csv K [serial | shared THREADS [static|dynamic|guided]"
    " | local THREADS [static|dynamic|guided]]\n"
    "In batch mode, pass one query per row or use - to read query rows from stdin.\n";

template <typename Integer>
Integer parse_count(std::string_view text, const char* name)
{
    Integer value{};
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
    {
        throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
    }
    return value;
}

std::ifstream open_input(const char* path)
{
    std::ifstream input(path);
    if (!input)
    {
        throw std::runtime_error(std::string("Could not open ") + path);
    }
    return input;
}

} // namespace

int main(int argc, char* argv[])
{
    if (argc == 2 && std::string_view(argv[1]) == "--help")
    {
        std::cout << usage;
        return 0;
    }
    const bool batch = argc > 1 && std::string_view(argv[1]) == "--batch";
    if (batch)
    {
        --argc;
        ++argv;
    }
    if (argc < 4 || argc > 7)
    {
        std::cerr << usage;
        return 2;
    }

    try
    {
        const auto k = parse_count<std::size_t>(argv[3], "K");
        const std::string_view strategy = argc >= 5 ? argv[4] : "serial";
        pvs::ParallelOptions options;
        if (strategy == "serial")
        {
            if (argc > 5)
            {
                throw std::invalid_argument("Serial search takes no thread or scheduling arguments");
            }
        }
        else
        {
            if (strategy != "shared" && strategy != "local")
            {
                throw std::invalid_argument("Strategy must be serial, shared, or local");
            }
            if (argc < 6)
            {
                throw std::invalid_argument("Parallel search requires a thread count");
            }
            options.strategy = strategy == "shared"
                ? pvs::ParallelStrategy::Shared : pvs::ParallelStrategy::ThreadLocal;
            const auto threads = parse_count<unsigned int>(argv[5], "Thread count");
            if (threads == 0 || threads > static_cast<unsigned int>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("Thread count must be a positive int");
            }
            options.threads = static_cast<int>(threads);
            const std::string_view schedule = argc == 7 ? argv[6] : "static";
            if (schedule == "dynamic")
            {
                options.schedule = pvs::Schedule::Dynamic;
            }
            else if (schedule == "guided")
            {
                options.schedule = pvs::Schedule::Guided;
            }
            else if (schedule != "static")
            {
                throw std::invalid_argument("Schedule must be static, dynamic, or guided");
            }
        }

        std::ifstream query_file;
        std::istream* query_stream = &std::cin;
        if (!batch || std::string_view(argv[2]) != "-")
        {
            query_file = open_input(argv[2]);
            query_stream = &query_file;
        }
        auto query = batch
            ? pvs::read_query_row_csv(*query_stream)
            : std::optional<pvs::Vector>(pvs::read_query_csv(*query_stream));
        if (!query)
        {
            throw std::invalid_argument("Query batch must contain at least one row");
        }
        auto dataset_file = open_input(argv[1]);
        const auto dataset = pvs::read_dataset_csv(dataset_file, query->size());

        std::cout << (batch ? "query_id,id,score\n" : "id,score\n")
                  << std::setprecision(std::numeric_limits<double>::max_digits10);
        std::size_t query_id = 0;
        do
        {
            const auto results = strategy == "serial"
                ? pvs::serial_search(dataset, *query, k)
                : pvs::parallel_search(dataset, *query, k, options);
            for (const auto& result : results)
            {
                if (batch)
                {
                    std::cout << query_id << ',';
                }
                std::cout << result.id << ',' << result.score << '\n';
            }
            ++query_id;
        }
        while (batch && (query = pvs::read_query_row_csv(*query_stream)));
    }
    catch (const std::exception& error)
    {
        std::cerr << "pvs_search: " << error.what() << '\n';
        return 1;
    }
}
