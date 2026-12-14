#ifndef PVS_PARALLEL_SEARCH_HPP
#define PVS_PARALLEL_SEARCH_HPP

#include "pvs/dataset.hpp"
#include "pvs/search.hpp"

#include <cstddef>
#include <vector>

namespace pvs {

enum class ParallelStrategy { Shared, ThreadLocal };
enum class Schedule { Static, Dynamic, Guided };

struct ParallelOptions {
    int threads = 1;
    ParallelStrategy strategy = ParallelStrategy::ThreadLocal;
    Schedule schedule = Schedule::Static;
};

// Returns results in the same order as serial_search. When supplied, threads_used
// receives the actual OpenMP team size, or zero when there is no scan.
std::vector<SearchResult> parallel_search(
    const Dataset& dataset,
    const Vector& query,
    std::size_t k,
    ParallelOptions options,
    int* threads_used = nullptr
);

} // namespace pvs

#endif // PVS_PARALLEL_SEARCH_HPP
