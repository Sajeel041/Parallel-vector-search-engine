#include "pvs/parallel_search.hpp"
#include "pvs/topk.hpp"
#include "search_detail.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace pvs {

std::vector<SearchResult> parallel_search(
    const Dataset& dataset,
    const Vector& query,
    std::size_t k,
    ParallelOptions options,
    int* threads_used
)
{
    if (options.threads <= 0)
    {
        throw std::invalid_argument("Thread count must be positive");
    }

    const auto limit = detail::search_limit(dataset, query, k);
    if (limit == 0)
    {
        if (threads_used)
        {
            *threads_used = 0;
        }
        return {};
    }

    const detail::CosineQuery scorer(query);
    const bool shared = options.strategy == ParallelStrategy::Shared;
    const auto rows = static_cast<std::ptrdiff_t>(dataset.size());
    const int workers = static_cast<int>(
        std::min(dataset.size(), static_cast<std::size_t>(options.threads))
    );

    // Allocate before entering OpenMP so allocation errors propagate to the caller.
    TopK results(limit);
    std::vector<TopK> local_results;
    if (!shared)
    {
        local_results.reserve(workers);
        for (int worker = 0; worker < workers; ++worker)
        {
            local_results.emplace_back(limit);
        }
    }

    int actual_threads = 0;
    int invalid_score = 0;
    #pragma omp parallel num_threads(workers) reduction(|:invalid_score)
    {
        #pragma omp master
        {
            actual_threads = omp_get_num_threads();
        }

        TopK& heap = shared ? results : local_results[omp_get_thread_num()];
        const auto visit = [&](std::ptrdiff_t row) {
            const auto id = static_cast<std::size_t>(row);
            const double score = scorer.score(dataset, id);
            if (!std::isfinite(score))
            {
                invalid_score = 1;
                return;
            }

            if (shared)
            {
                #pragma omp critical(pvs_shared_top_k)
                {
                    heap.add({id, score});
                }
            }
            else
            {
                heap.add({id, score});
            }
        };

        if (options.schedule == Schedule::Dynamic)
        {
            #pragma omp for schedule(dynamic, 64) nowait
            for (std::ptrdiff_t row = 0; row < rows; ++row)
            {
                visit(row);
            }
        }
        else if (options.schedule == Schedule::Guided)
        {
            #pragma omp for schedule(guided, 64) nowait
            for (std::ptrdiff_t row = 0; row < rows; ++row)
            {
                visit(row);
            }
        }
        else
        {
            #pragma omp for schedule(static) nowait
            for (std::ptrdiff_t row = 0; row < rows; ++row)
            {
                visit(row);
            }
        }
    }

    if (invalid_score)
    {
        throw std::invalid_argument("Dataset vectors must have finite, nonzero norms");
    }

    for (const auto& local : local_results)
    {
        results.merge(local);
    }
    if (threads_used)
    {
        *threads_used = actual_threads;
    }
    return std::move(results).finish();
}

} // namespace pvs
