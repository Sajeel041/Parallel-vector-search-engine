#include "pvs/serial_search.hpp"
#include "pvs/topk.hpp"
#include "search_detail.hpp"

#include <stdexcept>
#include <cmath>
#include <utility>

namespace pvs {

std::vector<SearchResult> serial_search(
    const Dataset& dataset,
    const Vector& query,
    std::size_t k
)
{
    const auto limit = detail::search_limit(dataset, query, k);
    if (limit == 0)
    {
        return {};
    }

    const detail::CosineQuery scorer(query);
    TopK results(limit);

    // Calculate similarity for every vector
    for (std::size_t i = 0; i < dataset.size(); ++i)
    {
        const double score = scorer.score(dataset, i);

        if (!std::isfinite(score))
        {
            throw std::invalid_argument("Dataset vectors must have finite, nonzero norms");
        }

        results.add({i, score});
    }

    return std::move(results).finish();
}

} // namespace pvs
