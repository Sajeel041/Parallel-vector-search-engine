#include "pvs/serial_search.hpp"
#include "pvs/similarity.hpp"
#include "pvs/topk.hpp"

#include <algorithm>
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
    // Validate query dimensions
    if (query.size() != dataset.dimension())
    {
        throw std::invalid_argument(
            "Query dimensions do not match dataset dimensions"
        );
    }

    // Handle empty dataset or zero requested results
    if (dataset.empty() || k == 0)
    {
        return {};
    }

    TopK results(std::min(k, dataset.size()));

    // Calculate similarity for every vector
    for (std::size_t i = 0; i < dataset.size(); ++i)
    {
        double score = cosine_similarity(
            query,
            dataset.get(i)
        );

        if (!std::isfinite(score))
        {
            throw std::invalid_argument(
                "Invalid similarity score"
            );
        }

        results.add({i, score});
    }

    return std::move(results).finish();
}

} // namespace pvs
