// TODO: Implement serial vector search

#include "pvs/serial_search.hpp"
#include "pvs/similarity.hpp"

#include <algorithm>
#include <stdexcept>
#include <cmath>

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

    // Ensure k does not exceed dataset size
    k = std::min(k, dataset.size());

    std::vector<SearchResult> results;

    results.reserve(dataset.size());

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

        results.push_back({i, score});
    }

    // Sort results in descending order of similarity
    std::sort(
        results.begin(),
        results.end(),
        [](const SearchResult& a, const SearchResult& b)
        {
            if (a.score == b.score)
            {
                return a.id < b.id;
            }

            return a.score > b.score;
        }
    );

    // Keep only the Top-K results
    results.resize(k);

    return results;
}

} // namespace pvs
