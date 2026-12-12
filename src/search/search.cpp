#include "search_detail.hpp"
#include "pvs/similarity.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pvs::detail {

std::size_t search_limit(const Dataset& dataset, const Vector& query, std::size_t k)
{
    if (query.size() != dataset.dimension())
    {
        throw std::invalid_argument("Query dimensions do not match dataset dimensions");
    }
    return std::min(k, dataset.size());
}

CosineQuery::CosineQuery(const Vector& query)
    : query_(query), norm_(magnitude(query))
{
    if (norm_ == 0.0 || !std::isfinite(norm_))
    {
        throw std::invalid_argument("Query must have a finite, nonzero norm");
    }
}

double CosineQuery::score(const Dataset& dataset, std::size_t id) const
{
    const double norm = dataset.norm(id);
    if (norm == 0.0 || !std::isfinite(norm))
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return dot_product(query_, dataset.get(id)) / (norm_ * norm);
}

} // namespace pvs::detail
