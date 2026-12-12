#ifndef PVS_SEARCH_DETAIL_HPP
#define PVS_SEARCH_DETAIL_HPP

#include "pvs/dataset.hpp"

#include <cstddef>

namespace pvs::detail {

std::size_t search_limit(const Dataset& dataset, const Vector& query, std::size_t k);

class CosineQuery {
public:
    explicit CosineQuery(const Vector& query);
    double score(const Dataset& dataset, std::size_t id) const;

private:
    const Vector& query_;
    double norm_;
};

} // namespace pvs::detail

#endif // PVS_SEARCH_DETAIL_HPP
