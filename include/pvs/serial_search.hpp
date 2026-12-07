// TODO: Declare serial search interface

#ifndef PVS_SERIAL_SEARCH_HPP
#define PVS_SERIAL_SEARCH_HPP

#include "pvs/vector.hpp"
#include "pvs/dataset.hpp"
#include "pvs/search.hpp"

#include <vector>
#include <cstddef>

namespace pvs {

std::vector<SearchResult> serial_search(
    const Dataset& dataset,
    const Vector& query,
    std::size_t k
);

} // namespace pvs

#endif // PVS_SERIAL_SEARCH_HPP
