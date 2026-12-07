// TODO: Define common search interfaces

#ifndef PVS_SEARCH_HPP
#define PVS_SEARCH_HPP

#include <cstddef>

namespace pvs {

struct SearchResult {
    std::size_t id;
    double score;
};

} // namespace pvs

#endif // PVS_SEARCH_HPP

