#ifndef PVS_TOPK_HPP
#define PVS_TOPK_HPP

#include "pvs/search.hpp"

#include <cstddef>
#include <vector>

namespace pvs {

class TopK {
public:
    explicit TopK(std::size_t capacity);

    // Candidates have finite scores and unique IDs.
    void add(SearchResult candidate);
    // Merge candidates from a disjoint partition.
    void merge(const TopK& other);
    std::vector<SearchResult> finish() &&;

private:
    std::size_t capacity_;
    std::vector<SearchResult> heap_;
};

} // namespace pvs

#endif // PVS_TOPK_HPP
