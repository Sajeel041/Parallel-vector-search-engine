#include "pvs/topk.hpp"

#include <algorithm>
#include <utility>

namespace pvs {
namespace {

bool better(const SearchResult& a, const SearchResult& b)
{
    if (a.score == b.score)
    {
        return a.id < b.id;
    }
    return a.score > b.score;
}

} // namespace

TopK::TopK(std::size_t capacity)
    : capacity_(capacity)
{
    heap_.reserve(capacity_);
}

void TopK::add(SearchResult candidate)
{
    if (heap_.size() < capacity_)
    {
        heap_.push_back(candidate);
        std::push_heap(heap_.begin(), heap_.end(), better);
    }
    else if (!heap_.empty() && better(candidate, heap_.front()))
    {
        std::pop_heap(heap_.begin(), heap_.end(), better);
        heap_.back() = candidate;
        std::push_heap(heap_.begin(), heap_.end(), better);
    }
}

void TopK::merge(const TopK& other)
{
    for (const SearchResult& candidate : other.heap_)
    {
        add(candidate);
    }
}

std::vector<SearchResult> TopK::finish() &&
{
    std::sort_heap(heap_.begin(), heap_.end(), better);
    return std::move(heap_);
}

} // namespace pvs
