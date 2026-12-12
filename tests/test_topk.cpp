#include "pvs/topk.hpp"

#include <cassert>
#include <utility>

int main()
{
    pvs::TopK top(3);
    top.add({5, -1.0});
    top.add({9, 0.5});
    top.add({8, 0.5});
    top.add({3, 0.5});
    top.add({2, 0.5});
    top.add({0, -1.0});
    top.add({6, 1.0});

    const auto results = std::move(top).finish();
    assert(results.size() == 3);
    assert(results[0].id == 6 && results[0].score == 1.0);
    assert(results[1].id == 2 && results[1].score == 0.5);
    assert(results[2].id == 3 && results[2].score == 0.5);

    pvs::TopK oversized(4);
    oversized.add({1, -0.5});
    oversized.add({2, -0.75});
    const auto fewer_results = std::move(oversized).finish();
    assert(fewer_results.size() == 2);
    assert(fewer_results[0].id == 1);
    assert(fewer_results[1].id == 2);

    pvs::TopK zero(0);
    zero.add({0, 1.0});
    assert(std::move(zero).finish().empty());
}
