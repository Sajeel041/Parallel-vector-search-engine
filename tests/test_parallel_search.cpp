#include "pvs/parallel_search.hpp"
#include "pvs/serial_search.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

template <typename Function>
void expect_invalid_argument(Function call)
{
    try
    {
        call();
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    assert(false && "Expected std::invalid_argument");
}

void compare_results(const std::vector<pvs::SearchResult>& expected,
                     const std::vector<pvs::SearchResult>& actual)
{
    assert(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        assert(actual[i].id == expected[i].id);
        assert(std::abs(actual[i].score - expected[i].score) < 1e-12);
    }
}

} // namespace

int main()
{
    const pvs::Vector query({1.0f, 2.0f, 3.0f});
    const pvs::Vector zero({0.0f, 0.0f, 0.0f});
    pvs::Dataset uneven(3);
    for (int i = 0; i < 1003; ++i)
    {
        uneven.add(pvs::Vector({
            static_cast<float>(i % 7 - 3),
            static_cast<float>(i % 11 - 5),
            1.0f
        }));
    }
    pvs::Dataset tied(3);
    tied.add(query);
    tied.add(query);
    tied.add(query);
    const pvs::Dataset empty(3);
    pvs::Dataset invalid(3);
    invalid.add(query);
    invalid.add(zero);
    pvs::Dataset nonfinite(3);
    nonfinite.add(pvs::Vector({std::numeric_limits<float>::infinity(), 1.0f, 1.0f}));

    for (const auto strategy : {pvs::ParallelStrategy::Shared, pvs::ParallelStrategy::ThreadLocal})
    {
        for (const auto schedule : {pvs::Schedule::Static, pvs::Schedule::Dynamic, pvs::Schedule::Guided})
        {
            for (const int threads : {1, 2, 4, 8})
            {
                const pvs::ParallelOptions options{threads, strategy, schedule};
                int used = 0;
                compare_results(pvs::serial_search(uneven, query, 17),
                                pvs::parallel_search(uneven, query, 17, options, &used));
                assert(used > 0 && used <= threads);
            }

            const pvs::ParallelOptions options{8, strategy, schedule};
            int used = 0;
            const auto best = pvs::parallel_search(tied, query, 2, options, &used);
            assert(best.size() == 2 && best[0].id == 0 && best[1].id == 1);
            assert(used > 0 && used <= 3);
            compare_results(pvs::serial_search(tied, query, 100),
                            pvs::parallel_search(tied, query, 100, options));
            assert(pvs::parallel_search(empty, query, 3, options, &used).empty());
            assert(used == 0);
            assert(pvs::parallel_search(uneven, zero, 0, options).empty());
            expect_invalid_argument([&] {
                pvs::parallel_search(empty, pvs::Vector({1.0f, 2.0f}), 0, options);
            });
            expect_invalid_argument([&] { pvs::parallel_search(tied, zero, 1, options); });
            expect_invalid_argument([&] { pvs::parallel_search(invalid, query, 1, options); });
            expect_invalid_argument([&] { pvs::parallel_search(nonfinite, query, 1, options); });
        }
    }

    expect_invalid_argument([&] { pvs::parallel_search(tied, query, 1, {0}); });
    expect_invalid_argument([&] { pvs::serial_search(invalid, query, 1); });
    expect_invalid_argument([&] { pvs::serial_search(nonfinite, query, 1); });
}
