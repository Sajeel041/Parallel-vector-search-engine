// TODO: Add serial search tests

#include "pvs/serial_search.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>

int main()
{
    pvs::Dataset dataset(3);

    dataset.add(pvs::Vector({1.0f, 2.0f, 3.0f}));
    dataset.add(pvs::Vector({2.0f, 4.0f, 6.0f}));
    dataset.add(pvs::Vector({3.0f, 2.0f, 1.0f}));
    dataset.add(pvs::Vector({-1.0f, -2.0f, -3.0f}));
    dataset.add(pvs::Vector({1.0f, 0.0f, 0.0f}));

    pvs::Vector query({1.0f, 2.0f, 3.0f});

    constexpr double epsilon = 1e-6;

    // Retrieve Top-3 results
    auto results = pvs::serial_search(
        dataset, query, 3
    );

    assert(results.size() == 3);

    // Test ranking
    assert(results[0].id == 0);
    assert(results[1].id == 1);
    assert(results[2].id == 2);

    // Test similarity scores
    assert(std::abs(results[0].score - 1.0) < epsilon);
    assert(std::abs(results[1].score - 1.0) < epsilon);
    assert(
        std::abs(results[2].score - 10.0 / 14.0)
        < epsilon
    );

    // Print search results
    std::cout << "Top-3 Search Results:\n\n";

    for (std::size_t i = 0; i < results.size(); ++i)
    {
        std::cout << "Rank: " << i + 1
                  << " | Vector ID: " << results[i].id
                  << " | Similarity: " << results[i].score
                  << '\n';
    }

    // Test k greater than dataset size
    auto all_results = pvs::serial_search(
        dataset, query, 100
    );

    assert(all_results.size() == dataset.size());

    // Test k = 0
    auto zero_results = pvs::serial_search(
        dataset, query, 0
    );

    assert(zero_results.empty());

    // Test empty dataset
    pvs::Dataset empty_dataset(3);

    auto empty_results = pvs::serial_search(
        empty_dataset, query, 3
    );

    assert(empty_results.empty());

    // Test invalid query dimensions
    bool dimension_error = false;

    try
    {
        pvs::Vector invalid_query({1.0f, 2.0f});

        pvs::serial_search(
            dataset, invalid_query, 3
        );
    }
    catch (const std::invalid_argument&)
    {
        dimension_error = true;
    }

    assert(dimension_error);

    std::cout << "\nAll serial search tests passed!\n";

    return 0;
}
