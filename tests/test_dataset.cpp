
#include "pvs/dataset.hpp"
#include "pvs/similarity.hpp"

#include <iostream>
#include <cassert>
#include <stdexcept>

int main()
{
    pvs::Dataset dataset(3);

    dataset.reserve(10);

    // Test initial state
    assert(dataset.empty());
    assert(dataset.size() == 0);
    assert(dataset.dimension() == 3);

    // Insert vectors
    dataset.add(pvs::Vector({1.0f, 2.0f, 3.0f}));
    dataset.add(pvs::Vector({2.0f, 4.0f, 6.0f}));
    dataset.add(pvs::Vector({3.0f, 2.0f, 1.0f}));

    assert(dataset.size() == 3);
    assert(!dataset.empty());

    // Test vector retrieval
    assert(dataset.get(0)[0] == 1.0f);
    assert(dataset.get(1)[2] == 6.0f);
    assert(dataset.get(2)[0] == 3.0f);

    // Print dataset
    std::cout << "Dataset size: "
              << dataset.size() << '\n';

    std::cout << "Dimensions: "
              << dataset.dimension() << '\n';

    for (std::size_t i = 0; i < dataset.size(); ++i)
    {
        const pvs::Vector& vector = dataset.get(i);

        std::cout << "Vector " << i << ": ";

        for (std::size_t j = 0; j < vector.size(); ++j)
        {
            std::cout << vector[j] << " ";
        }

        std::cout << '\n';
    }

    // Test invalid dimensions
    bool dimension_error = false;

    try
    {
        dataset.add(pvs::Vector({1.0f, 2.0f}));
    }
    catch (const std::invalid_argument&)
    {
        dimension_error = true;
    }

    assert(dimension_error);
    assert(dataset.size() == 3);

    // Test invalid index
    bool index_error = false;

    try
    {
        dataset.get(100);
    }
    catch (const std::out_of_range&)
    {
        index_error = true;
    }

    assert(index_error);

    // Compare query against all dataset vectors
    pvs::Vector query({1.0f, 2.0f, 3.0f});

    std::cout << "\nSimilarity scores:\n";

    for (std::size_t i = 0; i < dataset.size(); ++i)
    {
        double score = pvs::cosine_similarity(
            query,
            dataset.get(i)
        );

        std::cout << "Vector " << i
                  << ": " << score << '\n';
    }

    // Test clear
    dataset.clear();

    assert(dataset.empty());
    assert(dataset.size() == 0);

    std::cout << "\nAll dataset tests passed!\n";

    return 0;
}
