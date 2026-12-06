#include "pvs/vector.hpp"
#include "pvs/similarity.hpp"

#include <iostream>
#include <cmath>
#include <cassert>
#include <stdexcept>

int main()
{
    pvs::Vector a({1.0f, 2.0f, 3.0f});
    pvs::Vector b({2.0f, 4.0f, 6.0f});
    pvs::Vector c({-1.0f, -2.0f, -3.0f});
    pvs::Vector d({3.0f, 2.0f, 1.0f});

    constexpr double epsilon = 1e-6;

    // Test dot product
    assert(
        std::abs(pvs::dot_product(a, b) - 28.0)
        < epsilon
    );

    // Test magnitude
    assert(
        std::abs(pvs::magnitude(a) - std::sqrt(14.0))
        < epsilon
    );

    // Test same direction
    assert(
        std::abs(pvs::cosine_similarity(a, b) - 1.0)
        < epsilon
    );

    // Test opposite direction
    assert(
        std::abs(pvs::cosine_similarity(a, c) + 1.0)
        < epsilon
    );

    // Test partially similar vectors
    assert(
        std::abs(
            pvs::cosine_similarity(a, d) - 10.0 / 14.0
        ) < epsilon
    );

    // Test different dimensions
    bool dimension_error = false;

    try
    {
        pvs::Vector short_vector({1.0f, 2.0f});
        pvs::dot_product(a, short_vector);
    }
    catch (const std::invalid_argument&)
    {
        dimension_error = true;
    }

    assert(dimension_error);

    // Test zero vector
    bool zero_error = false;

    try
    {
        pvs::Vector zero({0.0f, 0.0f, 0.0f});
        pvs::cosine_similarity(a, zero);
    }
    catch (const std::invalid_argument&)
    {
        zero_error = true;
    }

    assert(zero_error);

    std::cout << "Dot product: "
              << pvs::dot_product(a, b) << '\n';

    std::cout << "Magnitude of A: "
              << pvs::magnitude(a) << '\n';

    std::cout << "Similarity A and B: "
              << pvs::cosine_similarity(a, b) << '\n';

    std::cout << "Similarity A and C: "
              << pvs::cosine_similarity(a, c) << '\n';

    std::cout << "Similarity A and D: "
              << pvs::cosine_similarity(a, d) << '\n';

    std::cout << "\nAll similarity tests passed!\n";

    return 0;
}