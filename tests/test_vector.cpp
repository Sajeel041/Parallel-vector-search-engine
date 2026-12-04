
#include "pvs/vector.hpp"

#include <iostream>
#include <vector>

int main()
{
    // Create an embedding vector
    std::vector<float> values = {0.21f, 0.45f, 0.12f, 0.89f};

    pvs::Vector embedding(values);

    // Test vector properties
    std::cout << "Vector size: " << embedding.size() << '\n';
    std::cout << "Is empty: "
              << (embedding.empty() ? "Yes" : "No") << '\n';

    // Print vector elements
    std::cout << "\nVector elements:\n";

    for (std::size_t i = 0; i < embedding.size(); ++i)
    {
        std::cout << "Dimension " << i
                  << ": " << embedding[i] << '\n';
    }

    // Access underlying storage
    std::cout << "\nMemory addresses:\n";

    for (std::size_t i = 0; i < embedding.size(); ++i)
    {
        std::cout << "Dimension " << i
                  << ": "
                  << static_cast<const void*>(&embedding.data()[i])
                  << '\n';
    }

    return 0;
}
