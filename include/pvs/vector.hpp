
#ifndef PVS_VECTOR_HPP
#define PVS_VECTOR_HPP

#include <vector>
#include <cstddef>

namespace pvs {

// Represents a single numerical embedding vector.
class Vector {
private:
    std::vector<float> values;

public:
    // Default constructor
    Vector() = default;

    // Construct a vector from numerical values
    explicit Vector(const std::vector<float>& data);

    // Number of dimensions
    std::size_t size() const;

    // Check whether the vector is empty
    bool empty() const;

    // Access an element (read-only)
    float operator[](std::size_t index) const;

    // Access all underlying values (read-only)
    const std::vector<float>& data() const;
};

} // namespace pvs

#endif // PVS_VECTOR_HPP
