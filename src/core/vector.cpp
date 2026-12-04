// TODO: Implement vector operations

#include "pvs/vector.hpp"

#include <utility>

namespace pvs {

// Construct a vector using the supplied values
Vector::Vector(const std::vector<float>& data)
    : values(data)
{
}

// Return the number of dimensions
std::size_t Vector::size() const
{
    return values.size();
}

// Check whether the vector contains any elements
bool Vector::empty() const
{
    return values.empty();
}

// Return the element at the specified index
float Vector::operator[](std::size_t index) const
{
    return values.at(index);
}

// Return the underlying vector data
const std::vector<float>& Vector::data() const
{
    return values;
}

} // namespace pvs
