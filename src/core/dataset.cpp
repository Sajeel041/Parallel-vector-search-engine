
#include "pvs/dataset.hpp"
#include "pvs/similarity.hpp"

#include <stdexcept>

namespace pvs {

Dataset::Dataset(std::size_t dimensions)
    : dimensions(dimensions)
{
    if (dimensions == 0)
    {
        throw std::invalid_argument(
            "Dataset dimensions must be greater than zero"
        );
    }
}


void Dataset::add(const Vector& vector)
{
    if (vector.size() != dimensions)
    {
        throw std::invalid_argument(
            "Vector dimensions do not match dataset dimensions"
        );
    }

    vectors.push_back({vector, magnitude(vector)});
}


const Vector& Dataset::get(std::size_t index) const
{
    return vectors.at(index).vector;
}

double Dataset::norm(std::size_t index) const
{
    return vectors.at(index).norm;
}


std::size_t Dataset::size() const
{
    return vectors.size();
}


std::size_t Dataset::dimension() const
{
    return dimensions;
}


bool Dataset::empty() const
{
    return vectors.empty();
}


void Dataset::reserve(std::size_t capacity)
{
    vectors.reserve(capacity);
}


void Dataset::clear()
{
    vectors.clear();
}

} // namespace pvs
