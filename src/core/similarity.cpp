#include "pvs/similarity.hpp"

#include <cmath>
#include <stdexcept>

namespace pvs {

double dot_product(const Vector& a, const Vector& b)
{
    const auto& left = a.data();
    const auto& right = b.data();
    if (left.size() != right.size())
    {
        throw std::invalid_argument(
            "Vectors must have the same dimensions"
        );
    }

    double result = 0.0;

    for (std::size_t i = 0; i < left.size(); ++i)
    {
        result += static_cast<double>(left[i]) * right[i];
    }

    return result;
}


double magnitude(const Vector& v)
{
    double sum = 0.0;

    for (float value : v.data())
    {
        sum += static_cast<double>(value) * value;
    }

    return std::sqrt(sum);
}


double cosine_similarity(const Vector& a, const Vector& b)
{
    double dot = dot_product(a, b);

    double magnitude_a = magnitude(a);
    double magnitude_b = magnitude(b);

    if (magnitude_a == 0.0 || magnitude_b == 0.0)
    {
        throw std::invalid_argument(
            "Cosine similarity is undefined for zero vectors"
        );
    }

    return dot / (magnitude_a * magnitude_b);
}

} // namespace pvs
