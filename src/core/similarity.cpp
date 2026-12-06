#include "pvs/similarity.hpp"

#include <cmath>
#include <stdexcept>

namespace pvs {

double dot_product(const Vector& a, const Vector& b)
{
    if (a.size() != b.size())
    {
        throw std::invalid_argument(
            "Vectors must have the same dimensions"
        );
    }

    double result = 0.0;

    for (std::size_t i = 0; i < a.size(); ++i)
    {
        result += static_cast<double>(a[i]) * b[i];
    }

    return result;
}


double magnitude(const Vector& v)
{
    double sum = 0.0;

    for (std::size_t i = 0; i < v.size(); ++i)
    {
        sum += static_cast<double>(v[i]) * v[i];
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