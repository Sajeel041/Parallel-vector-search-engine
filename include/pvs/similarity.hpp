#ifndef PVS_SIMILARITY_HPP
#define PVS_SIMILARITY_HPP

#include "pvs/vector.hpp"

namespace pvs {

double dot_product(const Vector& a, const Vector& b);

double magnitude(const Vector& v);

double cosine_similarity(const Vector& a, const Vector& b);

} // namespace pvs

#endif // PVS_SIMILARITY_HPP