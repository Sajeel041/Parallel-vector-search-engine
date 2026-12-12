
#ifndef PVS_DATASET_HPP
#define PVS_DATASET_HPP

#include "pvs/vector.hpp"

#include <vector>
#include <cstddef>

namespace pvs {

class Dataset {
private:
    struct Entry {
        Vector vector;
        double norm;
    };

    std::vector<Entry> vectors;
    std::size_t dimensions;

public:
    explicit Dataset(std::size_t dimensions);

    void add(const Vector& vector);

    const Vector& get(std::size_t index) const;
    double norm(std::size_t index) const;

    std::size_t size() const;

    std::size_t dimension() const;

    bool empty() const;

    void reserve(std::size_t capacity);

    void clear();
};

} // namespace pvs

#endif // PVS_DATASET_HPP
