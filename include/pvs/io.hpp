#ifndef PVS_IO_HPP
#define PVS_IO_HPP

#include "pvs/dataset.hpp"

#include <cstddef>
#include <iosfwd>
#include <optional>

namespace pvs {

// CSV inputs are headerless and contain one vector per line.
Vector read_query_csv(std::istream& input);
std::optional<Vector> read_query_row_csv(std::istream& input);
Dataset read_dataset_csv(std::istream& input, std::size_t dimensions);

} // namespace pvs

#endif // PVS_IO_HPP
