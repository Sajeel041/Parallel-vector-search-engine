#include "pvs/io.hpp"

#include <cmath>
#include <istream>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pvs {
namespace {

std::vector<float> parse_row(const std::string& line, const std::string& location)
{
    std::istringstream row(line);
    row.imbue(std::locale::classic());
    std::vector<float> values;
    for (;;)
    {
        float value;
        if (!(row >> value) || !std::isfinite(value))
        {
            throw std::runtime_error(location + " must contain comma-separated finite numbers");
        }
        values.push_back(value);
        row >> std::ws;
        if (row.eof())
        {
            return values;
        }
        if (row.get() != ',')
        {
            throw std::runtime_error(location + " must contain comma-separated finite numbers");
        }
    }
}

} // namespace

std::optional<Vector> read_query_row_csv(std::istream& input)
{
    std::string line;
    if (std::getline(input, line))
    {
        return Vector(parse_row(line, "Query row"));
    }
    if (input.eof() && !input.bad())
    {
        return std::nullopt;
    }
    throw std::runtime_error("Could not read the query row");
}

Vector read_query_csv(std::istream& input)
{
    auto query = read_query_row_csv(input);
    if (!query)
    {
        throw std::runtime_error("Could not read the query row");
    }
    std::string line;
    if (std::getline(input, line) || !input.eof() || input.bad())
    {
        throw std::runtime_error("Query CSV must contain exactly one row");
    }
    return std::move(*query);
}

Dataset read_dataset_csv(std::istream& input, std::size_t dimensions)
{
    Dataset dataset(dimensions);
    std::string line;
    while (std::getline(input, line))
    {
        const std::string location = "Dataset row " + std::to_string(dataset.size() + 1);
        auto values = parse_row(line, location);
        if (values.size() != dimensions)
        {
            throw std::runtime_error(location + " has a different dimension than the query");
        }
        dataset.add(Vector(values));
    }
    if (!input.eof() || input.bad())
    {
        throw std::runtime_error("Could not read the dataset CSV");
    }
    return dataset;
}

} // namespace pvs
