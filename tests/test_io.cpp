#include "pvs/io.hpp"

#include <cassert>
#include <sstream>
#include <stdexcept>

int main()
{
    std::istringstream query_file("1, -2.5, 3e-2\r\n");
    const auto query = pvs::read_query_csv(query_file);
    assert(query.size() == 3 && query[0] == 1.0f && query[2] == 0.03f);

    std::istringstream batch("1,0,0\n0,1,0");
    const auto first_query = pvs::read_query_row_csv(batch);
    const auto second_query = pvs::read_query_row_csv(batch);
    assert(first_query && (*first_query)[0] == 1.0f);
    assert(second_query && (*second_query)[1] == 1.0f);
    assert(!pvs::read_query_row_csv(batch));

    std::istringstream dataset_file("1,0,0\n0, 0, 1");
    const auto dataset = pvs::read_dataset_csv(dataset_file, query.size());
    assert(dataset.size() == 2 && dataset.get(1)[2] == 1.0f);

    std::istringstream empty("");
    assert(pvs::read_dataset_csv(empty, 3).empty());

    for (const auto invalid : {"1,2", "1,2,3,", "1,2,nan", "1 2,3", "\n"})
    {
        std::istringstream malformed(invalid);
        bool rejected = false;
        try
        {
            pvs::read_dataset_csv(malformed, 3);
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        assert(rejected);
    }

    std::istringstream extra_query("1,2,3\n1,2,3");
    bool rejected = false;
    try
    {
        pvs::read_query_csv(extra_query);
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    assert(rejected);
}
