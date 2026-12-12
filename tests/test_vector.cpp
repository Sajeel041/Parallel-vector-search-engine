
#include "pvs/vector.hpp"

#include <cassert>
#include <stdexcept>
#include <vector>

int main()
{
    const pvs::Vector empty;
    assert(empty.empty());
    assert(empty.size() == 0);

    const std::vector<float> values = {0.21f, 0.45f, 0.12f, 0.89f};
    const pvs::Vector embedding(values);
    assert(!embedding.empty());
    assert(embedding.size() == values.size());
    assert(embedding.data() == values);
    assert(embedding[2] == values[2]);

    bool out_of_range = false;
    try
    {
        embedding[values.size()];
    }
    catch (const std::out_of_range&)
    {
        out_of_range = true;
    }
    assert(out_of_range);
}
