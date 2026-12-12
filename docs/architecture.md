# Architecture

The CMake project builds the `pvs` C++ library, the `pvs_search` command-line program, and the `pvs_benchmark` executable.

| Layer | Responsibility |
| --- | --- |
| `Vector` and `Dataset` | Store float coordinates and cache each row's norm. The row index is its result ID. |
| CSV input | Reads a single query row and validates that all dataset rows share its dimensions. |
| Cosine scoring | Computes the query norm once and uses it with cached row norms and double-precision dot products. |
| Search strategies | Exhaustively scan the same data serially or with OpenMP. |
| `TopK` | Keeps bounded candidate heaps and returns results in score and ID order. |
| Benchmark and tests | Compare the search strategies, verify rankings, and track search runtime. |

The search API accepts const references, so workers only read the dataset and query during a call. Shared search synchronizes heap updates, while thread-local search writes to per-worker heaps and merges them after the team finishes. See [Exact search algorithms](algorithms.md) for the ranking and scheduling details.
