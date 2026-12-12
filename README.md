# Parallel Vector Search Engine

A high-performance vector similarity search engine being developed from scratch using **C++ and OpenMP**. The project explores how parallel processing accelerates exact vector retrieval for semantic search, vector databases, and Retrieval-Augmented Generation (RAG).

> **Project status:** Exact serial and OpenMP search are available through the C++ library and CSV command-line tool. The benchmark runner records timings and checks every result against serial search.

## Overview

Vector search finds the most relevant items in a dataset by comparing numerical representations (embeddings). As datasets grow, sequential similarity calculations become expensive. This project distributes the workload across CPU threads and evaluates the performance and correctness of different parallel search strategies.

## Features

- Serial exhaustive vector similarity search as a reference implementation.
- Parallel search using OpenMP.
- Cosine similarity and exact top-K retrieval.
- Shared and thread-local top-K result structures.
- Static and dynamic workload scheduling.
- Seeded synthetic vectors and TF-IDF document search.
- Correctness testing, performance benchmarking, and scalability analysis.

## Architecture

```mermaid
flowchart TD
    A[Documents or synthetic vectors] --> B[Embedding preparation]
    B --> C[Vector storage]
    Q[Query vector] --> D[Search engine]
    C --> D
    D --> E[Serial search]
    D --> F[Parallel shared top-K]
    D --> G[Parallel thread-local top-K]
    G --> H[Merge local results]
    E --> I[Final top-K results]
    F --> I
    H --> I
    I --> J[Correctness and performance evaluation]
```

## Implementation Strategies

| Strategy | Description | Design trade-off |
| --- | --- | --- |
| Serial search | One thread searches all vectors. | Simple reference; limited parallelism. |
| Shared top-K | Multiple threads compute similarity and update a synchronized result structure. | Lower result-storage overhead; potential lock contention. |
| Thread-local top-K | Each thread maintains its own top-K results, followed by a final merge. | Reduced synchronization; additional local storage and merge cost. |

All strategies use cosine similarity and break score ties by ascending row ID. The dataset caches vector norms so each query can reuse them. See [the search algorithms](docs/algorithms.md) for the scheduling, memory, and input rules.

## Tech Stack

| Technology | Purpose |
| --- | --- |
| C++17 | Core search engine and data structures |
| OpenMP | Shared-memory parallel processing |
| CMake | Build configuration |
| Python | Dataset preparation and visualization |
| scikit-learn | Optional TF-IDF text vectorization |
| Matplotlib | Benchmark plots |

## Repository Structure

```text
.
├── src/                 # Serial and parallel search implementations
├── include/             # C++ headers
├── benchmarks/          # Timed comparison of all search strategies
├── docs/                # Architecture, algorithms, and benchmark methodology
├── scripts/             # Dataset generation and plotting
├── datasets/            # Input dataset format and generated vectors
├── tests/               # Correctness and boundary tests
├── results/             # Benchmark outputs and plots
├── CMakeLists.txt
├── README.md
└── .gitignore
```

## Getting Started

### Prerequisites

- A C++17 compiler with OpenMP support (e.g., GCC/G++).
- CMake.
- Python 3 for optional dataset preparation and plotting.

### Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

This builds the C++ library and runs its core and search tests. CMake 3.16 users can run `ctest -C Release --output-on-failure` from inside `build`.

### Run a search

```bash
python3 scripts/generate_dataset.py datasets/generated/demo --rows 1000 --dimensions 16
./build/pvs_search datasets/generated/demo/dataset.csv datasets/generated/demo/query.csv 5
./build/pvs_search datasets/generated/demo/dataset.csv datasets/generated/demo/query.csv 5 local 4 dynamic
```

The program prints `id,score` rows in ranked order. Use `shared` for the shared heap, `local` for thread-local heaps, and `serial` for the default baseline. Multi-config Windows builds put the executable under `build/Release/`. See [Dataset files](datasets/README.md) for the input format.

The same CLI can search text converted to TF-IDF vectors. The text demo includes a document file and a query. [Text search demo](datasets/README.md#search-documents)

## Experimental Design

| Parameter | Planned configuration |
| --- | --- |
| Dataset sizes | 100,000 and 1,000,000 vectors |
| Vector dimensions | 384 |
| Worker configurations | 2, 4, and 8 threads, subject to hardware support |
| Top-K | 5, 10, and 20 |
| Repetitions | 5 per configuration |
| Similarity metric | Cosine similarity |
| Scheduling | Static and dynamic |

Dataset sizes may be adjusted according to available memory. Each serial and parallel configuration will be run at least three times, with the median runtime reported. Timing will include required synchronization and result merging; dataset loading and embedding generation will be reported separately from search execution. All approaches will use equivalent inputs and compiler optimization settings.

### Performance Metrics

- **Execution time:** Median elapsed search time across repeated runs.
- **Speedup:** `serial median time / parallel median time`.
- **Parallel efficiency:** `speedup / number of threads × 100%`.
- **Scalability:** Performance as input size and thread count increase.
- **Bottleneck analysis:** Synchronization, memory bandwidth, workload distribution, and merge overhead.

### Benchmark Results

See [Benchmarking](docs/benchmarking.md) for the commands, timing method, and CSV and plot formats.

## Correctness Testing

The parallel implementations will be validated against the serial reference using matching document IDs and similarity scores within a documented floating-point tolerance.

Planned test cases include:

- Normal datasets and queries.
- Uneven workload partitions (e.g., 100,003 vectors).
- Empty datasets and datasets containing fewer than K vectors.
- Duplicate vectors and tied similarity scores.
- Invalid dimensions, invalid K values, and zero-norm vectors (with explicit handling).
- More worker threads than available vectors.

## Applications

- Semantic document search.
- Retrieval-Augmented Generation (RAG).
- Vector database fundamentals.
- Recommendation and similarity retrieval systems.
- News article retrieval and AI-powered information retrieval.

## Development Roadmap

- [x] Implement vector storage and cosine similarity.
- [x] Implement serial top-K search.
- [x] Implement shared top-K OpenMP search.
- [x] Implement thread-local top-K OpenMP search.
- [x] Add automated correctness tests.
- [ ] Benchmark and compare parallel strategies.
- [x] Add a text-to-vector workflow and document search demo.
- [ ] Generate performance plots and document findings.
- [ ] Build an optional demonstration dashboard.

## Academic Context

This project is being developed for the **Parallel Processing Programming** course at GIK Institute. The focus is on implementing meaningful parallel computation, evaluating design trade-offs, validating correctness, and measuring real performance.

The final submission will include serial and parallel source code, build and run instructions, correctness tests, measured timings, hardware details, member contributions, reused-material credits, and a short report. Performance comparisons will be written by the project team based on their own experimental observations.

## References and Credits

- [OpenMP](https://www.openmp.org/)
- [CMake](https://cmake.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Matplotlib](https://matplotlib.org/)

Additional dataset, library, and reused-material credits will be added as the project develops.
