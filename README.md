# Parallel Vector Search Engine

A vector similarity search engine built in **C++ and OpenMP**. It compares three exact search strategies for retrieving the K closest vectors by cosine similarity.

Exact serial and OpenMP search are available through the C++ library and CSV command-line tool. The benchmark runner records timings and checks every result against serial search.

## Overview

Vector search finds the most relevant items in a dataset by comparing numerical representations (embeddings). As datasets grow, sequential similarity calculations become expensive. This project distributes the workload across CPU threads and evaluates the performance and correctness of different parallel search strategies.

## Features

- Serial exhaustive vector similarity search as a reference implementation.
- Parallel search using OpenMP.
- Cosine similarity and exact top-K retrieval.
- Shared and thread-local top-K result structures.
- Static, dynamic, and guided OpenMP scheduling.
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
| Serial search | One thread searches all vectors. | A simple reference limited to one thread. |
| Shared top-K | Multiple threads compute similarity and update a synchronized result structure. | Lower result-storage overhead with potential lock contention. |
| Thread-local top-K | Each thread maintains its own top-K results, followed by a final merge. | Reduces synchronization at the cost of local storage and a merge. |

All strategies use cosine similarity and break score ties by ascending row ID. The dataset caches vector norms so each query can reuse them. [OpenMP search implementation](src/search/parallel_search.cpp)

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
├── scripts/             # Dataset generation and plotting
├── datasets/            # Input dataset format and generated vectors
├── tests/               # Correctness and boundary tests
├── results/             # Local benchmark reports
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

The reference build uses GCC 13 on Ubuntu under WSL2. With older CTest versions, run `ctest -C Release --output-on-failure` from inside `build`.

### Search the WikiText-2 passages

```bash
python3 scripts/search_documents.py search --query "Which spacecraft explored Jupiter and its moons?" --strategy local --threads 4
```

Search uses the saved index in `embedings/wikitext2/` by default and displays the top three passages and their cosine scores. For a multi-config Windows build, pass `--engine build/Release/pvs_search.exe`. [Index setup and query options](datasets/README.md#search-passages-from-wikitext-2-raw)

Add `--top-k 5 --benchmark --threads 4` to return up to five passages and generate a fresh serial-versus-OpenMP chart for that query. Numbered report folders under `results/generated/` save the query text, chart, and timings together. [Query benchmark options](datasets/README.md#benchmark-a-query)

## WikiText-2 Benchmark Design

| Parameter | Benchmark configuration |
| --- | --- |
| Source corpus | 600 WikiText-2 Raw training articles |
| Input sizes | First 8,000 passage vectors and all 15,805 passage vectors from `embedings/wikitext2/` |
| Vector dimensions | 8,192 TF-IDF features |
| Queries | 4 text queries embedded with the saved vocabulary |
| Worker configurations | Serial baseline and OpenMP teams of 1, 2, and 4 workers |
| Top-K | 3 passages |
| Repetitions | 5 per query and configuration |
| Similarity metric | Cosine similarity |
| Scheduling | Static, dynamic, and guided |

The smaller workload uses the first 8,000 rows of the full index. Both sizes reuse the same saved TF-IDF vocabulary, query vectors, and Release build. Timings include scoring, synchronization, and result merging. Index creation, CSV loading, and correctness checks occur outside the timed interval.

### Performance Metrics

- **Execution time:** Median elapsed search time across repeated runs.
- **Speedup:** `serial median time / parallel median time`.
- **Parallel efficiency:** `speedup / number of threads × 100%`.
- **Scalability:** Performance as input size and thread count increase.
- **Bottleneck analysis:** Synchronization, memory bandwidth, workload distribution, and merge overhead.

### Benchmark Results

Run `python3 scripts/benchmark_wikitext.py` to measure both WikiText-2 input sizes and write the raw timings, median speedups, and comparison charts. [How to run the two-size benchmark](datasets/README.md#benchmark-two-wikitext-input-sizes)

For an individual question, the `search --benchmark` command saves its charts and timings in a numbered folder under `results/generated/`. [How to benchmark a query](datasets/README.md#benchmark-a-query)

## Correctness Testing

The test suite compares both OpenMP strategies with serial search using matching row IDs and a score tolerance of 1e-12. It covers these cases among others.

- Normal datasets and queries.
- Uneven workload partitions.
- Empty datasets and datasets containing fewer than K vectors.
- Duplicate vectors and tied similarity scores.
- Incompatible dimensions, zero K, and zero or non-finite norms.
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
- [x] Benchmark and compare parallel strategies.
- [x] Add a text-to-vector workflow and document search demo.
- [x] Generate performance plots and document findings.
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
