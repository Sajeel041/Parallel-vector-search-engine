# Benchmarking

Build in Release mode and run the benchmark on an idle machine. The executable takes the dataset size, dimensions, K, number of repetitions, and one or more requested thread counts.

```bash
mkdir -p results/generated
export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OMP_PLACES=cores OMP_PROC_BIND=spread
./build/benchmarks/pvs_benchmark 100000 384 10 5 2 4 > results/generated/run-100k.csv
./build/benchmarks/pvs_benchmark 1000000 384 10 5 2 4 > results/generated/run-1m.csv
python3 scripts/plot_results.py results/generated/run-100k.csv results/generated/run-1m.csv \
    --output results/generated/comparison.png > results/generated/summary.csv
```

The plotter requires Matplotlib (`python3 -m pip install matplotlib`). On a multi-config build look for the benchmark under `build/benchmarks/Release/`. The one-million-row input needs about 1.5 GiB for vector data plus object and allocator overhead.

The benchmark generates the dataset and query in memory from seed 42 and warms every strategy once. It runs serial search and both OpenMP strategies with static and dynamic scheduling. The order of the configurations rotates across trials. The same dataset and query are used throughout each run.

Each measurement includes the full search call, including heap allocation, scoring, synchronization, and merging. Data generation, result validation, and CSV output occur outside the timed interval. Each trial checks that the ranked IDs match serial search and the scores differ by at most 1e-12.

The raw CSV records every trial and the requested and actual OpenMP team size. The plotter reports median milliseconds per configuration, speedup as serial median divided by parallel median, and efficiency as speedup divided by actual team size. Record the CPU, logical core count, available memory, OS, compiler, OpenMP version, and any thread settings alongside published results.

## Reference measurements

The reference run used an Intel Core i3-1115G4 with two physical cores and four logical CPUs, Ubuntu 24.04.3 under WSL2, and 3,786 MiB of memory visible to Linux. The C++ build used GCC 13.3.0 and OpenMP 4.5 with CMake's Release settings. The OpenMP environment is shown above. Both the two-thread and four-thread teams used their requested sizes for every trial.

The sweep used 384 dimensions, K of 5, 10, and 20, and five trials per configuration. All 270 timed searches matched the serial ranking and passed the score-tolerance check. [Raw timing files](../results/reference/)

| Rows | Serial median (ms) | Best shared median at 4 threads (ms) | Best thread-local median at 4 threads (ms) | Thread-local speedup | Thread-local efficiency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 46.12 | 16.98, static | 15.01, static | 3.07× | 76.8% |
| 1,000,000 | 419.50 | 158.51, dynamic | 148.55, dynamic | 2.82× | 70.6% |

The table and chart use K = 10.

![Median runtime and relative speedup by strategy, schedule, and thread count](../results/reference/comparison-k10.png)

Thread-local search with four threads had the lowest median time in all six size-and-K combinations. Its advantage over the shared heap is consistent with workers avoiding the shared critical section. At K = 10, increasing the team from two to four threads reduced median runtime and lowered parallel efficiency. The two schedules traded the best median across the tested cases. These observations come from one WSL2 host and one fixed query per workload.

## Benchmark a real passage index

Build the WikiText-2 passage index first. The sample workload includes four questions about articles in that corpus. The exporter converts them to numeric queries using the saved TF-IDF model. [Passage index instructions](../datasets/README.md#search-passages-from-wikitext-2-raw)

```bash
python3 scripts/search_documents.py embed-queries embedings/wikitext2 datasets/sample/wikitext-benchmark-queries.txt embedings/wikitext2/benchmark-queries.csv
mkdir -p results/generated
export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OMP_PLACES=cores OMP_PROC_BIND=spread
./build/benchmarks/pvs_benchmark --csv embedings/wikitext2/dataset.csv embedings/wikitext2/benchmark-queries.csv 3 5 2 4 > results/generated/wikitext2-passages.csv
```

The runner loads the corpus once, warms each strategy for each query, and rotates the strategy order across trials. It checks every top-three ranking against serial search. Timing starts after the vectors are loaded and includes scoring, the OpenMP work and synchronization, and top-K selection. The CSV identifies which numeric query was used in `query_id` and uses `seed=0` for file-based input.

### WikiText-2 results

The training split yielded 15,805 passages from 600 articles and an 8,192-feature vocabulary. The benchmark used four queries, five repetitions per query and configuration, and K = 3. All 180 timed searches matched the serial ranking and score tolerance. The reference build used GCC 13.3.0 and OpenMP 4.5 under Ubuntu on WSL2. The medians below pool the 20 measurements per configuration. [Raw WikiText-2 timings](../results/reference/wikitext2-passages.csv)

| Strategy | Schedule | Threads | Median search time | Speedup |
| --- | --- | ---: | ---: | ---: |
| Serial | — | 1 | 239.31 ms | 1.00× |
| Thread-local | Dynamic | 2 | 109.60 ms | 2.18× |
| Shared heap | Dynamic | 4 | 60.94 ms | 3.93× |
| Thread-local | Static | 4 | 61.59 ms | 3.89× |

The two quickest four-thread configurations were within 1 ms of each other on this workload. The comparison measures search work on already-loaded vectors. The timings exclude downloading the corpus, preparing passages, fitting TF-IDF, and loading the dense CSV. Ranking agreement here verifies that parallel search reproduces serial search. Relevance to each question is a separate measure.
