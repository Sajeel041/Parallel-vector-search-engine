# Benchmarking

Build in Release mode and run the benchmark on an idle machine. The executable takes the dataset size, dimensions, K, number of repetitions, and one or more requested thread counts.

```bash
OMP_DYNAMIC=FALSE ./build/benchmarks/pvs_benchmark 100000 384 10 5 2 4 > results/run-100k.csv
OMP_DYNAMIC=FALSE ./build/benchmarks/pvs_benchmark 1000000 384 10 5 2 4 > results/run-1m.csv
python3 scripts/plot_results.py results/run-100k.csv results/run-1m.csv --output results/comparison.png > results/summary.csv
```

The plotter requires Matplotlib (`python3 -m pip install matplotlib`). On a multi-config build look for the benchmark under `build/benchmarks/Release/`. The one-million-row input needs about 1.5 GiB for vector data plus object and allocator overhead.

The benchmark generates the dataset and query in memory from seed 42 and warms every strategy once. It runs serial search and both OpenMP strategies with static and dynamic scheduling. The order of the configurations rotates across trials. The same dataset and query are used throughout each run.

Each measurement includes the full search call, including heap allocation, scoring, synchronization, and merging. Data generation, result validation, and CSV output occur outside the timed interval. Each trial checks that the ranked IDs match serial search and the scores differ by at most 1e-12.

The raw CSV records every trial and the requested and actual OpenMP team size. The plotter reports median milliseconds per configuration, speedup as serial median divided by parallel median, and efficiency as speedup divided by actual team size. Record the CPU, logical core count, available memory, OS, compiler, OpenMP version, and any thread settings alongside published results.
