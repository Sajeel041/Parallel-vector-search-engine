# Dataset files

## Search passages from WikiText-2 Raw

Text search uses the training split of WikiText-2 Raw, a collection sourced from Wikipedia articles. The downloaded article data and prepared text live under `datasets/generated/wikitext2/`. If the index is already present under `embedings/wikitext2/`, you can go straight to the query command below. [Salesforce WikiText dataset and license](https://huggingface.co/datasets/Salesforce/wikitext)

```bash
python3 -m pip install pyarrow scikit-learn
mkdir -p datasets/generated/wikitext2
curl -fL 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet' -o datasets/generated/wikitext2/train.parquet
python3 scripts/prepare_wikitext.py datasets/generated/wikitext2/train.parquet datasets/generated/wikitext2/articles
python3 scripts/search_documents.py build datasets/generated/wikitext2/articles embedings/wikitext2 --chunk-words 180 --overlap-words 30 --max-features 8192
```

The indexer keeps sections separate and packs whole paragraphs when they fit. For an oversized paragraph, it uses sentence boundaries and falls back to word boundaries for an oversized sentence. It can repeat a complete trailing sentence of up to 30 words in the next passage when there is room. The passage text keeps its original wording. TF-IDF also sees the article title and section heading, which help place the passage in context.

`embedings/wikitext2/dataset.csv` stores one vector per passage. The lines of `documents.txt` and the entries in `model.json` under `passages` use the same row order. The metadata includes the source filename, article title, section, and passage number. Run a query to return the actual passage text and its score.

```bash
python3 scripts/search_documents.py search --query "your question here" --strategy local --threads 4
```

The default query index is `embedings/wikitext2/`. Use `--top-k` to change the result count from three, and add `--show-vectors` to print the stored coordinates. Repeat `--query` or pass `--queries path/to/queries.txt` to load the index once for several queries. Use `--engine` to point to a different executable, such as `build/Release/pvs_search.exe` for a multi-config Windows build.

### Benchmark a query

With Matplotlib installed and `pvs_benchmark` built, add `--benchmark` to a text query. Choose K at runtime with `--top-k`.

```bash
python3 -m pip install matplotlib
python3 scripts/search_documents.py search --query "Which spacecraft explored Jupiter?" --top-k 5 --benchmark --threads 4
```

The benchmark uses the same query vectors, saved index, and K for every configuration. It compares serial search, the shared heap, and thread-local heaps with both OpenMP schedules. The dataset loads once and the runner checks each timed ranking against the serial result. The terminal prints that ranking and the full path to the generated chart. Timings cover search and result selection after loading, with five repetitions per configuration by default.

Each completed benchmark gets a numbered folder under `results/generated/`. For example, the sixth run with K = 5 saves `Result 6/Result 6 - Query K5.png`. The sequence advances across different values of K. Each folder also contains `queries.csv` with the text of each timed query, plus `timings.csv` and `summary.csv` with every tested strategy and schedule. The chart compares serial search with the fastest measured OpenMP configuration. Use `--repetitions` or `--results-dir` to change the defaults. With a multi-config Windows build, pass `--benchmark-engine build/benchmarks/Release/pvs_benchmark.exe`.

## Numeric CSV inputs

For C++ integration and experiments, `pvs_search` reads headerless CSV with one vector per row. Each dataset and query row must have the same number of coordinates. IDs start at zero and follow file order. The C++ CLI accepts `--batch` before the dataset path to read multiple numeric queries and returns `query_id,id,score`.

The synthetic generator remains available for controlled experiments. [Synthetic dataset generator](../scripts/generate_dataset.py) · [Benchmark runner](../benchmarks/benchmark_comparison.cpp)

With scikit-learn installed, run `python3 tests/test_text_search.py build/pvs_search` to verify the saved-index workflow with temporary test inputs.
With Matplotlib installed, append `build/benchmarks/pvs_benchmark` to that test command to verify query benchmarking and chart generation at different K values.
