# Dataset files

`pvs_search` reads headerless CSV. Write one vector per line and one number per column. Each dataset row must have the same number of columns as the query, and the query CSV must have exactly one row. Row IDs start at zero and follow file order. The search rejects zero vectors when it scores them.

The synthetic generator writes `dataset.csv` and `query.csv` into the directory you give it.

```bash
python3 scripts/generate_dataset.py datasets/generated/demo --rows 1000 --dimensions 16 --seed 42
```

Keep large generated files under `datasets/generated/` to exclude them from Git.

## Search documents

The text tool takes a UTF-8 file with one nonempty document per line. Build a saved TF-IDF index once, then search it from any number of command invocations. Each index contains the fitted vocabulary and term weights in `model.json`, a copy of the document text in `documents.txt`, and the document coordinates in `dataset.csv`.

```bash
python3 -m pip install scikit-learn
python3 scripts/search_documents.py build datasets/sample/documents.txt datasets/generated/text-index
python3 scripts/search_documents.py search datasets/generated/text-index --query "thread-local heap per worker"
```

To run a batch, repeat `--query` or pass `--queries path/to/queries.txt` with one query per line. For a parallel search, add `--strategy local --threads 4`. The engine loads the saved vectors once per batch. Use `--engine` to point to a different build, such as `build/Release/pvs_search.exe` for a multi-config build.

Search prints up to `--top-k` matches per query with their score and document text. TF-IDF ranks by weighted term overlap, so a query with no terms in the saved vocabulary reports no matches. IDs are zero-based and follow document order. Build into a new directory when the corpus changes.

The original `scripts/generate_embeddings.py` command produces a standalone dataset CSV and single query CSV. You can also export dense vectors from a separate embedding model to the same CSV format. The C++ CLI accepts `--batch` before the dataset path to read one numeric query per line and returns `query_id,id,score`.

With scikit-learn installed, run `python3 tests/test_text_search.py build/pvs_search` to verify the saved-index workflow against the single-query reference.
