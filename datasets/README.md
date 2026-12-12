# Dataset files

`pvs_search` reads headerless CSV. Write one vector per line and one number per column. Each dataset row must have the same number of columns as the query, and the query CSV must have exactly one row. Row IDs start at zero and follow file order. The search rejects zero vectors when it scores them.

The synthetic generator writes `dataset.csv` and `query.csv` into the directory you give it.

```bash
python3 scripts/generate_dataset.py datasets/generated/demo --rows 1000 --dimensions 16 --seed 42
```

Keep large generated files under `datasets/generated/` to exclude them from Git.

## Search documents

`scripts/generate_embeddings.py` fits a TF-IDF vocabulary on a UTF-8 document file with one document per line. It embeds the single query line in the same vocabulary and writes the vectors in the same CSV format. Search result ID 0 maps to line 1 of the document file, ID 1 to line 2, and so on.

```bash
python3 -m pip install scikit-learn
python3 scripts/generate_embeddings.py datasets/sample/documents.txt datasets/sample/query.txt datasets/generated/text-demo
./build/pvs_search datasets/generated/text-demo/dataset.csv datasets/generated/text-demo/query.csv 3 local 4
```

TF-IDF ranks by weighted term overlap. You can also export dense vectors from a separate embedding model to the same CSV format.
