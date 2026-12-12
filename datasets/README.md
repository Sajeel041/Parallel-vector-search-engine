# Dataset files

`pvs_search` reads headerless CSV. Write one vector per line and one number per column. Each dataset row must have the same number of columns as the query, and the query CSV must have exactly one row. Row IDs start at zero and follow file order. The search rejects zero vectors when it scores them.

The synthetic generator writes `dataset.csv` and `query.csv` into the directory you give it.

```bash
python3 scripts/generate_dataset.py datasets/generated/demo --rows 1000 --dimensions 16 --seed 42
```

Keep large generated files under `datasets/generated/` to exclude them from Git.
