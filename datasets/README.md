# Dataset files

`pvs_search` reads headerless CSV. Write one vector per line and one number per column. Each dataset row must have the same number of columns as the query, and the query CSV must have exactly one row. Row IDs start at zero and follow file order. The search rejects zero vectors when it scores them.

The synthetic generator writes `dataset.csv` and `query.csv` into the directory you give it.

```bash
python3 scripts/generate_dataset.py datasets/generated/demo --rows 1000 --dimensions 16 --seed 42
```

Keep large generated files under `datasets/generated/` to exclude them from Git.

## Search documents

The text tool takes a UTF-8 file with one nonempty document per line or a directory with one UTF-8 `.txt` file per document. In directory mode, it reads files in filename order and retains the filenames as result labels. Build a saved TF-IDF index once, then search it from any number of command invocations. Each index contains the fitted vocabulary and term weights in `model.json`, a copy of the document text in `documents.txt`, and the document coordinates in `dataset.csv`.

```bash
python3 -m pip install scikit-learn
python3 scripts/search_documents.py build datasets/sample/documents.txt datasets/generated/text-index
python3 scripts/search_documents.py search datasets/generated/text-index --query "thread-local heap per worker"
```

To run a batch, repeat `--query` or pass `--queries path/to/queries.txt` with one query per line. For a parallel search, add `--strategy local --threads 4`. The engine loads the saved vectors once per batch. Use `--engine` to point to a different build, such as `build/Release/pvs_search.exe` for a multi-config build.

Search prints up to `--top-k` matches per query with their score and document text. TF-IDF ranks by weighted term overlap, so a query with no terms in the saved vocabulary reports no matches. IDs are zero-based and follow document order. Build into a new directory when the corpus changes.

The original `scripts/generate_embeddings.py` command produces a standalone dataset CSV and single query CSV. You can also export dense vectors from a separate embedding model to the same CSV format. The C++ CLI accepts `--batch` before the dataset path to read one numeric query per line and returns `query_id,id,score`.

With scikit-learn installed, run `python3 tests/test_text_search.py build/pvs_search` to verify the saved-index workflow against the single-query reference.

## Search real documents from Project Gutenberg

The demo uses five historical documents from Project Gutenberg. The preparation script keeps the downloaded originals and extracts the document bodies into separate files.

| Vector row ID | Source |
| ---: | --- |
| 0 | [Declaration of Independence](https://www.gutenberg.org/ebooks/1) |
| 1 | [United States Bill of Rights](https://www.gutenberg.org/ebooks/2) |
| 2 | [Gettysburg Address](https://www.gutenberg.org/ebooks/4) |
| 3 | [United States Constitution](https://www.gutenberg.org/ebooks/5) |
| 4 | [Lincoln's Second Inaugural Address](https://www.gutenberg.org/ebooks/8) |

```bash
python3 scripts/prepare_gutenberg_demo.py
python3 scripts/search_documents.py build datasets/generated/gutenberg-documents datasets/generated/gutenberg-index --max-features 4096
python3 scripts/search_documents.py search datasets/generated/gutenberg-index \
  --query "freedom of speech and the right of the people to assemble" \
  --strategy local --threads 4 --top-k 3 --show-vectors
```

Change `--query` at runtime to search the same index again. The Python tool creates a query vector using the saved vocabulary and weights. The C++ engine scores the corpus by cosine similarity and keeps the top three using its bounded heap. With `--show-vectors`, the tool reads the returned row IDs from `dataset.csv` and prints their stored coordinates, including any zero-score entries that rank in the top three. A query with zero vocabulary overlap has no cosine score and reports no matches.

`datasets/generated/gutenberg-index/dataset.csv` contains one vector per line. ID `0` is line one. In `model.json`, the `vocabulary` maps each term to its zero-based coordinate.

## Search passages from WikiText-2 Raw

This demo uses the training split of WikiText-2 Raw, a collection sourced from Wikipedia articles. Original article text and derived artifacts are generated locally. The chunked text retains article titles and section labels. The dataset card records the upstream attribution and license. [Salesforce WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext)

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
python3 scripts/search_documents.py search embedings/wikitext2 --query "your question here" --strategy local --threads 4 --top-k 3
```

Add `--show-vectors` to print the stored coordinates for those results. For an existing dataset or application, omit `--chunk-words` when you want one vector per document.
