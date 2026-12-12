# Exact search algorithms

Every search scores all dataset rows by cosine similarity. The dataset caches each row's norm at insertion, and the search computes the query norm once. The dot product and cosine score use double precision. Results are sorted by descending score, then ascending zero-based row ID for equal scores.

- **Serial.** One worker scans the dataset using a bounded heap. The heap root is the least desirable retained result, so a candidate that cannot improve the heap is discarded immediately.
- **Shared OpenMP.** Workers compute scores in parallel and update one bounded heap inside a critical section. This uses O(K) result storage.
- **Thread-local OpenMP.** Each worker retains its own K best candidates, and the caller merges those heaps. A result dropped from a local heap already has at least K better candidates in that partition, so it cannot belong in the global top K. This uses O(TK) result storage for T workers.

Scoring takes O(ND) for N rows of D dimensions. Heap updates cost at most O(log K) per row. Thread-local search can additionally merge up to TK candidates.

Static scheduling divides rows into fixed partitions. Dynamic scheduling hands out chunks of 64 rows as workers become available. The search requests at most one worker per row and reports the actual team size when requested.

The query must have the dataset dimension. An empty dataset or zero K returns an empty result after dimension validation. Searches with a nonempty scan reject zero or non-finite norms. K above the dataset size returns all rows.
