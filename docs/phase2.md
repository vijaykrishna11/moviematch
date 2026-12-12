# Phase 2: running ALS and the candidate union on the full data

Phase 2 has been run only on the synthetic fixture so far (`make fixture-e2e`); no MovieLens
numbers for ALS or the union exist yet. On the machine that holds the processed data:

```
make tune-als        # 11 ALS fits on the validation window; writes results/ml32m/val/als_tuning.*
# copy the chosen rank, reg_param and alpha into `retrieval.models` in configs/ml32m.yaml
make retrieval       # ALS variants with the full metrics and the low-history simulation
make candidates-all  # union on val (evaluated) and rank (for the Phase 3 ranker)
```

Only `results/` goes into the repo. Candidate Parquet stays under
`$MOVIEMATCH_DATA_DIR/artifacts/candidates/`.

Notes for a 16 GB machine running Spark in WSL 2:

* Each ALS fit runs in the Spark driver (`spark.driver_memory`, 5g in the config) while Python
  holds the training ratings, so close other large programs. If the JVM runs out of memory,
  raise `num_blocks` on the ALS entries (more, smaller blocks) or lower `rank`.
* `eval.max_users` samples query users for quicker iteration; leave it `null` for reported runs.
* Fit and scoring times are written into each result file; report them with the hardware the
  record lists, not as general benchmarks.
