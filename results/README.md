# Results

Generated metrics only: JSON run records and Markdown tables written by the pipeline
commands. Never raw or processed MovieLens data.

`ml32m/` holds the MovieLens 32M results:

| Folder | Contents |
|---|---|
| `data/` | validation report, rating bursts, monthly counts, split dates and sizes |
| `rank/` | candidate union on the ranker's training window, ranker training record |
| `val/` | validation window: baselines, ALS tuning, retrieval, candidate union, ranking |
| `test/` | test window, run once with `--final`: baselines, retrieval, candidate union, ranking |
| `serving/` | the app's lists against the offline pipeline's, and API load tests |
| `accel/` | Phase 7 GPU run on a T4: accuracy and latency of PyTorch, ONNX Runtime and TensorRT FP32/FP16/INT8 (`accel`), and Triton serving (`triton`); see [docs/accel.md](../docs/accel.md) |

`val/` also holds the Phase 5 experiments (`diversity`, `stretch_tuning`, `stretch_retrieval`,
`signals`, `ann_benchmark`), described in [docs/phase5.md](../docs/phase5.md), and, once it is
run, the Phase 6 simulated A/B test (`experiment`), described in
[docs/experiment.md](../docs/experiment.md).

Start with [`ml32m/test/ranking.md`](ml32m/test/ranking.md) for the final comparison. Validation
numbers for tuned models are optimistic, because their settings were chosen there.

Each JSON file records the git commit and config hash that produced it. The `val/` and `rank/`
retrieval and candidate records name a commit ending in `-dirty`: they were run with changes that
were committed afterwards. All four test records come from the clean commit `1f3d6d4`.
The `serving/` records were also made just before the serving code was committed.

Results from `configs/fixture.yaml` go to
`$MOVIEMATCH_DATA_DIR/results/fixture`, not here, because they describe synthetic data.
