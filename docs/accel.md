# Two-tower inference on the GPU: ONNX, TensorRT and Triton

The Phase 5 two-tower model ([phase5.md](phase5.md)) runs on the CPU in PyTorch. This page
takes the same model to a GPU: one exported graph, TensorRT engines in FP32, FP16 and INT8,
checks that every one of them returns the same movies as PyTorch, and the latency and
throughput of each, all from one run on a free Colab T4
([notebook](../notebooks/accel_colab.ipynb), [record](../results/ml32m/accel/accel.json)).

It uses the validation window only, like the rest of Phase 5; the test window is untouched.

## What is served

`moviematch.accel.graph.RetrievalGraph` is the whole candidate search as one network: a user's
last 50 ratings go in, and the 500 best movies (the size of the Phase 2 candidate union) come
out with their scores.

1. **User tower.** A gather of the 50 rated movies' embeddings, two weighted sums (ratings above
   and below 3 stars), the history length, a two-layer MLP and an L2 normalisation.
   `TwoTower` uses `nn.EmbeddingBag` with per-sample weights, which ONNX exports as a loop;
   the graph does the same arithmetic with a fixed-length gather and a masked sum, and a test
   checks it against `TwoTower` to 1e-5.
2. **Scoring.** One (batch x 64) x (64 x 28,572) matrix product plus a per-movie bias.
3. **TopK 500.** Movies the user already rated are removed afterwards, on the host, as
   `Retriever.recommend` does.

## How each precision is built

TensorRT 11 builds strongly typed networks only (implicit INT8 calibration was removed), so
each layer runs in the type the ONNX graph gives it:

* **FP32 and FP16:** the graph is exported from PyTorch in that precision (`export_onnx`).
* **INT8:** NVIDIA Model Optimizer inserts quantize/dequantize nodes on the three matrix
  products (per-channel weights) after post-training calibration on 1,024 real histories, and
  everything else runs in FP16. Two choices matter here:
  * **Calibration users are not query users.** They are drawn from users with a history at the
    cutoff who are *not* validation queries, so the INT8 scales never see the users they are
    scored on.
  * **Max calibration, not entropy.** Entropy calibration clips the largest activations, and the
    largest scores are exactly the movies a top-K must keep.
  * Model Optimizer skips every product as a matrix-vector product unless calibration shapes are
    given (`calibration_shapes`), because the dynamic batch otherwise reads as 1.

Engines take batches of 1 to 1,024 (one optimisation profile, tuned at 256) and run on their own
CUDA stream: on the default stream TensorRT adds a synchronisation to every call.

## Results on a T4 (validation window)

One run, 2026-12-19, free Colab: Tesla T4 (driver 580.82.07), TensorRT 11.5.0.63, ONNX Runtime
1.30.0, PyTorch 2.14.1+cu130, Model Optimizer 0.49.0. The model was trained on the GPU in 47.5 s
(3 epochs, 3,788,431 examples, 28,572 movie vectors) and scored for the 6,076 validation users
with a history. Full tables: [accel.md](../results/ml32m/accel/accel.md),
[triton.md](../results/ml32m/accel/triton.md).

**The GPU-trained model matches Phase 5.** Through the repo's own CPU path (`TwoTower.recommend`,
rated movies removed before the top 500) it reaches recall@500 0.5047, against 0.5041 for the CPU
run in [phase5.md](phase5.md).

### Accuracy against PyTorch FP32 on the GPU

Overlap is the share of PyTorch FP32's top K that each backend also returns. Recall@100 counts
relevant validation labels in the top 100 unrated movies taken from the graph's top 500.

| Backend | Top-100 overlap | Top-500 overlap | Max score difference | Recall@100 |
|---|---|---|---|---|
| PyTorch FP32 (reference) | 1.0000 | 1.0000 | 0 | 0.2414 |
| PyTorch FP16 | 0.9982 | 0.9992 | 0.017 | 0.2416 |
| ONNX Runtime FP32 (CUDA) | 1.0000 | 1.0000 | 5.7e-6 | 0.2414 |
| TensorRT FP32 | 1.0000 | 1.0000 | 6.7e-6 | 0.2414 |
| TensorRT FP16 | 0.9974 | 0.9989 | 0.023 | 0.2414 |
| TensorRT INT8 | 0.9630 | 0.9772 | 0.42 | 0.2409 |

ONNX Runtime and TensorRT in FP32 return the same lists as PyTorch. FP16 swaps about one movie in
400 at the edge of the top 100 and changes nothing measurable. INT8 swaps about 4 in 100, and
recall@100 drops by 0.0005 (0.2%).

### Latency and throughput of the model alone

p50 of one call, inputs already on the GPU, timed to completion; throughput is users per second at
that p50. The CPU row is PyTorch on the Colab machine's CPU (its core count was not recorded), as a
reference for the current CPU path, not a tuned CPU baseline.

| Batch | PyTorch CPU | PyTorch FP32 | ONNX Runtime FP32 | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
|---|---|---|---|---|---|---|
| 1 | 1.257 ms | 0.877 ms | 0.830 ms | 0.428 ms | 0.298 ms | **0.214 ms** |
| 32 | 10.77 ms | 0.942 ms | 0.942 ms | 0.458 ms | 0.337 ms | **0.253 ms** |
| 128 | | 1.478 ms | 1.481 ms | 1.060 ms | 0.864 ms | **0.623 ms** |
| 1024 | | 6.631 ms | 8.277 ms | 6.837 ms | 5.549 ms | **4.026 ms** |
| Users/s at 1024 | 2,230 (at 512) | 154,415 | 123,710 | 149,766 | 184,530 | **254,359** |

* **One user at a time** (an API request): TensorRT is 2.0x faster than PyTorch on the same GPU
  in FP32, 2.9x in FP16 and 4.1x in INT8.
* **Large batches** (offline scoring): INT8 scores 254,359 users a second, 1.65x PyTorch FP32 and
  1.38x TensorRT FP16. TensorRT FP32 is no faster than PyTorch here, and ONNX Runtime is slower.
* **Against the CPU**: at a batch of 512, INT8 on the T4 is 113x the Colab CPU's PyTorch path.
* **Why lower precision helps even at batch 1 (a reading, not profiled):** with one user, the
  scoring product reads the whole 28,572 x 64 movie matrix to do very little arithmetic, so it is
  limited by memory traffic. That matrix is 7.3 MB in FP32, 3.7 MB in FP16 and 1.8 MB in INT8, and
  each step down cuts latency by about 30%. The engine files shrink the same way (15.1, 7.6 and
  6.0 MB). An Nsight Systems trace would confirm it; this run did not take one.

### Serving through Triton

Colab has no Docker, so the NGC Triton container cannot run there. The benchmark instead serves the
engines with PyTriton, which ships a real Triton server, and puts each model behind Triton's
dynamic batcher as a Python function. Each request is one user; the load comes from 1 to 64
concurrent clients. perf_analyzer was used where it reached a stable measurement (4 of 16
settings); elsewhere a Python gRPC client took the same measurement. Each row says which.

| Model | Requests/s at 1 / 16 / 64 clients | p50 at 1 client | p99 at 64 clients |
|---|---|---|---|
| TensorRT FP16 | 216 / 829 / 923 | 4.42 ms | 111.6 ms |
| TensorRT INT8 | 213 / 852 / 890 | 4.42 ms | 130.7 ms |
| TensorRT FP32 | 212 / 746 / 791 | 4.58 ms | 128.5 ms |
| PyTorch FP32 | 187 / 672 / 868 | 4.98 ms | 129.5 ms |

The model is not what limits this setup. One user takes 0.3 ms in the TensorRT FP16 engine but 4.4
ms through the server, and every model levels off near 800 to 900 requests a second. The rest is
most likely the Python hop between Triton and the model, two copies between CPU and GPU per
batch, and the load generator sharing the machine's CPUs with the server (not profiled).
Throughput still grows 3.5 to 4x from 1 to 16 clients, where Triton's dynamic batcher can group
requests. The native `tensorrt_plan` backend in
[triton/model_repository](../triton/model_repository) removes the Python hop and the copies; it is
the next thing to measure, on a machine that can run the container ([triton/README.md](../triton/README.md)).

## Reproduce

Open [notebooks/accel_colab.ipynb](../notebooks/accel_colab.ipynb) in Colab, choose a T4 and run
all cells (about 20 minutes). Two Colab quirks are handled in it: the GroupLens server omits its
intermediate certificate (`scripts/grouplens_ca_bundle.py` fetches it the way a browser does, and
the MD5 checks still run), and PyTriton's Python stub cannot load Colab's Python 3.13, so the
Triton step runs in a Python 3.12 environment (`scripts/colab_triton_env.sh`).

## Limits

* One run on one shared cloud GPU; numbers will vary a few percent between runs and sessions.
* The latency table times the model alone. Removing rated movies and the rest of the request are
  outside it, and the Triton numbers include a Python serving path, not the native backend.
* Validation window only, like the rest of Phase 5. The served API still uses the CPU pipeline.
