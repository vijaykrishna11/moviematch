# Two-tower inference on the GPU (validation window)

GPU: Tesla T4, 580.82.07, 15360 MiB, 1590 MHz. TensorRT 11.5.0.63, ONNX Runtime 1.30.0, PyTorch 2.14.1+cu130, ModelOpt 0.49.0.
Data: 32,000,204 ratings, 87,585 movies; 6,076 validation users with a history scored. Training on the GPU took 47.5 s (3,788,431 examples, 28,572 movie vectors).

## Accuracy against PyTorch FP32

Reference CPU path (rated movies removed before the top 500): recall@100 0.2414, recall@500 0.5047.

| Backend | Top-100 overlap | Top-500 overlap | Max score diff | Recall@100 |
|---|---|---|---|---|
| pytorch_fp32 | 1.0000 | 1.0000 | 0.00e+00 | 0.2414 |
| pytorch_fp16 | 0.9982 | 0.9992 | 1.70e-02 | 0.2416 |
| onnxruntime_fp32 | 1.0000 | 1.0000 | 5.72e-06 | 0.2414 |
| tensorrt_fp32 | 1.0000 | 1.0000 | 6.68e-06 | 0.2414 |
| tensorrt_fp16 | 0.9974 | 0.9989 | 2.32e-02 | 0.2414 |
| tensorrt_int8 | 0.9630 | 0.9772 | 4.24e-01 | 0.2409 |

## Latency (p50 ms) and throughput (users/s at p50)

| Batch | pytorch_fp32_cpu | pytorch_fp32 | pytorch_fp16 | onnxruntime_fp32 | tensorrt_fp32 | tensorrt_fp16 | tensorrt_int8 |
|---|---|---|---|---|---|---|---|
| 1 | 1.257 ms / 796 | 0.877 ms / 1,141 | 1.202 ms / 832 | 0.830 ms / 1,204 | 0.428 ms / 2,338 | 0.298 ms / 3,354 | 0.214 ms / 4,667 |
| 8 |  | 0.913 ms / 8,760 | 1.134 ms / 7,054 | 0.919 ms / 8,704 | 0.417 ms / 19,169 | 0.296 ms / 27,061 | 0.219 ms / 36,610 |
| 32 | 10.772 ms / 2,971 | 0.942 ms / 33,983 | 1.155 ms / 27,713 | 0.942 ms / 33,960 | 0.458 ms / 69,809 | 0.337 ms / 94,848 | 0.253 ms / 126,687 |
| 128 |  | 1.478 ms / 86,626 | 1.566 ms / 81,727 | 1.481 ms / 86,426 | 1.060 ms / 120,720 | 0.864 ms / 148,092 | 0.623 ms / 205,475 |
| 512 | 229.570 ms / 2,230 | 3.607 ms / 141,966 | 3.562 ms / 143,742 | 4.457 ms / 114,888 | 3.489 ms / 146,752 | 2.828 ms / 181,017 | 2.026 ms / 252,652 |
| 1024 |  | 6.631 ms / 154,415 | 6.392 ms / 160,211 | 8.277 ms / 123,710 | 6.837 ms / 149,766 | 5.549 ms / 184,530 | 4.026 ms / 254,359 |

Inputs already on the GPU (CPU row: on the CPU); each call is timed to completion with torch.cuda.synchronize, one call at a time, after 10 warm-up calls. Outputs are the top 500 scores and ids; rated movies are removed afterwards, outside the timing.
