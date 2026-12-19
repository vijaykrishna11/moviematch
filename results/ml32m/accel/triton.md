# Serving through Triton (PyTriton, one user per request, dynamic batching)

Load generator: perf_analyzer, python grpc threads. Each model runs as a Python function behind Triton's dynamic batcher, with a copy to and from the GPU per batch.
| Model | Concurrency | Requests/s | p50 ms | p99 ms |
|---|---|---|---|---|
| trt_fp16 | 1 | 216 | 4.42 | 7.25 |
| trt_fp16 | 4 | 389 | 9.56 | 15.18 |
| trt_fp16 | 16 | 829 | 18.46 | 33.78 |
| trt_fp16 | 64 | 923 | 67.66 | 111.63 |
| trt_int8 | 1 | 213 | 4.42 | 8.30 |
| trt_int8 | 4 | 378 | 9.54 | 17.09 |
| trt_int8 | 16 | 852 | 18.70 | 31.26 |
| trt_int8 | 64 | 890 | 67.93 | 130.67 |
| trt_fp32 | 1 | 212 | 4.58 | 6.28 |
| trt_fp32 | 4 | 384 | 9.62 | 17.59 |
| trt_fp32 | 16 | 746 | 21.67 | 32.05 |
| trt_fp32 | 64 | 791 | 79.68 | 128.49 |
| torch_fp32 | 1 | 187 | 4.98 | 8.74 |
| torch_fp32 | 4 | 367 | 10.09 | 16.06 |
| torch_fp32 | 16 | 672 | 23.09 | 39.56 |
| torch_fp32 | 64 | 868 | 71.06 | 129.48 |
