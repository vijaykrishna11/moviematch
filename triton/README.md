# Triton model repository

`model_repository/` serves the two-tower candidate search with Triton Inference Server's native
backends: `two_tower_trt` (a TensorRT plan) and `two_tower_onnx` (ONNX Runtime on the GPU). Both
take `items` (int32, 50) and `stars` (float32, 50) per user and return `scores` (float32, 500)
and `ids` (int32, 500), with dynamic batching up to 1,024 users.

This setup has not been measured: Colab, where the benchmarks in [docs/accel.md](../docs/accel.md)
ran, cannot run Docker. On a Linux machine with Docker and an NVIDIA GPU:

1. Produce the ONNX graphs with `python -m moviematch.accel.run` (see the notebook), then copy
   them in with `python -m moviematch.accel.triton --fill-repository --out results/ml32m/accel`.
2. Rebuild the plan inside the container, because an engine only loads on the TensorRT version and
   GPU that built it:

   ```bash
   trtexec --onnx=two_tower_fp16.onnx --saveEngine=model_repository/two_tower_trt/1/model.plan \
     --minShapes=items:1x50,stars:1x50 --optShapes=items:256x50,stars:256x50 \
     --maxShapes=items:1024x50,stars:1024x50
   ```

   TensorRT 10 needs `--stronglyTyped` as well; TensorRT 11 builds strongly typed by default.
3. Start the server with a Triton release image from NGC and load it with perf_analyzer:

   ```bash
   docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -v $PWD/model_repository:/models \
     nvcr.io/nvidia/tritonserver:<release>-py3 tritonserver --model-repository=/models
   perf_analyzer -m two_tower_trt -i grpc --input-data perf_data.json --concurrency-range 1:64
   ```

`perf_data.json` holds real user histories (`moviematch.accel.triton.perf_data` writes it);
random ids would index past the end of the movie table.
