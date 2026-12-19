"""Build and run TensorRT engines for :class:`RetrievalGraph`, with PyTorch CUDA tensors as buffers.

Works with TensorRT 10 and 11. Networks are strongly typed (the only kind TensorRT 11 builds), so
precision comes from the ONNX graph: FP32, FP16, or INT8 Q/DQ from Model Optimizer.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import tensorrt as trt
import torch

from moviematch.accel.graph import INPUTS, OUTPUTS

LOGGER = trt.Logger(trt.Logger.WARNING)
_DTYPES = {
    trt.float32: torch.float32,
    trt.float16: torch.float16,
    trt.int32: torch.int32,
    trt.int64: torch.int64,
}


def build(
    onnx_path: Path,
    plan_path: Path,
    history: int,
    batch: tuple[int, int, int] = (1, 256, 1024),
    workspace_gb: int = 2,
    timing_cache: Path | None = None,
) -> dict[str, Any]:
    """Serialize an engine for batches from ``batch[0]`` to ``batch[2]``, tuned at ``batch[1]``."""
    builder = trt.Builder(LOGGER)
    flags = 0
    strongly = getattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED", None)
    if strongly is not None:  # TensorRT 10; in 11 every network is strongly typed
        flags |= 1 << int(strongly)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # per-layer precision report
    cache = None
    if timing_cache is not None:
        blob = timing_cache.read_bytes() if timing_cache.exists() else b""
        cache = config.create_timing_cache(blob)
        config.set_timing_cache(cache, ignore_mismatch=False)
    profile = builder.create_optimization_profile()
    lo, opt, hi = batch
    for name in INPUTS:
        profile.set_shape(name, (lo, history), (opt, history), (hi, history))
    config.add_optimization_profile(profile)
    t = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT build failed for {onnx_path}")
    seconds = time.perf_counter() - t
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_bytes(bytes(plan))
    if cache is not None and timing_cache is not None:
        timing_cache.write_bytes(bytes(cache.serialize()))
    return {
        "onnx": onnx_path.name,
        "plan_bytes": plan_path.stat().st_size,
        "build_seconds": round(seconds, 1),
        "batch_profile": list(batch),
        "tensorrt": trt.__version__,
    }


class Engine:
    """One execution context with output buffers sized for the largest batch."""

    def __init__(self, plan_path: Path, max_batch: int, k: int) -> None:
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(plan_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load {plan_path}")
        self.context = self.engine.create_execution_context()
        # TensorRT adds a stream synchronization per call on the default stream, so it gets its
        # own stream, ordered against the caller's with events.
        self.stream = torch.cuda.Stream()
        self.out = {
            name: torch.empty(
                (max_batch, k), dtype=_DTYPES[self.engine.get_tensor_dtype(name)], device="cuda"
            )
            for name in OUTPUTS
        }

    def layer_precisions(self) -> dict[str, int]:
        """How many engine layers run in each precision, from the engine inspector."""
        import json

        insp = self.engine.create_engine_inspector()
        fmt = trt.LayerInformationFormat.JSON
        counts: dict[str, int] = {}
        try:
            info = json.loads(insp.get_engine_information(fmt))
        except Exception:  # noqa: BLE001 - only a summary; never fail a run on it
            return counts
        for layer in info.get("Layers", []):
            if not isinstance(layer, dict):
                continue
            for tensor in layer.get("Outputs", []):
                fmt_s = str(tensor.get("Format/Datatype", ""))
                key = next((p for p in ("Int8", "Half", "Float", "Int32") if p in fmt_s), "other")
                counts[key] = counts.get(key, 0) + 1
        return counts

    def __call__(
        self, items: torch.Tensor, stars: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = items.shape[0]
        ctx = self.context
        for name, t in (("items", items), ("stars", stars)):
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
        for name, buf in self.out.items():
            ctx.set_tensor_address(name, buf.data_ptr())
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)  # inputs are ready
        if not ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        caller.wait_stream(self.stream)  # outputs are ready before the caller reads them
        return self.out["scores"][:n], self.out["ids"][:n]
