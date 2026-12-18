"""Export :class:`RetrievalGraph` to ONNX in FP32 or FP16, and quantize it to INT8.

TensorRT 11 builds strongly typed networks only: each layer runs in the type the ONNX graph
gives it. So the FP16 engine comes from an FP16 graph, and the INT8 engine from a graph with
explicit quantize/dequantize (Q/DQ) nodes, which NVIDIA Model Optimizer inserts after
calibrating on real user histories.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch

from moviematch.accel.graph import INPUTS, OUTPUTS, RetrievalGraph

OPSET = 17


def export_onnx(graph: RetrievalGraph, path: Path, history: int, half: bool = False) -> Path:
    """Write ``graph`` with a dynamic batch dimension. ``half`` stores weights and math in FP16."""
    g = copy.deepcopy(graph).eval()
    if half:
        g = g.half()
    example = (torch.zeros((2, history), dtype=torch.int32), torch.ones((2, history)))
    path.parent.mkdir(parents=True, exist_ok=True)
    batch = {0: "batch"}
    torch.onnx.export(
        g,
        example,
        str(path),
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        dynamic_axes={name: batch for name in INPUTS + OUTPUTS},
        opset_version=OPSET,
        dynamo=False,
    )
    return path


def quantize_int8(
    onnx_fp32: Path, out: Path, items: np.ndarray, stars: np.ndarray, method: str = "max"
) -> Path:
    """INT8 Q/DQ graph from Model Optimizer's post-training quantization.

    ``items`` and ``stars`` are calibration inputs (real histories). MatMul and Gemm inputs are
    quantized to INT8 (weights per channel); the rest runs in FP16. ``max`` calibration keeps
    the full range of each activation: entropy calibration clips the largest values, and the
    largest scores are exactly the movies the top-K must keep.
    """
    from modelopt.onnx.quantization import quantize

    quantize(
        str(onnx_fp32),
        quantize_mode="int8",
        calibration_data={"items": items.astype(np.int32), "stars": stars.astype(np.float32)},
        calibration_method=method,
        calibration_eps=["cpu"],
        # Without fixed shapes the batch reads as 1 and every product is skipped as a GEMV.
        calibration_shapes=f"items:{items.shape[0]}x{items.shape[1]},stars:{stars.shape[0]}x{stars.shape[1]}",
        high_precision_dtype="fp16",
        output_path=str(out),
    )
    return out
