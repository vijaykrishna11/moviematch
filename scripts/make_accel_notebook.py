"""Write notebooks/accel_colab.ipynb, the free-Colab GPU run of moviematch.accel.

uv run python scripts/make_accel_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

BRANCH = "tensorrt-triton"
REPO = "https://github.com/vijaykrishna11/moviematch.git"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# MovieMatch two-tower on the GPU: ONNX, TensorRT FP32/FP16/INT8 and Triton

Trains the Phase 5 two-tower model on MovieLens 32M on a free T4, exports it as one graph
(user history in, top 500 movies out), builds TensorRT engines, checks them against PyTorch and
times every backend, then serves the engines through Triton and loads them with perf_analyzer.

1. **Runtime -> Change runtime type -> T4 GPU**, then **Runtime -> Run all** (about 20 minutes).
2. The last cell prints the results; they also stay in `/content/moviematch/results/ml32m/accel`.

MovieLens 32M is downloaded from GroupLens by the repo's own `download` command and is not
redistributed. Every number below comes from this run.""",
    ),
    (
        "code",
        """# 1. Check the GPU
import subprocess
r = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
print(r.stdout or r.stderr)
if r.returncode != 0:
    raise SystemExit("No GPU. Use Runtime -> Change runtime type -> T4 GPU, then run again.")""",
    ),
    (
        "code",
        f"""# 2. Get the code
!rm -rf /content/moviematch && git clone -q --depth 1 -b {BRANCH} {REPO} /content/moviematch
!git -C /content/moviematch log --oneline -1
import os, sys
os.environ["PYTHONPATH"] = "/content/moviematch/src"
sys.path.insert(0, "/content/moviematch/src")""",
    ),
    (
        "code",
        """# 3. Install TensorRT 11 (CUDA 13 build, matching this runtime's driver), Model Optimizer
#    for INT8 and ONNX Runtime GPU. Colab's own torch, numpy and pandas stay as they are.
!pip uninstall -y -q onnxruntime 2>/dev/null
!pip install -q "nvidia-modelopt[onnx]" tensorrt-cu13 lightgbm pyyaml
import importlib
for m in ("torch", "tensorrt", "onnx", "onnxruntime", "modelopt", "numpy", "pandas"):
    try:
        print(m, importlib.import_module(m).__version__)
    except Exception as e:
        print(m, "unavailable:", e)""",
    ),
    (
        "code",
        """# 4. Download MovieLens 32M from GroupLens and verify its MD5s (about 240 MB).
#    curl fetches the files because Python 3.13's stricter certificate check rejects the
#    GroupLens certificate chain; the repo's download command then checks every MD5.
%env MOVIEMATCH_DATA_DIR=/content/mm-data
%cd /content/moviematch
!mkdir -p /content/mm-data/raw
!cd /content/mm-data/raw && curl -fsSLO https://files.grouplens.org/datasets/movielens/ml-32m.zip
!cd /content/mm-data/raw && curl -fsSLO https://files.grouplens.org/datasets/movielens/ml-32m.zip.md5
!python -m moviematch.cli download --config configs/ml32m.yaml""",
    ),
    (
        "code",
        """# 5. Train on the GPU, export, build TensorRT engines, check accuracy, time every backend
!python -m moviematch.accel.run --data /content/mm-data/raw --out results/ml32m/accel \\
    --work /content/accel-work""",
    ),
    (
        "code",
        """# 6. Serve the engines through Triton (PyTriton) and load them with perf_analyzer.
#    PyTriton pins numpy<2 but runs with Colab's numpy 2, so its dependencies go in by hand.
!pip install -q --no-deps nvidia-pytriton==0.7.0
!pip install -q "tritonclient[grpc,http]" perf-analyzer sh pyzmq typing_inspect wrapt typer
!python -m moviematch.accel.triton --work /content/accel-work --out results/ml32m/accel""",
    ),
    (
        "code",
        """# 7. Print the results (the run records are JSON; the tables are Markdown)
!python -m moviematch.accel.triton --work /content/accel-work --out results/ml32m/accel \\
    --fill-repository
for name in ("accel.md", "triton.md", "accel.json", "triton.json"):
    path = f"/content/moviematch/results/ml32m/accel/{name}"
    print("=" * 30, name)
    print(open(path).read() if os.path.exists(path) else "(missing)")""",
    ),
]


def main() -> None:
    cells = []
    for kind, src in CELLS:
        lines = src.splitlines(keepends=True)
        cell: dict = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = Path(__file__).resolve().parents[1] / "notebooks" / "accel_colab.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
