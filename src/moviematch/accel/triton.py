"""Serve the engines through Triton Inference Server and measure them under concurrent load.

Two ways, because Colab cannot run Docker:

* ``triton/model_repository`` is a standard repository (``tensorrt_plan`` and ``onnxruntime``
  backends) for the NGC Triton container on any machine with Docker and an NVIDIA GPU.
  :func:`fill_repository` copies a built engine and the ONNX graph into it.
* :func:`benchmark` serves the same engines with PyTriton, which ships a real Triton server binary
  and runs each model as a Python function behind it, with Triton's dynamic batcher in front.
  perf_analyzer sends one user per request at several concurrency levels.

The PyTriton numbers include a Python hop (Triton -> shared memory -> this process) and a copy to
and from the GPU on every batch, which the native TensorRT backend would avoid.

    python -m moviematch.accel.triton --work /content/accel-work --out results/ml32m/accel
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from moviematch.accel.bench import markdown_table

log = logging.getLogger("moviematch.accel.triton")
REPO = Path(__file__).resolve().parents[3] / "triton" / "model_repository"
CONCURRENCY = [1, 4, 16, 64]
HISTORY, K = 50, 500


def fill_repository(work: Path, repo: Path = REPO, precision: str = "fp16") -> Path:
    """Copy ``two_tower_{precision}.plan`` and the FP32 ONNX graph into the model repository."""
    for model, src in (
        ("two_tower_trt", work / "engines" / f"two_tower_{precision}.plan"),
        ("two_tower_onnx", work / "onnx" / "two_tower_fp32.onnx"),
    ):
        dest = repo / model / "1"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest / ("model.plan" if src.suffix == ".plan" else "model.onnx"))
    return repo


def perf_data(inputs: Path, path: Path, rows: int = 512) -> Path:
    """perf_analyzer input file with real user histories (random ids would index past the end)."""
    data = np.load(inputs)
    items, stars = data["items"][:rows], data["stars"][:rows]
    entries = [
        {"items": i.astype(int).tolist(), "stars": [float(x) for x in s]}
        for i, s in zip(items, stars, strict=True)
    ]
    path.write_text(json.dumps({"data": entries}))
    return path


def _models(work: Path) -> dict[str, Any]:
    import torch

    from moviematch.accel.trt_engine import Engine

    fns: dict[str, Any] = {}
    for prec in ("fp16", "int8", "fp32"):
        plan = work / "engines" / f"two_tower_{prec}.plan"
        if plan.exists():
            fns[f"trt_{prec}"] = Engine(plan, 1024, K)
    graph_path = work / "graph_fp32.pt"
    if graph_path.exists():
        graph = torch.load(graph_path, weights_only=False)  # our own file from accel.run
        fns["torch_fp32"] = graph.cuda().eval()
    return fns


def _infer_func(fn: Any) -> Any:
    import torch
    from pytriton.decorators import batch

    @batch
    def infer(items: np.ndarray, stars: np.ndarray) -> dict[str, np.ndarray]:
        with torch.no_grad():
            scores, ids = fn(torch.from_numpy(items).cuda(), torch.from_numpy(stars).cuda())
            return {"scores": scores.float().cpu().numpy(), "ids": ids.int().cpu().numpy()}

    return infer


def _perf_analyzer(
    model: str, data: Path, c: int, out_csv: Path, token: str | None = None
) -> dict[str, Any]:
    cmd = [
        "perf_analyzer", "-m", model, "-i", "grpc", "-u", "localhost:8001",
        "--input-data", str(data), "--concurrency-range", f"{c}:{c}",
        "--measurement-interval", "5000", "--percentile", "99", "-f", str(out_csv),
    ]  # fmt: skip
    if token:  # PyTriton guards the statistics API, which perf_analyzer reads, with a token
        cmd += ["-H", f"triton-grpc-protocol-triton-access-token:{token}"]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if done.returncode != 0:
        tail = (done.stdout + done.stderr).strip().splitlines()[-6:]
        msg = " / ".join(tail).replace(token, "<token>") if token else " / ".join(tail)
        raise RuntimeError(f"perf_analyzer exit {done.returncode}: {msg}")
    with out_csv.open() as fh:
        row = next(csv.DictReader(fh))
    us = {k: float(v) for k, v in row.items() if v and v.replace(".", "", 1).isdigit()}
    return {
        "requests_per_s": us["Inferences/Second"],
        "p50_ms": us["p50 latency"] / 1e3,
        "p90_ms": us["p90 latency"] / 1e3,
        "p99_ms": us["p99 latency"] / 1e3,
        "client": "perf_analyzer",
    }


def _python_client(model: str, data: Path, c: int, seconds: float = 5.0) -> dict[str, Any]:
    """Fallback load generator when perf_analyzer is missing: c threads, one request at a time."""
    import threading

    import tritonclient.grpc as grpcclient

    rows = json.loads(data.read_text())["data"]
    lat: list[float] = []
    lock = threading.Lock()
    stop = time.perf_counter() + seconds

    def worker(seed: int) -> None:
        cli = grpcclient.InferenceServerClient("localhost:8001")
        n = seed
        while time.perf_counter() < stop:
            r = rows[n % len(rows)]
            n += c
            a = grpcclient.InferInput("items", [1, HISTORY], "INT32")
            a.set_data_from_numpy(np.array([r["items"]], dtype=np.int32))
            b = grpcclient.InferInput("stars", [1, HISTORY], "FP32")
            b.set_data_from_numpy(np.array([r["stars"]], dtype=np.float32))
            t = time.perf_counter()
            cli.infer(model, [a, b])
            with lock:
                lat.append(time.perf_counter() - t)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(c)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ms = np.array(lat) * 1e3
    return {
        "requests_per_s": len(lat) / seconds,
        "p50_ms": float(np.percentile(ms, 50)),
        "p90_ms": float(np.percentile(ms, 90)),
        "p99_ms": float(np.percentile(ms, 99)),
        "client": "python grpc threads",
    }


def benchmark(work: Path, out: Path) -> dict[str, Any]:
    from pytriton.model_config import DynamicBatcher, ModelConfig, Tensor
    from pytriton.triton import Triton, TritonConfig

    data = perf_data(work / "inputs.npz", work / "perf_data.json")
    have_pa = shutil.which("perf_analyzer") is not None
    rec: dict[str, Any] = {
        "server": "PyTriton (Triton Inference Server + Python model)",
        "models": {},
    }
    fns = _models(work)
    config = TritonConfig(http_port=8000, grpc_port=8001, metrics_port=8002)
    with Triton(config=config) as server:
        for name, fn in fns.items():
            server.bind(
                model_name=name,
                infer_func=_infer_func(fn),
                inputs=[
                    Tensor(name="items", dtype=np.int32, shape=(HISTORY,)),
                    Tensor(name="stars", dtype=np.float32, shape=(HISTORY,)),
                ],
                outputs=[
                    Tensor(name="scores", dtype=np.float32, shape=(K,)),
                    Tensor(name="ids", dtype=np.int32, shape=(K,)),
                ],
                config=ModelConfig(
                    max_batch_size=1024,
                    batcher=DynamicBatcher(max_queue_delay_microseconds=200),
                ),
            )
        server.run()
        token = server.get_access_token()
        for name in fns:
            rec["models"][name] = {}
            for c in CONCURRENCY:
                r: dict[str, Any] = {}
                if have_pa:
                    try:
                        r = _perf_analyzer(name, data, c, work / f"pa_{name}_{c}.csv", token)
                    except Exception as exc:  # noqa: BLE001 - recorded, then the fallback runs
                        rec.setdefault("perf_analyzer_errors", []).append(f"{name}@{c}: {exc}")
                if not r:
                    try:
                        r = _python_client(name, data, c)
                    except Exception as exc:  # noqa: BLE001 - recorded in the results
                        r = {"error": repr(exc)}
                rec["models"][name][str(c)] = r
                log.info("%s concurrency %d: %s", name, c, r)
    out.mkdir(parents=True, exist_ok=True)
    (out / "triton.json").write_text(json.dumps(rec, indent=2))
    (out / "triton.md").write_text(report(rec))
    return rec


def report(rec: dict[str, Any]) -> str:
    rows = []
    for name, by_c in rec["models"].items():
        for c, r in by_c.items():
            if "error" in r:
                rows.append([name, c, "error", "", ""])
            else:
                rows.append(
                    [
                        name,
                        c,
                        f"{r['requests_per_s']:,.0f}",
                        f"{r['p50_ms']:.2f}",
                        f"{r['p99_ms']:.2f}",
                    ]
                )
    clients = {r.get("client") for by_c in rec["models"].values() for r in by_c.values()}
    head = [
        "# Serving through Triton (PyTriton, one user per request, dynamic batching)",
        "",
        f"Load generator: {', '.join(sorted(c for c in clients if c))}. "
        "Each model runs as a Python function behind Triton's dynamic batcher, with a copy to "
        "and from the GPU per batch.",
        "",
    ]
    table = markdown_table(["Model", "Concurrency", "Requests/s", "p50 ms", "p99 ms"], rows)
    return "\n".join(head) + table + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("/content/accel-work"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill-repository", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.fill_repository:
        print(fill_repository(args.work))
        return
    print(report(benchmark(args.work, args.out)))


if __name__ == "__main__":
    main()
