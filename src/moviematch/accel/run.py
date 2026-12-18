"""End-to-end GPU run: train the two-tower on MovieLens 32M, export it, build TensorRT engines,
check them against PyTorch and time every backend. Writes a JSON record and Markdown tables.

    python -m moviematch.accel.run --data $MOVIEMATCH_DATA_DIR/raw --out results/ml32m/accel

The model is fit at the validation cutoff (2021-10-01) with the Phase 5 settings, as in
``docs/phase5.md``; only the test window is never touched. Every number comes from this run.
"""

from __future__ import annotations

import argparse
import functools
import json
import logging
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from moviematch.accel import data as mdata
from moviematch.accel.bench import markdown_table, overlap, time_calls
from moviematch.accel.export import export_onnx, quantize_int8
from moviematch.accel.graph import RetrievalGraph, encode, known
from moviematch.retrieval.two_tower import TwoTower

log = logging.getLogger("moviematch.accel")
BATCHES = [1, 8, 32, 128, 512, 1024]
CPU_BATCHES = [1, 32, 512]
K = 500
DEV = torch.device("cuda")  # --device cpu runs a smoke test without a GPU


def sync() -> None:
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def gpu_info() -> dict[str, Any]:
    out: dict[str, Any] = {"python": platform.python_version(), "torch": torch.__version__}
    out["gpu"] = torch.cuda.get_device_name(0) if DEV.type == "cuda" else "none"
    out["cuda_runtime_torch"] = torch.version.cuda
    try:
        q = "name,driver_version,memory.total,clocks.max.sm"
        out["nvidia_smi"] = subprocess.run(
            ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except FileNotFoundError:
        pass
    for mod in ("tensorrt", "onnxruntime", "onnx", "modelopt"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            out[mod] = f"unavailable: {exc}"
    return out


def train(movies, ratings, t_c: int, record: dict[str, Any], epochs: int = 3) -> TwoTower:
    train_df = ratings[ratings["ts"].to_numpy() < t_c]
    model = TwoTower(len(movies), movies, dim=64, max_age_days=1825, epochs=epochs, device=str(DEV))
    t = time.perf_counter()
    model.fit(train_df, t_c)
    sync()
    record["train"] = {
        "seconds": round(time.perf_counter() - t, 1),
        "examples": model.n_examples,
        "movies_with_vectors": len(model.items),
        "loss_by_epoch": [round(x, 4) for x in model.losses],
        "params": model.params(),
    }
    return model


class Backends:
    """Each backend maps GPU (or CPU) input tensors to (scores, ids) for one batch."""

    def __init__(self, model: TwoTower, out: Path, calib: tuple[np.ndarray, np.ndarray]) -> None:
        self.fns: dict[str, Any] = {}
        self.errors: dict[str, str] = {}
        self.notes: dict[str, Any] = {}
        h = model.history
        graph = RetrievalGraph(model, k=K).eval()
        self.cpu = graph
        self.fns["pytorch_fp32_cpu"] = lambda i, s: graph(i.cpu(), s.cpu())
        g32 = RetrievalGraph(model, k=K).eval().to(DEV)
        g16 = RetrievalGraph(model, k=K).eval().half().to(DEV)
        self.fns["pytorch_fp32"] = g32
        torch.save(graph, out / "graph_fp32.pt")  # for the Triton benchmark
        self.fns["pytorch_fp16"] = g16
        onnx_dir = out / "onnx"
        p32 = export_onnx(graph, onnx_dir / "two_tower_fp32.onnx", h)
        p16 = export_onnx(graph, onnx_dir / "two_tower_fp16.onnx", h, half=True)
        p8 = onnx_dir / "two_tower_int8.onnx"
        try:
            quantize_int8(p32, p8, *calib)
            self.notes["int8_calibration_rows"] = len(calib[0])
        except Exception as exc:  # noqa: BLE001
            self.errors["int8_quantize"] = repr(exc)
        self._ort(p32)
        self._trt({"fp32": p32, "fp16": p16, "int8": p8}, out / "engines", h)

    def _ort(self, path: Path) -> None:
        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            sess = ort.InferenceSession(
                str(path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            )
            if sess.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"CUDA provider not active: {sess.get_providers()}")
            bufs = {
                "scores": torch.empty((1024, K), dtype=torch.float32, device="cuda"),
                "ids": torch.empty((1024, K), dtype=torch.int32, device="cuda"),
            }

            def run(i: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                n = i.shape[0]
                torch.cuda.synchronize()  # ONNX Runtime reads on its own stream
                b = sess.io_binding()
                b.bind_input("items", "cuda", 0, np.int32, tuple(i.shape), i.data_ptr())
                b.bind_input("stars", "cuda", 0, np.float32, tuple(s.shape), s.data_ptr())
                for name, dt in (("scores", np.float32), ("ids", np.int32)):
                    b.bind_output(name, "cuda", 0, dt, (n, K), bufs[name].data_ptr())
                sess.run_with_iobinding(b)
                return bufs["scores"][:n], bufs["ids"][:n]

            self.fns["onnxruntime_fp32"] = run
        except Exception as exc:  # noqa: BLE001
            self.errors["onnxruntime_fp32"] = repr(exc)

    def _trt(self, onnx: dict[str, Path], engine_dir: Path, history: int) -> None:
        try:
            from moviematch.accel.trt_engine import Engine, build
        except Exception as exc:  # noqa: BLE001
            self.errors["tensorrt"] = repr(exc)
            return
        self.notes["engines"] = {}
        cache = engine_dir / "timing.cache"
        for prec, path in onnx.items():
            name = f"tensorrt_{prec}"
            if not path.exists():
                self.errors[name] = "no ONNX graph"
                continue
            try:
                plan = engine_dir / f"two_tower_{prec}.plan"
                info = build(path, plan, history, timing_cache=cache)
                eng = Engine(plan, 1024, K)
                info["layer_output_types"] = eng.layer_precisions()
                self.notes["engines"][prec] = info
                self.fns[name] = eng
            except Exception as exc:  # noqa: BLE001
                self.errors[name] = repr(exc)


def predict(fn, items: np.ndarray, stars: np.ndarray, chunk: int = 1024):
    scores, ids = [], []
    with torch.no_grad():
        for a in range(0, len(items), chunk):
            i = torch.from_numpy(items[a : a + chunk]).to(DEV)
            s = torch.from_numpy(stars[a : a + chunk]).to(DEV)
            sc, ix = fn(i, s)
            scores.append(sc.float().cpu().numpy())
            ids.append(ix.to(torch.int64).cpu().numpy())
    return np.vstack(scores), np.vstack(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder holding ml-32m CSVs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default="2021-10-01")
    ap.add_argument("--work", type=Path, default=Path("/content/accel-work"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()
    global DEV
    DEV = torch.device(args.device)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"env": gpu_info(), "cutoff": args.cutoff, "k": K}

    t = time.perf_counter()
    movies, ratings = mdata.load(args.data)
    t_c = mdata.to_utc_seconds(args.cutoff)
    win = mdata.window(ratings, t_c)
    record["data"] = {
        "ratings": len(ratings),
        "movies": len(movies),
        "load_seconds": round(time.perf_counter() - t, 1),
        "warm_query_users": len(win.histories),
        "cold_query_users_left_out": win.n_cold,
        "users_with_relevant_labels": int((np.diff(win.label_indptr) > 0).sum()),
    }
    log.info("data: %s", record["data"])

    model = train(movies, ratings, t_c, record, args.epochs)
    log.info("train: %s", record["train"])
    hist = win.histories
    ok = known(model, hist)
    hist = hist.subset(np.flatnonzero(ok))
    labels = mdata.Window(hist, *_subset_labels(win, np.flatnonzero(ok)), win.n_cold)
    record["data"]["warm_users_scored"] = len(hist)

    # The reference: the repo's own CPU scoring path, with every rated movie removed first.
    t = time.perf_counter()
    exact = model.recommend(hist, K).items
    record["reference_cpu_path"] = {
        "recall@100": mdata.recall(labels, exact, 100),
        "recall@500": mdata.recall(labels, exact, 500),
        "seconds": round(time.perf_counter() - t, 1),
        "note": "TwoTower.recommend: CPU dense scores, rated movies removed before the top 500",
    }
    log.info("reference: %s", record["reference_cpu_path"])

    items, stars = encode(model, hist)
    # Calibration rows: users with a history who are NOT validation queries, so the INT8 scales
    # never see the users they are scored on.
    before = ratings[ratings["ts"].to_numpy() < t_c]
    others = np.setdiff1d(before["user_idx"].unique(), win.histories.users)
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(others, min(1024, len(others)), replace=False))
    calib_hist = mdata.UserHistories.from_frame(before, pick)
    calib = encode(model, calib_hist.subset(np.flatnonzero(known(model, calib_hist))))
    args.work.mkdir(parents=True, exist_ok=True)
    # Real histories for the Triton benchmark's requests.
    np.savez_compressed(args.work / "inputs.npz", items=items[:2048], stars=stars[:2048])

    backends = Backends(model, args.work, calib)
    record["build"] = backends.notes
    record["errors"] = backends.errors
    log.info("backends: %s, errors: %s", list(backends.fns), backends.errors)

    ref_scores, ref_ids = predict(backends.fns["pytorch_fp32"], items, stars)
    acc: dict[str, Any] = {}
    for name, fn in backends.fns.items():
        if name == "pytorch_fp32_cpu":
            continue
        sc, ix = predict(fn, items, stars)
        glob = model.items[ix]
        filtered = mdata.drop_seen(glob, hist)
        acc[name] = {
            "top100_overlap_vs_pytorch_fp32": overlap(ix, ref_ids, 100),
            "top500_overlap_vs_pytorch_fp32": overlap(ix, ref_ids, 500),
            "max_abs_score_diff": float(np.abs(sc - ref_scores).max()),
            "recall@100_unrated": mdata.recall(labels, filtered, 100),
            "recall@500_minus_rated": mdata.recall(labels, filtered, 500),
            "users_under_100_unrated_in_top500": int(((filtered >= 0).sum(1) < 100).sum()),
        }
        log.info("%s: %s", name, acc[name])
    record["accuracy"] = acc

    lat: dict[str, Any] = {}
    for name, fn in backends.fns.items():
        lat[name] = {}
        for b in CPU_BATCHES if name.endswith("_cpu") else BATCHES:
            i = torch.from_numpy(items[:b]).to(DEV)
            s = torch.from_numpy(stars[:b]).to(DEV)
            if name.endswith("_cpu"):
                i, s = i.cpu(), s.cpu()
            with torch.no_grad():
                r = time_calls(functools.partial(fn, i, s), sync)
            r["users_per_s"] = b / (r["p50_ms"] / 1e3)
            lat[name][str(b)] = r
            log.info("%s batch %d: %.3f ms p50", name, b, r["p50_ms"])
    record["latency"] = lat
    record["latency_note"] = (
        "Inputs already on the GPU (CPU row: on the CPU); each call is timed to completion with "
        "torch.cuda.synchronize, one call at a time, after 10 warm-up calls. Outputs are the top "
        f"{K} scores and ids; rated movies are removed afterwards, outside the timing."
    )
    (args.out / "accel.json").write_text(json.dumps(record, indent=2))
    (args.out / "accel.md").write_text(report(record))
    print(report(record))


def _subset_labels(win: mdata.Window, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    parts = [win.label_items[win.label_indptr[r] : win.label_indptr[r + 1]] for r in rows]
    indptr = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
    items = np.concatenate(parts) if parts else np.array([], np.int32)
    return indptr, items


def report(rec: dict[str, Any]) -> str:
    env, d, tr = rec["env"], rec["data"], rec["train"]
    out = [
        "# Two-tower inference on the GPU (validation window)",
        "",
        f"GPU: {env.get('nvidia_smi', env['gpu'])}. TensorRT {env.get('tensorrt')}, "
        f"ONNX Runtime {env.get('onnxruntime')}, PyTorch {env['torch']}, "
        f"ModelOpt {env.get('modelopt')}.",
        f"Data: {d['ratings']:,} ratings, {d['movies']:,} movies; {d['warm_users_scored']:,} "
        f"validation users with a history scored. Training on the GPU took {tr['seconds']} s "
        f"({tr['examples']:,} examples, {tr['movies_with_vectors']:,} movie vectors).",
        "",
        "## Accuracy against PyTorch FP32",
        "",
    ]
    ref = rec["reference_cpu_path"]
    out.append(
        f"Reference CPU path (rated movies removed before the top 500): recall@100 "
        f"{ref['recall@100']:.4f}, recall@500 {ref['recall@500']:.4f}."
    )
    out.append("")
    rows = [
        [
            n,
            f"{a['top100_overlap_vs_pytorch_fp32']:.4f}",
            f"{a['top500_overlap_vs_pytorch_fp32']:.4f}",
            f"{a['max_abs_score_diff']:.2e}",
            f"{a['recall@100_unrated']:.4f}",
        ]
        for n, a in rec["accuracy"].items()
    ]
    out.append(
        markdown_table(
            ["Backend", "Top-100 overlap", "Top-500 overlap", "Max score diff", "Recall@100"], rows
        )
    )
    out += ["", "## Latency (p50 ms) and throughput (users/s at p50)", ""]
    names = list(rec["latency"])
    rows = []
    for b in BATCHES:
        row: list[Any] = [b]
        for n in names:
            r = rec["latency"][n].get(str(b))
            row.append(f"{r['p50_ms']:.3f} ms / {r['users_per_s']:,.0f}" if r else "")
        rows.append(row)
    out.append(markdown_table(["Batch"] + names, rows))
    out += ["", rec["latency_note"]]
    if rec["errors"]:
        out += ["", "Errors: " + json.dumps(rec["errors"])]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
