"""Command-line entry point: ``python -m moviematch.cli <command> --config <file>``."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import UTC, datetime

from moviematch import io
from moviematch.config import Config

log = logging.getLogger("moviematch")


def _spark(cfg: Config):  # noqa: ANN202 - lazy import keeps non-Spark commands fast
    from moviematch.spark import get_spark

    return get_spark(cfg.section("spark"))


def cmd_download(cfg: Config, args: argparse.Namespace) -> int:
    from moviematch.data.download import download

    rep = download(cfg.section("data"), cfg.raw_dir, force=args.force)
    io.write_json(cfg.data_dir / "raw" / "download_report.json", rep)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_validate(cfg: Config, args: argparse.Namespace) -> int:
    from moviematch.data.ingest import read_all_raw
    from moviematch.data.validate import validate

    spark = _spark(cfg)
    rep = validate(read_all_raw(spark, cfg.raw_dir), cfg.section("validation"))
    io.write_json(cfg.processed_dir / "validation.json", rep)
    io.write_json(cfg.results_dir / "data" / "validation.json", rep)
    for c in rep["checks"]:
        flag = "ok " if c["ok"] else ("ERR" if c["severity"] == "error" else "warn")
        print(f"[{flag}] {c['name']}: {c['value']}")
    return 0 if rep["ok"] else 1


def cmd_etl(cfg: Config, args: argparse.Namespace) -> int:
    from moviematch.data import etl
    from moviematch.data.download import md5_of
    from moviematch.data.ingest import read_all_raw

    spark = _spark(cfg)
    counts = etl.write(etl.clean(read_all_raw(spark, cfg.raw_dir)), cfg.processed_dir)
    manifest = {
        "dataset": cfg.section("data").get("dataset"),
        "created_at": datetime.now(tz=UTC).isoformat(),
        "config_hash": cfg.hash(),
        "spark_version": spark.version,
        "raw_md5": {p.name: md5_of(p) for p in sorted(cfg.raw_dir.glob("*.csv"))},
        "row_counts": counts,
    }
    io.write_json(cfg.processed_dir / "manifest.json", manifest)
    readme = cfg.raw_dir / "README.txt"
    if readme.exists():  # keep the dataset's own license text next to the processed data
        shutil.copy(readme, cfg.processed_dir / "DATASET_README.txt")
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_sessions(cfg: Config, args: argparse.Namespace) -> int:
    from moviematch.data.sessions import session_stats

    spark = _spark(cfg)
    ratings = spark.read.parquet(str(cfg.processed_dir / "ratings"))
    gap = int(cfg.section("sessions").get("gap_seconds", 1800))
    rep = session_stats(ratings, gap)
    io.write_json(cfg.results_dir / "data" / "sessions.json", rep)
    print(json.dumps(rep, indent=2))
    return 0


def cmd_split_stats(cfg: Config, args: argparse.Namespace) -> int:
    from pyspark.sql import functions as F

    from moviematch.split.cutoffs import choose_cutoffs, monthly_stats

    spark = _spark(cfg)
    ratings = spark.read.parquet(str(cfg.processed_dir / "ratings"))
    stats = monthly_stats(ratings)
    out = cfg.results_dir / "data" / "monthly_stats.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out, index=False)
    max_ts = int(ratings.agg(F.max("ts")).first()[0])
    proposed = choose_cutoffs(max_ts, cfg.section("split"))
    print(stats.tail(48).to_string(index=False))
    print("\nCutoffs under the current split config:")
    print(json.dumps(proposed.to_dict(), indent=2))
    return 0


def cmd_split(cfg: Config, args: argparse.Namespace) -> int:
    from pyspark.sql import functions as F

    from moviematch.split.cutoffs import WINDOWS, choose_cutoffs
    from moviematch.split.queries import build_window

    spark = _spark(cfg)
    split_cfg = cfg.section("split")
    thr = float(cfg.section("eval").get("primary_threshold", 4.0))
    ratings = spark.read.parquet(str(cfg.processed_dir / "ratings"))
    max_ts = int(ratings.agg(F.max("ts")).first()[0])
    cutoffs = choose_cutoffs(max_ts, split_cfg)
    summary: dict = {"cutoffs": cutoffs.to_dict(), "primary_threshold": thr, "windows": {}}
    for name in WINDOWS:
        t_c, t_end = cutoffs.window(name)
        queries, labels = build_window(ratings, t_c, t_end, thr)
        out = cfg.splits_dir / name
        queries.write.mode("overwrite").parquet(str(out / "queries"))
        labels.write.mode("overwrite").parquet(str(out / "labels"))
        q = spark.read.parquet(str(out / "queries"))
        by_cohort = {
            r["cohort"]: {"users": int(r["users"]), "with_relevant": int(r["with_relevant"])}
            for r in q.groupBy("cohort")
            .agg(
                F.count("*").alias("users"),
                F.sum((F.col("n_relevant") > 0).cast("int")).alias("with_relevant"),
            )
            .collect()
        }
        n_labels = spark.read.parquet(str(out / "labels")).count()
        summary["windows"][name] = {
            "t_c": t_c,
            "t_end": t_end,
            "labels": n_labels,
            "queries": by_cohort,
        }
        warm = by_cohort.get("warm", {}).get("with_relevant", 0)
        minimum = int(split_cfg.get("min_warm_users", 0))
        if warm < minimum:
            log.warning("window %s has %d evaluable warm users (< %d)", name, warm, minimum)
    io.write_json(cfg.splits_dir / "split.json", summary)
    io.write_json(cfg.results_dir / "data" / "split.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_baselines(cfg: Config, args: argparse.Namespace) -> int:
    from moviematch.eval.baselines import run

    if not _guard_test(args):
        return 2
    record = run(cfg, args.window)
    print((cfg.results_dir / args.window / "baselines.md").read_text(encoding="utf-8"))
    out = cfg.results_dir / args.window / "baselines.json"
    print(f"wrote {out} ({len(record['results'])} models)")
    return 0


def _guard_test(args: argparse.Namespace) -> bool:
    if args.window == "test" and not args.final:
        print("The test window is reserved for the final configuration. Re-run with --final.")
        return False
    return True


def cmd_retrieval(cfg: Config, args: argparse.Namespace) -> int:
    """Phase 2 retrievers (ALS) on one window, written next to the baselines."""
    from moviematch.eval.baselines import run_models

    if not _guard_test(args):
        return 2
    rt = cfg.section("retrieval")
    record = run_models(
        cfg, args.window, list(rt.get("models", [])), "retrieval", "Retrieval", rt.get("defaults")
    )
    print((cfg.results_dir / args.window / "retrieval.md").read_text(encoding="utf-8"))
    print(f"wrote {cfg.results_dir / args.window / 'retrieval.json'} ({len(record['results'])})")
    return 0


def cmd_tune_als(cfg: Config, args: argparse.Namespace) -> int:
    """Grid over ALS settings on the validation window only (never on test)."""
    from moviematch.eval.baselines import run_models
    from moviematch.retrieval.registry import expand_grid

    if args.window == "test":
        print("Tuning on the test window is not allowed. Use --window val.")
        return 2
    tu = cfg.section("tuning")
    specs = [s for spec in tu.get("models", []) for s in expand_grid(dict(spec))]
    log.info("tuning %d settings", len(specs))
    run_models(cfg, args.window, specs, "als_tuning", "ALS tuning", simulate=False)
    print((cfg.results_dir / args.window / "als_tuning.md").read_text(encoding="utf-8"))
    return 0


def cmd_candidates(cfg: Config, args: argparse.Namespace) -> int:
    """Union of retrievers' top lists: evaluated, and saved for the Phase 3 ranker."""
    from moviematch.candidates.pipeline import run

    if not _guard_test(args):
        return 2
    record = run(cfg, args.window)
    print((cfg.results_dir / args.window / "candidates.md").read_text(encoding="utf-8"))
    print(f"wrote {record['n_candidate_rows']} candidate rows to {record['candidates_path']}")
    return 0


def cmd_train_ranker(cfg: Config, args: argparse.Namespace) -> int:
    """LambdaRank on the rank window's candidates; other windows are never used for training."""
    from moviematch.ranking.pipeline import train

    record = train(cfg)
    print(f"best setting: {record['best']}\nwrote {record['model_path']}")
    return 0


def cmd_rank(cfg: Config, args: argparse.Namespace) -> int:
    """Re-rank one window's candidates with the trained model and evaluate the order."""
    from moviematch.ranking.pipeline import evaluate

    if not _guard_test(args):
        return 2
    evaluate(cfg, args.window)
    print((cfg.results_dir / args.window / "ranking.md").read_text(encoding="utf-8"))
    return 0


def cmd_export_serving(cfg: Config, args: argparse.Namespace) -> int:
    """Fit the candidate sources at the serving cutoff and write the API's bundle."""
    from moviematch.serving.bundle import export

    rep = export(cfg, str(cfg.section("serving").get("window", "test")))
    print(f"wrote {rep['path']} (query moment {rep['t_c_iso']}, {rep['n_demo_users']} demo users)")
    return 0


def cmd_check_serving(cfg: Config, args: argparse.Namespace) -> int:
    """Compare the serving path's lists with the offline pipeline's, without labels."""
    from moviematch.serving.check import run

    rep = run(cfg)
    keys = ("n_users", "mean_overlap", "min_overlap", "share_same_set", "share_same_order")
    print(json.dumps({key: rep[key] for key in keys}, indent=2))
    return 0


def cmd_diversity(cfg: Config, args: argparse.Namespace) -> int:
    """Accuracy against variety for several MMR settings, on the validation window only."""
    from moviematch.ranking.stretch import diversity_sweep

    if args.window != "val":
        print("Phase 5 experiments run on the validation window only.")
        return 2
    diversity_sweep(cfg, args.window)
    print((cfg.results_dir / args.window / "diversity.md").read_text(encoding="utf-8"))
    return 0


def cmd_stretch_retrieval(cfg: Config, args: argparse.Namespace) -> int:
    """The Phase 5 retrievers, or with ``--tune`` their grid, on the validation window only."""
    from moviematch.eval.baselines import run_models
    from moviematch.retrieval.registry import expand_grid

    if args.window != "val":
        print("Phase 5 experiments run on the validation window only.")
        return 2
    section = cfg.section("stretch")
    if args.tune:
        specs = [s for spec in section["tuning"] for s in expand_grid(dict(spec))]
        name, title = "stretch_tuning", "Two-tower tuning"
    else:
        specs, name, title = list(section["models"]), "stretch_retrieval", "Phase 5 retrieval"
    run_models(cfg, args.window, specs, name, title, simulate=not args.tune)
    print((cfg.results_dir / args.window / f"{name}.md").read_text(encoding="utf-8"))
    return 0


def cmd_signals(cfg: Config, args: argparse.Namespace) -> int:
    """Do the Phase 5 retrievers' scores help the ranker, or add candidates the union lacks?"""
    from moviematch.ranking.stretch import signals

    if args.window != "val":
        print("Phase 5 experiments run on the validation window only.")
        return 2
    signals(cfg, args.window)
    print((cfg.results_dir / args.window / "signals.md").read_text(encoding="utf-8"))
    return 0


def cmd_experiment(cfg: Config, args: argparse.Namespace) -> int:
    """Simulated A/B test of the ranker against the current order, validation window only."""
    from moviematch.experiment.pipeline import run

    if args.window != "val":
        print("The simulated A/B test runs on the validation window only.")
        return 2
    run(cfg, args.window)
    print((cfg.results_dir / args.window / "experiment.md").read_text(encoding="utf-8"))
    return 0


COMMANDS = {
    "download": cmd_download,
    "validate": cmd_validate,
    "etl": cmd_etl,
    "sessions": cmd_sessions,
    "split-stats": cmd_split_stats,
    "split": cmd_split,
    "baselines": cmd_baselines,
    "retrieval": cmd_retrieval,
    "tune-als": cmd_tune_als,
    "candidates": cmd_candidates,
    "train-ranker": cmd_train_ranker,
    "rank": cmd_rank,
    "export-serving": cmd_export_serving,
    "check-serving": cmd_check_serving,
    "diversity": cmd_diversity,
    "stretch-retrieval": cmd_stretch_retrieval,
    "signals": cmd_signals,
    "experiment": cmd_experiment,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="moviematch")
    parser.add_argument("command", choices=sorted(COMMANDS))
    parser.add_argument("--config", default="configs/ml32m.yaml")
    parser.add_argument("--window", default="val", choices=["rank", "val", "test"])
    parser.add_argument("--final", action="store_true", help="allow evaluation on the test window")
    parser.add_argument("--force", action="store_true", help="re-download even if files exist")
    parser.add_argument("--tune", action="store_true", help="run the tuning grid instead")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.load(args.config)
    return COMMANDS[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
