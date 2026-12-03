"""Command-line interface: ``goldsent <command>`` (or ``python -m goldsent``)."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from goldsent.config import load_config


def _parse_list(s: str | None, cast=str):
    return [cast(x) for x in s.split(",")] if s else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="goldsent", description=__doc__)
    ap.add_argument("--config", help="YAML file overriding goldsent/default_config.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="Download or import source data")
    f.add_argument("what", choices=["prices", "mcx-download", "mcx", "cot", "trends", "news", "social", "all"])
    f.add_argument("--start")
    f.add_argument("--end")
    f.add_argument("--method", help="news: bigquery|gdelt|newsapi; social: archive|recent")
    f.add_argument("--project", help="news --method bigquery: Google Cloud project ID")
    f.add_argument("--with-titles", action="store_true", default=None,
                   help="news --method bigquery: also read page titles (bigger scan)")
    f.add_argument("--max-gb", type=float, help="news --method bigquery: scan budget for this run")
    f.add_argument("--yes", action="store_true", default=None, help="skip the BigQuery confirmation")

    it = sub.add_parser("import-text", help="Add texts from a CSV/parquet file (e.g. a GDELT BigQuery export)")
    it.add_argument("kind", choices=["news", "social"])
    it.add_argument("path")
    it.add_argument("--text-col", default="text")
    it.add_argument("--time-col", default="timestamp")

    sc = sub.add_parser("score", help="Score texts with FinBERT/RoBERTa and aggregate per trading day")
    sc.add_argument("kind", choices=["news", "social"])

    b = sub.add_parser("build", help="Build the point-in-time feature table")
    b.add_argument("--calendar", help="Custom India calendar YAML")

    e = sub.add_parser("evaluate", help="Walk-forward evaluation of benchmarks and GoldSent")
    e.add_argument("--models", help="Comma-separated model names (default: all of Table III)")
    e.add_argument("--ablation", action="store_true", help="Also run the leave-one-group-out ablation")
    e.add_argument("--targets", help="mcx,xauusd (default: mcx)")
    e.add_argument("--horizons", help="e.g. 1,3,7")
    e.add_argument("--out", help="Output directory (default: runs/<timestamp>)")
    e.add_argument("--fast", action="store_true",
                   help="One seed and no size search for neural models (about 6x faster, noisier)")
    e.add_argument("--repeats", type=int, default=1,
                   help="Rerun everything with this many different seeds to measure run-to-run noise")
    e.add_argument("--prereg", action="store_true",
                   help="Run exactly the pre-registered models of docs/preregistration.md")

    fz = sub.add_parser("freeze", help="Train the pre-registered models on all data and save them for the forward test")
    fz.add_argument("--out", help="Folder for the frozen models (default: runs/frozen-<date>)")

    fw = sub.add_parser("forward", help="Score frozen models on the days after they were frozen")
    fw.add_argument("frozen", help="Folder written by `goldsent freeze`")
    fw.add_argument("--out", help="Output folder (default: <frozen>/forward-<today>)")

    d = sub.add_parser("demo", help="Run the whole pipeline on synthetic data (no downloads)")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--quick", action="store_true", help="Fewer folds/epochs, 1-day horizon only")

    sub.add_parser("models", help="List benchmark and ablation models")

    sv = sub.add_parser("serve", help="Open a local website with the evaluation results")
    sv.add_argument("--port", type=int, default=8000, help="Port to listen on (default 8000)")
    sv.add_argument("--runs", help="Folder with run outputs (default: paths.runs in the config, i.e. runs/)")
    sv.add_argument("--host", default="127.0.0.1",
                    help="Address to listen on (default 127.0.0.1: only this computer can open it)")
    sv.add_argument("--no-browser", action="store_true", help="Do not open a browser window")

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)

    try:
        return _run(args, cfg)
    except FileNotFoundError as e:
        if args.verbose:
            raise
        print(f"\nError: {e}", file=sys.stderr)
        return 1


def _run(args, cfg: dict) -> int:
    from goldsent import pipeline
    if args.cmd == "fetch":
        steps = ["prices", "mcx", "cot", "trends"] if args.what == "all" else [args.what]
        for w in steps:
            if w == "prices":
                pipeline.fetch_prices(cfg)
            elif w == "mcx-download":
                from goldsent.data.mcx_download import download_bhavcopies
                m = cfg["sources"]["mcx"]
                download_bhavcopies(m["bhavcopy_dir"], args.start or cfg["period"]["start"],
                                    args.end or cfg["period"]["end"], m["symbol"])
            elif w == "mcx":
                pipeline.fetch_mcx(cfg)
            elif w == "cot":
                pipeline.fetch_cot(cfg)
            elif w == "trends":
                pipeline.fetch_trends(cfg)
            else:
                pipeline.fetch_text(cfg, w, args.start, args.end, args.method,
                                    bq={"project": args.project, "with_titles": args.with_titles,
                                        "max_gb": args.max_gb, "assume_yes": args.yes})
    elif args.cmd == "import-text":
        from goldsent.sentiment.sources import load_text_file
        df = load_text_file(args.path, args.text_col, args.time_col, source=Path(args.path).stem)
        pipeline.append_texts(df, args.kind, cfg)
    elif args.cmd == "score":
        pipeline.score_text(cfg, args.kind)
    elif args.cmd == "build":
        pipeline.build(cfg, args.calendar)
    elif args.cmd == "evaluate":
        from goldsent.evaluation.runner import run_experiment
        from goldsent.features.build import FeatureSet
        from goldsent.models.registry import get_specs
        fs = FeatureSet.load(cfg["paths"]["processed"])
        if args.fast:
            cfg["model"].update(n_seeds=1, search=[])
        out = args.out or Path(cfg["paths"]["runs"]) / pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
        names = _parse_list(args.models)
        if args.prereg:
            from goldsent.models.registry import NEW_GROUPS, PREREG_MODELS
            names = PREREG_MODELS
            if not any(g in fs.groups for g in NEW_GROUPS):
                print("Error: none of the new data groups (demand, social) is in the feature table. "
                      "Add the new data and run `goldsent build` first.", file=sys.stderr)
                return 1
        run_experiment(fs, get_specs(names, args.ablation), cfg,
                       _parse_list(args.targets), _parse_list(args.horizons, int), out, repeats=args.repeats)
        print(f"Report written to {Path(out) / 'report.md'}")
    elif args.cmd == "freeze":
        from goldsent.evaluation.forward import freeze
        from goldsent.features.build import FeatureSet
        from goldsent.models.registry import PREREG_MODELS, get_specs
        fs = FeatureSet.load(cfg["paths"]["processed"])
        out = args.out or Path(cfg["paths"]["runs"]) / f"frozen-{fs.X.index[-1]:%Y%m%d}"
        meta = freeze(fs, get_specs(PREREG_MODELS), cfg, out)
        print(f"Froze {len(meta['models'])} models with data up to {meta['cutoff']} in {out}")
    elif args.cmd == "forward":
        from goldsent.evaluation.forward import forward
        from goldsent.features.build import FeatureSet
        fs = FeatureSet.load(cfg["paths"]["processed"])
        out = args.out or Path(args.frozen) / f"forward-{pd.Timestamp.now():%Y%m%d}"
        forward(fs, args.frozen, out, cfg["evaluation"].get("significance", 0.05))
        print(f"Forward report written to {Path(out) / 'forward_report.md'}")
    elif args.cmd == "demo":
        run_demo(cfg, args.out, args.quick)
    elif args.cmd == "serve":
        from goldsent.web import serve
        serve(args.runs or cfg["paths"]["runs"], args.host, args.port, not args.no_browser)
    elif args.cmd == "models":
        from goldsent.models.registry import BENCHMARKS, ablation_specs
        for s in BENCHMARKS + ablation_specs():
            print(f"{s.name:22s} {s.arch:15s} {s.question:10s} {', '.join(s.groups)}")
    return 0


def run_demo(cfg: dict, out: str, quick: bool) -> None:
    from goldsent.data.synthetic import make_synthetic_raw
    from goldsent.evaluation.runner import run_experiment
    from goldsent.features.build import build_features
    from goldsent.models.registry import get_specs

    logging.getLogger(__name__).warning("Demo uses SYNTHETIC data. Do not report these numbers.")
    if quick:
        cfg["model"].update(max_epochs=6, patience=2)
        cfg["evaluation"].update(initial_train_years=8, step_months=6, test_months=6)
    fs = build_features(make_synthetic_raw(), cfg)
    names = ["naive_prev", "naive_majority", "price_only", "full_tree", "goldsent"] if quick else None
    run_experiment(fs, get_specs(names, ablation=not quick), cfg,
                   horizons=[1] if quick else None, out_dir=out)
    print(f"Demo report written to {Path(out) / 'report.md'}")


if __name__ == "__main__":
    sys.exit(main())
