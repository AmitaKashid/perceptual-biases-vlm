from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pbias.analysis import aggregate_metrics, write_metrics
from pbias.config import load_config
from pbias.reporting import create_markdown_report
from pbias.runner import build_replay_clients, run_benchmark
from pbias.schemas import Stimulus
from pbias.stimuli.generators import generate_stimuli
from pbias.utils import read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Perceptual bias benchmark for VLMs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate procedural stimuli")
    g.add_argument("--config", required=True)

    r = sub.add_parser("run", help="Run benchmark")
    r.add_argument("--config", required=True)
    r.add_argument("--mode", choices=["replay", "live"], default="replay")
    r.add_argument("--models", nargs="*", default=None)

    a = sub.add_parser("analyze", help="Aggregate metrics")
    a.add_argument("--trials", required=True)
    a.add_argument("--out", default="data/results/reference_metrics.json")

    rep = sub.add_parser("report", help="Create Markdown report")
    rep.add_argument("--trials", required=True)
    rep.add_argument("--out", required=True)

    args = parser.parse_args()
    if args.cmd == "generate":
        config = load_config(args.config)
        stimuli = generate_stimuli(
            config.categories,
            config.benchmark.output_dir,
            config.benchmark.stimuli_per_category,
            config.benchmark.image_size,
        )
        print(f"Generated {len(stimuli)} stimuli")
    elif args.cmd == "run":
        config = load_config(args.config)
        metadata_path = config.benchmark.output_dir / "metadata.jsonl"
        if not metadata_path.exists():
            generate_stimuli(
                config.categories,
                config.benchmark.output_dir,
                config.benchmark.stimuli_per_category,
                config.benchmark.image_size,
            )
        stimuli = [Stimulus.model_validate(row) for row in read_jsonl(metadata_path)]
        if args.mode != "replay":
            raise SystemExit("Live mode requires selecting concrete provider clients. Replay mode is CI-safe.")
        clients = build_replay_clients(config, stimuli)
        if args.models:
            wanted = set(args.models)
            clients = [c for c in clients if c.model_id in wanted]
        trials_path = config.benchmark.results_dir / "reference_trials.csv"
        df = run_benchmark(stimuli, clients, trials_path)
        metrics = aggregate_metrics(df)
        write_metrics(metrics, config.benchmark.results_dir / "reference_metrics.json")
        print(json.dumps(metrics, indent=2))
    elif args.cmd == "analyze":
        trials = pd.read_csv(args.trials)
        metrics = aggregate_metrics(trials)
        write_metrics(metrics, args.out)
        print(json.dumps(metrics, indent=2))
    elif args.cmd == "report":
        create_markdown_report(args.trials, args.out)
        print(f"Wrote report to {args.out}")

if __name__ == "__main__":
    main()
