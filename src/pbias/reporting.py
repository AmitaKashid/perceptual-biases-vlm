from __future__ import annotations

from pathlib import Path

import pandas as pd

from pbias.analysis import aggregate_metrics
from pbias.scoring import score_trials


def create_markdown_report(trials_path: str | Path, out_path: str | Path) -> str:
    trials = pd.read_csv(trials_path)
    scored = score_trials(trials)
    metrics = aggregate_metrics(trials)
    failure_examples = _failure_examples(scored)

    lines = [
        "# Perceptual Biases in Vision-Language Models — Benchmark Report",
        "",
        "## Summary",
        "",
        f"- Total trials: **{metrics['total_trials']:,}**",
        f"- Stimuli: **{metrics['stimuli']}**",
        f"- Models: **{metrics['models']}**",
        f"- Prompt paraphrases: **{metrics['prompt_paraphrases']}**",
        f"- Illusion susceptibility: **{metrics['illusion_susceptibility'] * 100:.1f}%**",
        f"- Ground-truth accuracy: **{metrics['ground_truth_accuracy'] * 100:.1f}%**",
        f"- Paraphrase consistency: **{metrics['paraphrase_consistency'] * 100:.1f}%**",
        f"- Systematic failure modes: **{metrics['failure_mode_count']}**",
        "",
        "## Model comparison",
        "",
        "| Model | Illusion susceptibility | Accuracy | Consistency |",
        "|---|---:|---:|---:|",
    ]
    for row in metrics["by_model"]:
        lines.append(
            f"| {row['model_display_name']} | {row['illusion_susceptibility'] * 100:.1f}% | "
            f"{row['ground_truth_accuracy'] * 100:.1f}% | {row['paraphrase_consistency'] * 100:.1f}% |"
        )
    lines.extend(["", "## Failure examples", ""])
    for example in failure_examples:
        lines.append(f"- **{example['failure_modes']}** on `{example['stimulus_id']}`: "
                     f"parsed `{example['parsed_answer']}`, ground truth `{example['ground_truth']}`.")
    report = "\n".join(lines) + "\n"
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report, encoding="utf-8")
    return report


def _failure_examples(scored: pd.DataFrame) -> list[dict]:
    bad = scored[scored["failure_modes"].fillna("").ne("")]
    return bad.head(10).to_dict(orient="records")
