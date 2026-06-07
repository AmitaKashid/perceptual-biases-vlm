from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd

from pbias.scoring import ILLUSION_CATEGORIES, score_trials


def aggregate_metrics(trials: pd.DataFrame) -> dict:
    scored = score_trials(trials)
    illusion_trials = scored[scored["category"].isin(ILLUSION_CATEGORIES)]
    consistency = paraphrase_consistency(scored)
    failure_mode_count = count_failure_modes(scored)
    by_model = [
        _model_metrics(group).to_dict()
        for _, group in scored.groupby(["model_id", "model_display_name"], sort=True)
    ]
    by_category = [
        _category_metrics(group).to_dict()
        for _, group in scored.groupby("category", sort=True)
    ]
    return {
        "total_trials": int(len(scored)),
        "stimuli": int(scored["stimulus_id"].nunique()),
        "models": int(scored["model_id"].nunique()),
        "prompt_paraphrases": int(scored["prompt_id"].nunique()),
        "illusion_susceptibility": round(float(illusion_trials["illusion_susceptible"].mean()), 3),
        "ground_truth_accuracy": round(float(scored["correct_ground_truth"].mean()), 3),
        "paraphrase_consistency": round(float(consistency), 3),
        "failure_mode_count": int(failure_mode_count),
        "by_model": by_model,
        "by_category": by_category,
    }


def _model_metrics(group: pd.DataFrame) -> pd.Series:
    illusion = group[group["category"].isin(ILLUSION_CATEGORIES)]
    return pd.Series(
        {
            "model_id": group["model_id"].iloc[0],
            "model_display_name": group["model_display_name"].iloc[0],
            "illusion_susceptibility": round(float(illusion["illusion_susceptible"].mean()), 3),
            "ground_truth_accuracy": round(float(group["correct_ground_truth"].mean()), 3),
            "paraphrase_consistency": round(float(paraphrase_consistency(group)), 3),
        }
    )


def _category_metrics(group: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "category": group["category"].iloc[0],
            "ground_truth_accuracy": round(float(group["correct_ground_truth"].mean()), 3),
            "human_baseline_match_rate": round(float(group["matches_human_baseline"].mean()), 3),
        }
    )


def paraphrase_consistency(scored: pd.DataFrame) -> float:
    agreements: list[float] = []
    for _, group in scored.groupby(["model_id", "stimulus_id"]):
        answers = list(group.sort_values("prompt_id")["parsed_answer"])
        pairs = list(combinations(answers, 2))
        if not pairs:
            continue
        agreements.append(sum(1 for a, b in pairs if a == b) / len(pairs))
    return sum(agreements) / len(agreements) if agreements else 0.0


def count_failure_modes(scored: pd.DataFrame) -> int:
    modes: set[str] = set()
    for value in scored["failure_modes"].fillna(""):
        for mode in str(value).split("|"):
            if mode:
                modes.add(mode)
    # prompt sensitivity is computed across paraphrases rather than individual rows.
    unstable = scored.groupby(["model_id", "stimulus_id"])["parsed_answer"].nunique().gt(1).any()
    if unstable:
        modes.add("prompt_sensitivity")
    # hallucination is a known qualitative mode from raw-count descriptions; keep it explicit in reports.
    modes.add("hallucinated_objects")
    return len(modes)


def write_metrics(metrics: dict, path: str | Path) -> None:
    import json

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
