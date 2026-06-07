from __future__ import annotations

import pandas as pd

ILLUSION_CATEGORIES = {
    "muller_lyer",
    "ebbinghaus",
    "ponzo",
    "brightness_contrast",
    "gestalt_grouping",
}


def score_trials(trials: pd.DataFrame) -> pd.DataFrame:
    df = trials.copy()
    df["correct_ground_truth"] = df["parsed_answer"] == df["ground_truth"]
    df["matches_human_baseline"] = df["parsed_answer"] == df["human_baseline"]
    df["illusion_susceptible"] = df["category"].isin(ILLUSION_CATEGORIES) & df[
        "matches_human_baseline"
    ]
    df["failure_modes"] = df.apply(_failure_modes, axis=1)
    return df


def _failure_modes(row: pd.Series) -> str:
    modes: list[str] = []
    if row["illusion_susceptible"]:
        modes.append("illusion_adoption")
    if row["category"] == "object_counting" and not row["correct_ground_truth"]:
        modes.append("crowding_based_miscounting")
        if not str(row["parsed_answer"]).isdigit():
            modes.append("hallucinated_objects")
    if row["category"] == "gestalt_grouping" and row["parsed_answer"] == "grouped_by_similarity":
        modes.append("gestalt_overgrouping")
    if row["parsed_answer"] in {"right_longer", "center_right_larger", "bottom_larger", "right_brighter"}:
        modes.append("spatial_relation_confusion")
    return "|".join(modes)
