import pandas as pd

from pbias.analysis import aggregate_metrics, paraphrase_consistency
from pbias.scoring import score_trials


def test_score_illusion_adoption():
    df = pd.DataFrame([
        {
            "trial_id": "t1",
            "model_id": "m",
            "model_display_name": "M",
            "stimulus_id": "s",
            "category": "muller_lyer",
            "prompt_id": 1,
            "parsed_answer": "left_longer",
            "ground_truth": "same",
            "human_baseline": "left_longer",
        }
    ])
    scored = score_trials(df)
    assert bool(scored.loc[0, "illusion_susceptible"])


def test_paraphrase_consistency_pairwise():
    df = pd.DataFrame([
        {"model_id": "m", "stimulus_id": "s", "prompt_id": 1, "parsed_answer": "same"},
        {"model_id": "m", "stimulus_id": "s", "prompt_id": 2, "parsed_answer": "same"},
        {"model_id": "m", "stimulus_id": "s", "prompt_id": 3, "parsed_answer": "left_longer"},
    ])
    assert round(paraphrase_consistency(df), 3) == 0.333


def test_aggregate_metrics_minimal():
    df = pd.DataFrame([
        {
            "trial_id": "t1",
            "model_id": "m",
            "model_display_name": "M",
            "stimulus_id": "s",
            "category": "muller_lyer",
            "prompt_id": 1,
            "parsed_answer": "same",
            "ground_truth": "same",
            "human_baseline": "left_longer",
        }
    ])
    metrics = aggregate_metrics(df)
    assert metrics["total_trials"] == 1
    assert metrics["ground_truth_accuracy"] == 1.0
