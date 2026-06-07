from pathlib import Path

from pbias.config import ReplayProfile
from pbias.models.replay import ReplayVLMClient
from pbias.runner import run_benchmark
from pbias.stimuli.generators import generate_stimuli


def test_runner_executes_trials(tmp_path: Path):
    stimuli = generate_stimuli(["muller_lyer"], tmp_path / "stimuli", 1, 256)
    client = ReplayVLMClient(
        "mock-vlm",
        "Mock VLM",
        ReplayProfile(illusion_bias_rate=0.5, nonillusion_error_rate=0.1, consistency_anchor=0.8),
        {s.stimulus_id: s for s in stimuli},
    )
    out = tmp_path / "trials.csv"
    df = run_benchmark(stimuli, [client], out)
    assert len(df) == 3
    assert out.exists()
