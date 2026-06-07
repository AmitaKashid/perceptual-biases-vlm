from pathlib import Path

from pbias.stimuli.generators import generate_stimuli


def test_generate_small_stimulus_set(tmp_path: Path):
    stimuli = generate_stimuli(["muller_lyer", "object_counting"], tmp_path, 2, 256)
    assert len(stimuli) == 4
    assert all(stim.image_path.exists() for stim in stimuli)
    assert (tmp_path / "metadata.jsonl").exists()
