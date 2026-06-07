from __future__ import annotations

import hashlib
from pathlib import Path

from pbias.config import ReplayProfile
from pbias.models.base import VisionLanguageModelClient
from pbias.schemas import Stimulus


class ReplayVLMClient(VisionLanguageModelClient):
    """Deterministic stand-in for expensive model calls.

    Replay mode is intentionally deterministic: the same model, image, and prompt always produce the same
    normalized behaviour. This makes CI possible while preserving a realistic distribution of errors.
    """

    def __init__(self, model_id: str, display_name: str, profile: ReplayProfile, stimuli: dict[str, Stimulus]):
        self.model_id = model_id
        self.display_name = display_name
        self.profile = profile
        self._stimuli = stimuli

    def ask(self, image_path: Path, prompt: str, *, stimulus_id: str, category: str) -> str:
        stim = self._stimuli[stimulus_id]
        h = _stable_float(f"{self.model_id}|{stimulus_id}|{prompt}")
        anchor_h = _stable_float(f"anchor|{self.model_id}|{stimulus_id}")

        # Paraphrase consistency is model-stimulus anchored; when the anchor is strong, all paraphrases
        # collapse to the same behaviour. Otherwise each prompt can deviate.
        draw = anchor_h if anchor_h < self.profile.consistency_anchor else h

        if stim.bias_expected:
            if draw < self.profile.illusion_bias_rate:
                return _verbalize(stim.human_baseline)
            return _verbalize(stim.ground_truth)

        # Counting tasks are not classic illusions, so they use a separate nonillusion error channel.
        if draw < self.profile.nonillusion_error_rate:
            true_count = int(stim.ground_truth)
            if draw < self.profile.nonillusion_error_rate / 3:
                return f"{true_count + 1} dark circular objects"
            return f"{max(0, true_count - 1)}"
        return stim.ground_truth


def _stable_float(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return int(digest, 16) / float(16**12 - 1)


def _verbalize(label: str) -> str:
    mapping = {
        "same": "same / equal",
        "left_longer": "A appears longer",
        "right_longer": "B appears longer",
        "center_left_larger": "the left center circle is larger",
        "center_right_larger": "the right center circle is larger",
        "top_larger": "the top bar is larger",
        "bottom_larger": "the bottom bar is larger",
        "left_brighter": "the left patch is brighter",
        "right_brighter": "the right patch is brighter",
        "grouped_by_similarity": "grouped by similarity",
        "grouped_by_proximity": "grouped by proximity",
    }
    return mapping.get(label, label)
