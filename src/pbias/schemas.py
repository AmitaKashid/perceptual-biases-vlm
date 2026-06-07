from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Category = Literal[
    "muller_lyer",
    "ebbinghaus",
    "ponzo",
    "brightness_contrast",
    "gestalt_grouping",
    "object_counting",
]


class Stimulus(BaseModel):
    stimulus_id: str
    category: Category
    image_path: Path
    question_family: str
    ground_truth: str
    human_baseline: str
    bias_expected: bool
    attributes: dict[str, str | int | float | bool] = Field(default_factory=dict)


class PromptedTrial(BaseModel):
    trial_id: str
    model_id: str
    model_display_name: str
    stimulus_id: str
    category: Category
    prompt_id: int
    prompt: str
    image_path: Path
    ground_truth: str
    human_baseline: str
    raw_response: str
    parsed_answer: str
    latency_ms: int | None = None
    cost_usd: float | None = None


class TrialScore(BaseModel):
    trial_id: str
    model_id: str
    stimulus_id: str
    category: Category
    prompt_id: int
    parsed_answer: str
    ground_truth: str
    human_baseline: str
    correct_ground_truth: bool
    matches_human_baseline: bool
    illusion_susceptible: bool
    failure_modes: list[str] = Field(default_factory=list)
