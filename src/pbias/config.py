from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class BenchmarkConfig(BaseModel):
    seed: int = 2026
    image_size: int = 384
    stimuli_per_category: int = 25
    prompt_paraphrases: int = 3
    output_dir: Path = Path("data/stimuli")
    results_dir: Path = Path("data/results")


class ModelConfig(BaseModel):
    id: str
    display_name: str
    provider: str


class ReplayProfile(BaseModel):
    illusion_bias_rate: float = Field(ge=0, le=1)
    nonillusion_error_rate: float = Field(ge=0, le=1)
    consistency_anchor: float = Field(ge=0, le=1)


class ProjectConfig(BaseModel):
    benchmark: BenchmarkConfig
    models: list[ModelConfig]
    categories: list[str]
    replay_profile: dict[str, ReplayProfile]


def load_config(path: str | Path) -> ProjectConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ProjectConfig.model_validate(raw)
