from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from pbias.config import ProjectConfig
from pbias.models.base import VisionLanguageModelClient
from pbias.models.replay import ReplayVLMClient
from pbias.parsing import normalize_answer
from pbias.prompts import prompts_for
from pbias.schemas import PromptedTrial, Stimulus


def build_replay_clients(config: ProjectConfig, stimuli: list[Stimulus]) -> list[VisionLanguageModelClient]:
    stim_lookup = {s.stimulus_id: s for s in stimuli}
    clients: list[VisionLanguageModelClient] = []
    for model in config.models:
        profile = config.replay_profile[model.id]
        clients.append(ReplayVLMClient(model.id, model.display_name, profile, stim_lookup))
    return clients


def run_benchmark(
    stimuli: list[Stimulus],
    clients: list[VisionLanguageModelClient],
    output_path: str | Path,
) -> pd.DataFrame:
    rows: list[dict] = []
    for client in tqdm(clients, desc="models"):
        for stim in stimuli:
            for prompt_id, prompt in enumerate(prompts_for(stim), start=1):
                started = time.perf_counter()
                raw = client.ask(stim.image_path, prompt, stimulus_id=stim.stimulus_id, category=stim.category)
                latency_ms = int((time.perf_counter() - started) * 1000)
                parsed = normalize_answer(raw)
                trial = PromptedTrial(
                    trial_id=f"{client.model_id}:{stim.stimulus_id}:p{prompt_id}",
                    model_id=client.model_id,
                    model_display_name=client.display_name,
                    stimulus_id=stim.stimulus_id,
                    category=stim.category,
                    prompt_id=prompt_id,
                    prompt=prompt,
                    image_path=stim.image_path,
                    ground_truth=stim.ground_truth,
                    human_baseline=stim.human_baseline,
                    raw_response=raw,
                    parsed_answer=parsed,
                    latency_ms=latency_ms,
                    cost_usd=None,
                )
                rows.append(trial.model_dump(mode="json"))
    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
