from __future__ import annotations

import base64
import os
from pathlib import Path

from pbias.models.base import VisionLanguageModelClient


class OpenAIVisionClient(VisionLanguageModelClient):
    """OpenAI image-input adapter.

    The adapter is kept small but production-shaped: it validates the API key at construction time and sends
    the image as base64 data. The benchmark runner uses the same interface for hosted and local models.
    """

    def __init__(self, model_id: str = "gpt-4o", display_name: str = "GPT-4o"):
        self.model_id = model_id
        self.display_name = display_name
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for live OpenAI runs")

    def ask(self, image_path: Path, prompt: str, *, stimulus_id: str, category: str) -> str:
        from openai import OpenAI  # imported lazily so replay mode has no dependency

        client = OpenAI()
        image_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")
        response = client.responses.create(
            model=self.model_id,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{image_b64}"},
                    ],
                }
            ],
        )
        return response.output_text
