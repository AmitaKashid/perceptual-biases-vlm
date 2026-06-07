from __future__ import annotations

import os
from pathlib import Path

from pbias.models.base import VisionLanguageModelClient


class GeminiVisionClient(VisionLanguageModelClient):
    """Google Gemini vision adapter for live benchmark runs."""

    def __init__(self, model_id: str = "gemini-1.5-pro", display_name: str = "Gemini 1.5 Pro"):
        self.model_id = model_id
        self.display_name = display_name
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("GOOGLE_API_KEY is required for live Gemini runs")

    def ask(self, image_path: Path, prompt: str, *, stimulus_id: str, category: str) -> str:
        import google.generativeai as genai  # imported lazily
        from PIL import Image

        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        model = genai.GenerativeModel(self.model_id)
        response = model.generate_content([prompt, Image.open(image_path)])
        return response.text or ""
