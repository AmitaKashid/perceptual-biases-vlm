from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class VisionLanguageModelClient(ABC):
    """Minimal interface shared by local, hosted, and replay model clients."""

    model_id: str
    display_name: str

    @abstractmethod
    def ask(self, image_path: Path, prompt: str, *, stimulus_id: str, category: str) -> str:
        raise NotImplementedError
