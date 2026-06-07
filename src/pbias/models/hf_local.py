from __future__ import annotations

from pathlib import Path

from pbias.models.base import VisionLanguageModelClient


class HuggingFaceVisionClient(VisionLanguageModelClient):
    """Local HuggingFace VLM adapter scaffold.

    The concrete chat template differs between Qwen2-VL, LLaVA, and other VLMs, so this class centralizes
    loading and leaves prompt formatting isolated. It is intentionally optional because local VLM inference can
    require a CUDA environment and model-specific processor packages.
    """

    def __init__(self, model_id: str, display_name: str | None = None, device_map: str = "auto"):
        self.model_id = model_id
        self.display_name = display_name or model_id
        self.device_map = device_map
        self._model = None
        self._processor = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        self._model = AutoModelForVision2Seq.from_pretrained(
            self.model_id,
            device_map=self.device_map,
            trust_remote_code=True,
        )

    def ask(self, image_path: Path, prompt: str, *, stimulus_id: str, category: str) -> str:
        raise NotImplementedError(
            "Local VLM prompt formatting is model-family specific. Use replay mode for CI, or implement "
            "a concrete Qwen/LLaVA chat-template subclass for your runtime environment."
        )
