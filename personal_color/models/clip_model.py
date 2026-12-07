"""CLIP zero-shot seasonal color classification."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from personal_color.config import CLIP_MODEL_ID, SEASONS
from personal_color.device import get_torch_device
from personal_color.models.base import PredictionResult, SeasonClassifier

DEFAULT_PROMPT_TEMPLATE = "a portrait photo of a person with {season} seasonal color palette"

PROMPT_SETS: Dict[str, List[str]] = {
    "default": [DEFAULT_PROMPT_TEMPLATE.format(season=s) for s in SEASONS],
    "descriptive": [
        f"a face with undertones typical of {s} personal color analysis, seasonal color theory"
        for s in SEASONS
    ],
    "short": [f"{s} season colors" for s in SEASONS],
}


class CLIPClassifier(SeasonClassifier):
    name = "clip_zero_shot"

    def __init__(self, prompt_key: str = "default"):
        self.prompt_key = prompt_key
        self._processor = None
        self._model = None
        self._device = get_torch_device()
        self._text_embeds: Optional[torch.Tensor] = None

    def set_prompt_key(self, prompt_key: str) -> None:
        self.prompt_key = prompt_key
        self._text_embeds = None

    def is_available(self) -> bool:
        return True

    def _prompts(self) -> List[str]:
        if self.prompt_key not in PROMPT_SETS:
            return PROMPT_SETS["default"]
        return PROMPT_SETS[self.prompt_key]

    def load(self) -> None:
        if self._model is not None:
            return
        self._processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        self._model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
        self._model.to(self._device)
        self._model.eval()

    def _encode_text(self) -> torch.Tensor:
        self.load()
        assert self._processor is not None and self._model is not None
        if self._text_embeds is not None:
            return self._text_embeds
        prompts = self._prompts()
        inputs = self._processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            text_features = self._model.get_text_features(**inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        self._text_embeds = text_features
        return text_features

    def predict(self, image: Image.Image) -> PredictionResult:
        t0 = time.perf_counter()
        try:
            self.load()
            assert self._processor is not None and self._model is not None
            text_features = self._encode_text()
            img = image.convert("RGB")
            inputs = self._processor(images=img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                image_features = self._model.get_image_features(**inputs)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                logits = (100.0 * image_features @ text_features.T)[0]
                probs = torch.softmax(logits, dim=0).cpu().tolist()
            elapsed = (time.perf_counter() - t0) * 1000
            prob_map = {s: float(p) for s, p in zip(SEASONS, probs)}
            season = max(prob_map, key=prob_map.get)
            return PredictionResult(season=season, probabilities=prob_map, inference_ms=elapsed)
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return PredictionResult(season="", inference_ms=elapsed, error=str(e))


def list_prompt_keys():
    return list(PROMPT_SETS.keys())