"""Gemma 3 vision classification via local Ollama HTTP API."""

from __future__ import annotations

import base64
import io
import json
import time
from typing import List, Optional

import requests
from PIL import Image

from personal_color.config import OLLAMA_URL, OLLAMA_VISION_MODEL, SEASONS
from personal_color.models.base import PredictionResult, SeasonClassifier

SYSTEM_HINT = (
    "You classify face photos into one of four personal color seasons: "
    "autumn, spring, summer, winter. Reply with JSON only: "
    '{"season": "<one of autumn|spring|summer|winter>", "confidence": 0.0-1.0}'
)


class GemmaOllamaClassifier(SeasonClassifier):
    name = "gemma3_ollama"

    def __init__(self, model: str = OLLAMA_VISION_MODEL, base_url: str = OLLAMA_URL):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._available: Optional[bool] = None
        self._load_error: Optional[str] = None

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            if r.status_code != 200:
                self._available = False
                self._load_error = f"Ollama API status {r.status_code}"
                return False
            names = {m.get("name", "") for m in r.json().get("models", [])}
            # Accept gemma3:4b or tags with same base name.
            found = any(self.model.split(":")[0] in n for n in names)
            if not found:
                self._available = False
                self._load_error = (
                    f"Model '{self.model}' not in Ollama. Installed: {sorted(names) or 'none'}. "
                    f"Try: ollama pull {self.model}"
                )
                return False
            self._available = True
            return True
        except requests.RequestException as e:
            self._available = False
            self._load_error = f"Ollama not reachable at {self.base_url}: {e}"
            return False

    def load(self) -> None:
        if not self.is_available():
            raise RuntimeError(self._load_error or "Gemma/Ollama unavailable")

    def _image_b64(self, image: Image.Image) -> str:
        buf = io.BytesIO()
        img = image.convert("RGB")
        img.thumbnail((512, 512))
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def predict(self, image: Image.Image) -> PredictionResult:
        t0 = time.perf_counter()
        if not self.is_available():
            elapsed = (time.perf_counter() - t0) * 1000
            return PredictionResult(
                season="",
                inference_ms=elapsed,
                error=self._load_error or "Ollama/Gemma unavailable",
            )
        try:
            payload = {
                "model": self.model,
                "stream": False,
                "format": "json",
                "messages": [
                    {"role": "system", "content": SYSTEM_HINT},
                    {
                        "role": "user",
                        "content": "Season for this face photo?",
                        "images": [self._image_b64(image)],
                    },
                ],
            }
            r = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=180,
            )
            r.raise_for_status()
            content = r.json().get("message", {}).get("content", "")
            data = json.loads(content)
            season = str(data.get("season", "")).lower().strip()
            conf = float(data.get("confidence", 0.25))
            if season not in SEASONS:
                season = self._parse_season_fallback(content)
            elapsed = (time.perf_counter() - t0) * 1000
            prob_map = {s: 0.0 for s in SEASONS}
            if season in SEASONS:
                prob_map[season] = conf
                rest = (1.0 - conf) / (len(SEASONS) - 1) if len(SEASONS) > 1 else 0.0
                for s in SEASONS:
                    if s != season:
                        prob_map[s] = rest
            return PredictionResult(
                season=season if season in SEASONS else "",
                probabilities=prob_map,
                inference_ms=elapsed,
                error=None if season in SEASONS else f"Unparseable response: {content[:200]}",
            )
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return PredictionResult(season="", inference_ms=elapsed, error=str(e))

    @staticmethod
    def _parse_season_fallback(text: str) -> str:
        low = text.lower()
        for s in SEASONS:
            if s in low:
                return s
        return ""