"""Base interface for season classifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from PIL import Image


@dataclass
class PredictionResult:
    season: str
    probabilities: Dict[str, float] = field(default_factory=dict)
    inference_ms: float = 0.0
    error: Optional[str] = None


class SeasonClassifier(ABC):
    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        ...

    @abstractmethod
    def load(self) -> None:
        ...

    @abstractmethod
    def predict(self, image: Image.Image) -> PredictionResult:
        ...

    def predict_batch(self, images: List[Image.Image]) -> List[PredictionResult]:
        return [self.predict(img) for img in images]