"""EfficientNetV2-S armocromia classifier (menes000/armocromia-4-season-effnetv2s)."""

from __future__ import annotations

import time

import timm
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

from personal_color.config import EFFNET_REPO, SEASONS
from personal_color.device import get_torch_device
from personal_color.models.base import PredictionResult, SeasonClassifier

# Images are masked faces on black background in training; we apply the same spatial/normalization pipeline.
EFFNET_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def build_effnet_model():
    backbone = timm.create_model("tf_efficientnetv2_s", pretrained=False, num_classes=0)
    head = nn.Sequential(
        nn.Linear(backbone.num_features, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, len(SEASONS)),
    )
    model = nn.Sequential(backbone, head)
    path = hf_hub_download(EFFNET_REPO, "armocromia_4season_effnetv2s.pth")
    state = torch.load(path, map_location="cpu", weights_only=True)
    remapped = {
        ("1." + k[len("classifier.") :]) if k.startswith("classifier.") else ("0." + k): v
        for k, v in state.items()
    }
    model.load_state_dict(remapped)
    return model


class EfficientNetClassifier(SeasonClassifier):
    name = "efficientnetv2s"

    def __init__(self):
        self._model = None
        self._device = get_torch_device()

    def is_available(self) -> bool:
        return True

    def load(self) -> None:
        if self._model is not None:
            return
        self._model = build_effnet_model()
        self._model.to(self._device)
        self._model.eval()

    def predict(self, image: Image.Image) -> PredictionResult:
        self.load()
        assert self._model is not None
        t0 = time.perf_counter()
        try:
            img = image.convert("RGB")
            x = EFFNET_TRANSFORM(img).unsqueeze(0).to(self._device)
            with torch.no_grad():
                logits = self._model(x)[0]
                probs = torch.softmax(logits, dim=0).cpu().tolist()
            elapsed = (time.perf_counter() - t0) * 1000
            prob_map = {s: float(p) for s, p in zip(SEASONS, probs)}
            season = max(prob_map, key=prob_map.get)
            return PredictionResult(season=season, probabilities=prob_map, inference_ms=elapsed)
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return PredictionResult(
                season="",
                inference_ms=elapsed,
                error=str(e),
            )


def preprocess_for_effnet(image: Image.Image) -> Image.Image:
    """Square RGB; full masking is ideal but resize matches eval preprocessing."""
    return image.convert("RGB")