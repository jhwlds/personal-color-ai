"""Brightness perturbation experiment on test images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageEnhance

from personal_color.config import RESULTS_DIR, SEASONS
from personal_color.eval import compute_metrics
from personal_color.models.base import SeasonClassifier


def adjust_brightness(image: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(image).enhance(factor)


def run_brightness_experiment(
    classifier: SeasonClassifier,
    images: List[Image.Image],
    y_true: List[str],
    factors: List[float],
    run_id: str,
    model_name: str,
) -> Dict:
    classifier.load()
    results = {}
    for factor in factors:
        y_pred = []
        times = []
        for img in images:
            adj = adjust_brightness(img, factor)
            pr = classifier.predict(adj)
            y_pred.append(pr.season if not pr.error else "")
            times.append(pr.inference_ms)
        metrics = compute_metrics(y_true, y_pred, times)
        results[str(factor)] = metrics

    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}_brightness.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"factors": factors, "results": results}, f, indent=2)
    return results