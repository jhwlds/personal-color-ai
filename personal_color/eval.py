"""Metrics, baselines, and result export."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from personal_color.config import RESULTS_DIR, SEASONS
from personal_color.models.base import PredictionResult, SeasonClassifier


def majority_baseline_accuracy(y_true: List[str]) -> Tuple[str, float]:
    counts = Counter(y_true)
    majority = counts.most_common(1)[0][0]
    acc = counts[majority] / len(y_true)
    return majority, acc


def per_class_accuracy(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for season in SEASONS:
        mask = [t == season for t in y_true]
        n = sum(mask)
        if n == 0:
            out[season] = float("nan")
            continue
        correct = sum(1 for t, p, m in zip(y_true, y_pred, mask) if m and p == t)
        out[season] = correct / n
    return out


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    inference_times_ms: List[float],
) -> Dict[str, Any]:
    valid = [(t, p, ms) for t, p, ms in zip(y_true, y_pred, inference_times_ms) if p]
    if not valid:
        return {"error": "no valid predictions"}
    yt, yp, times = zip(*valid)
    maj_class, maj_acc = majority_baseline_accuracy(list(yt))
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=SEASONS, average="macro", zero_division=0)),
        "per_class_accuracy": per_class_accuracy(list(yt), list(yp)),
        "majority_class": maj_class,
        "majority_baseline_accuracy": float(maj_acc),
        "n_samples": len(yt),
        "n_errors": sum(1 for t, p in zip(yt, yp) if t != p),
        "avg_inference_ms": float(np.mean(times)),
        "std_inference_ms": float(np.std(times)),
    }


def run_classifier_on_split(
    classifier: SeasonClassifier,
    images,
    y_true: List[str],
    indices: List[int],
) -> Tuple[List[str], List[float], List[Dict]]:
    preds: List[str] = []
    times: List[float] = []
    rows: List[Dict] = []
    if not classifier.is_available():
        raise RuntimeError(f"{classifier.name} is not available")
    classifier.load()
    for i, (img, label, idx) in enumerate(zip(images, y_true, indices)):
        result: PredictionResult = classifier.predict(img)
        pred = result.season if not result.error else ""
        preds.append(pred)
        times.append(result.inference_ms)
        rows.append(
            {
                "index": idx,
                "true_season": label,
                "pred_season": pred,
                "inference_ms": result.inference_ms,
                "error": result.error,
                "probabilities": result.probabilities,
            }
        )
    return preds, times, rows


def save_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    out_path: Path,
    title: str,
) -> None:
    valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p]
    if not valid_pairs:
        return
    yt, yp = zip(*valid_pairs)
    cm = confusion_matrix(list(yt), list(yp), labels=SEASONS)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=SEASONS,
        yticklabels=SEASONS,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_eval_bundle(
    model_name: str,
    metrics: Dict[str, Any],
    prediction_rows: List[Dict],
    y_true: List[str],
    y_pred: List[str],
    run_id: str,
    extra_meta: Optional[Dict] = None,
) -> Path:
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    prefix = run_dir / model_name

    pred_df = pd.json_normalize(prediction_rows)
    pred_df.to_csv(f"{prefix}_predictions.csv", index=False)

    meta = {"model": model_name, "metrics": metrics, **(extra_meta or {})}
    with open(f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    save_confusion_matrix(
        y_true,
        y_pred,
        Path(f"{prefix}_confusion_matrix.png"),
        title=f"{model_name} — confusion matrix",
    )
    return run_dir