#!/usr/bin/env python3
"""Evaluate season classifiers on the armocromia test split."""

from __future__ import annotations

import argparse
import json
from datetime import datetime

from personal_color.config import RESULTS_DIR
from personal_color.data import evaluation_items, subset_fingerprint
from personal_color.device import device_label, get_torch_device
from personal_color.eval import (
    compute_metrics,
    run_classifier_on_split,
    save_eval_bundle,
)
from personal_color.models import MODEL_REGISTRY, get_classifier


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate personal color models")
    p.add_argument(
        "--models",
        nargs="+",
        default=["efficientnetv2s", "clip_zero_shot", "gemma3_ollama"],
        choices=list(MODEL_REGISTRY.keys()),
    )
    p.add_argument("--limit", type=int, default=8, help="Number of test images (None = all)")
    p.add_argument("--full", action="store_true", help="Use full 912-image test set")
    p.add_argument("--no-stratified", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--skip-unavailable", action="store_true", default=True)
    return p.parse_args()


def main():
    args = parse_args()
    limit = None if args.full else args.limit
    stratified = not args.no_stratified

    images, labels, indices = evaluation_items(
        split="test", limit=limit, stratified=stratified, seed=args.seed
    )
    fp = subset_fingerprint(indices, "test")
    run_id = args.run_id or f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{fp}"

    dev = get_torch_device()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": run_id,
        "n_images": len(images),
        "indices_fingerprint": fp,
        "device": device_label(dev),
        "models": {},
    }

    for model_key in args.models:
        clf = get_classifier(model_key)
        if not clf.is_available():
            msg = getattr(clf, "_load_error", f"{model_key} unavailable")
            print(f"[SKIP] {model_key}: {msg}")
            summary["models"][model_key] = {"status": "unavailable", "error": msg}
            continue
        print(f"Evaluating {model_key} on {len(images)} images ({dev})...")
        try:
            y_pred, times, rows = run_classifier_on_split(clf, images, labels, indices)
            metrics = compute_metrics(labels, y_pred, times)
            save_eval_bundle(
                model_key,
                metrics,
                rows,
                labels,
                y_pred,
                run_id,
                extra_meta={"device": device_label(dev), "indices": indices},
            )
            summary["models"][model_key] = {"status": "ok", **metrics}
            print(
                f"  accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
                f"avg_ms={metrics['avg_inference_ms']:.1f}"
            )
        except Exception as e:
            print(f"[FAIL] {model_key}: {e}")
            summary["models"][model_key] = {"status": "error", "error": str(e)}

    summary_path = RESULTS_DIR / run_id / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved under {RESULTS_DIR / run_id}")


if __name__ == "__main__":
    main()