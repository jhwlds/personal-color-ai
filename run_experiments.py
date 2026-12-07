#!/usr/bin/env python3
"""Additional experiments: brightness, CLIP prompts, model disagreement."""

from __future__ import annotations

import argparse
from datetime import datetime

from personal_color.data import evaluation_items, subset_fingerprint
from personal_color.eval import run_classifier_on_split
from personal_color.experiments.brightness import run_brightness_experiment
from personal_color.experiments.clip_prompts import evaluate_prompts_on_test
from personal_color.experiments.disagreement import disagreement_report
from personal_color.models import get_classifier


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--full", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-id", default=None)
    args = p.parse_args()

    limit = None if args.full else args.limit
    images, labels, indices = evaluation_items("test", limit=limit, seed=args.seed)
    fp = subset_fingerprint(indices, "test")
    run_id = args.run_id or f"experiments_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{fp}"

    print("CLIP prompt comparison (train selection, test eval)...")
    evaluate_prompts_on_test(limit=limit, seed=args.seed, run_id=run_id)

    clf = get_classifier("efficientnetv2s")
    print("Brightness sweep (EfficientNet)...")
    run_brightness_experiment(
        clf,
        images,
        labels,
        factors=[0.5, 0.75, 1.0, 1.25, 1.5],
        run_id=run_id,
        model_name="efficientnetv2s",
    )

    model_results = {}
    for key in ["efficientnetv2s", "clip_zero_shot", "gemma3_ollama"]:
        c = get_classifier(key)
        if not c.is_available():
            print(f"Skipping disagreement for {key}")
            continue
        _, _, rows = run_classifier_on_split(c, images, labels, indices)
        model_results[key] = rows

    if len(model_results) >= 2:
        print("Disagreement analysis...")
        disagreement_report(model_results, run_id, indices, labels)

    print(f"Done. See results/{run_id}/")


if __name__ == "__main__":
    main()