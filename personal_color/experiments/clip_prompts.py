"""Compare CLIP prompt templates; tune on train split, report on test."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from personal_color.config import RESULTS_DIR
from personal_color.data import evaluation_items
from personal_color.eval import compute_metrics, run_classifier_on_split
from personal_color.models.clip_model import CLIPClassifier, PROMPT_SETS, list_prompt_keys


def select_best_prompt_on_train(
    n_train: int = 64,
    seed: int = 42,
) -> str:
    images, labels, _ = evaluation_items(split="train", limit=n_train, stratified=True, seed=seed)
    best_key = "default"
    best_f1 = -1.0
    for key in list_prompt_keys():
        clf = CLIPClassifier(prompt_key=key)
        clf.load()
        y_pred, times, _ = run_classifier_on_split(clf, images, labels, list(range(len(images))))
        m = compute_metrics(labels, y_pred, times)
        if m.get("macro_f1", 0) > best_f1:
            best_f1 = m["macro_f1"]
            best_key = key
    return best_key


def evaluate_prompts_on_test(
    limit: int = None,
    seed: int = 42,
    run_id: str = "experiments_prompts",
) -> Dict:
    images, labels, indices = evaluation_items(split="test", limit=limit, stratified=True, seed=seed)
    train_pick = select_best_prompt_on_train()
    report = {"selected_on_train": train_pick, "per_prompt": {}}
    for key in list_prompt_keys():
        clf = CLIPClassifier(prompt_key=key)
        y_pred, times, rows = run_classifier_on_split(clf, images, labels, indices)
        report["per_prompt"][key] = compute_metrics(labels, y_pred, times)

    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "clip_prompt_comparison.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report