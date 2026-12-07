"""Find test images where models disagree."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

from personal_color.config import RESULTS_DIR, SEASONS
from personal_color.models.base import SeasonClassifier


def disagreement_report(
    model_results: Dict[str, List[Dict]],
    run_id: str,
    indices: List[int],
    y_true: List[str],
) -> pd.DataFrame:
    """
    model_results: model_name -> list of prediction row dicts aligned with images.
    """
    rows = []
    n = len(y_true)
    for i in range(n):
        preds = {name: model_results[name][i].get("pred_season", "") for name in model_results}
        unique = {p for p in preds.values() if p}
        disagree = len(unique) > 1
        rows.append(
            {
                "index": indices[i],
                "true_season": y_true[i],
                "disagree": disagree,
                **{f"pred_{k}": v for k, v in preds.items()},
            }
        )
    df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "model_disagreement.csv", index=False)

    summary = {
        "n_images": n,
        "n_all_agree": int((~df["disagree"]).sum()),
        "n_disagree": int(df["disagree"].sum()),
        "pairwise": {},
    }
    names = list(model_results.keys())
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            pa = df[f"pred_{na}"]
            pb = df[f"pred_{nb}"]
            match = (pa == pb) & pa.astype(bool) & pb.astype(bool)
            summary["pairwise"][f"{na}_vs_{nb}"] = {
                "agreement_rate": float(match.sum() / max(1, n)),
            }
    with open(out_dir / "model_disagreement_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return df