"""Load dataset from Hugging Face cache and build evaluation subsets."""

from __future__ import annotations

import hashlib
from typing import List, Optional, Tuple

import numpy as np
from datasets import load_dataset
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

from personal_color.config import DATASET_ID, SEASONS, SUBTYPE_TO_SEASON


def subtype_names_from_dataset(split: str = "test"):
    ds = load_dataset(DATASET_ID, split=split)
    return list(ds.features["label"].names)


def label_index_to_season(label_idx: int, subtype_names: List[str]) -> str:
    return subtype_names[label_idx].split("_")[0]


def load_split(split: str = "test"):
    return load_dataset(DATASET_ID, split=split)


def seasons_from_labels(label_indices, subtype_names: List[str]) -> List[str]:
    return [label_index_to_season(i, subtype_names) for i in label_indices]


def stratified_subset_indices(
    y_seasons: List[str],
    n: int,
    seed: int = 42,
) -> List[int]:
    """Reproducible stratified sample; n capped at len(y_seasons)."""
    n = min(n, len(y_seasons))
    if n == len(y_seasons):
        return list(range(n))
    label_to_id = {s: i for i, s in enumerate(SEASONS)}
    y = np.array([label_to_id[s] for s in y_seasons])
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
    idx, _ = next(splitter.split(np.zeros(len(y)), y))
    return sorted(idx.tolist())


def evaluation_items(
    split: str = "test",
    limit: Optional[int] = None,
    stratified: bool = True,
    seed: int = 42,
) -> Tuple[List[Image.Image], List[str], List[int]]:
    """
    Returns (images, season_labels, original_indices).
    limit=None means all rows in split.
    """
    ds = load_split(split)
    subtype_names = subtype_names_from_dataset(split)
    all_seasons = seasons_from_labels(ds["label"], subtype_names)

    if limit is None or limit >= len(ds):
        indices = list(range(len(ds)))
    elif stratified:
        indices = stratified_subset_indices(all_seasons, limit, seed=seed)
    else:
        indices = list(range(limit))

    images = [ds[i]["image"].convert("RGB") for i in indices]
    labels = [all_seasons[i] for i in indices]
    return images, labels, indices


def subset_fingerprint(indices: List[int], split: str) -> str:
    raw = f"{split}:{','.join(map(str, indices))}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]