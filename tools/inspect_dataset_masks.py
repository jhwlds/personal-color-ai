#!/usr/bin/env python3
"""Summarize mask layout in cached Armocromia test images (read-only)."""

from collections import Counter
from datasets import load_dataset
import numpy as np

def main():
    ds = load_dataset("menes000/armocromia-12-season", split="test")
    ratios = []
    widths = Counter()
    for i in range(len(ds)):
        img = ds[i]["image"].convert("RGB")
        widths[img.size[0]] += 1
        arr = np.array(img)
        black = (arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)
        ratios.append(1.0 - black.mean())
    print(f"Images: {len(ds)}")
    print(f"Sizes (width): {dict(widths)}")
    print(f"Non-black pixel ratio — min={min(ratios):.3f} max={max(ratios):.3f} mean={np.mean(ratios):.3f}")
    print("Source masks: FACER face parsing + human correction, bbox to 224 (Deep Armocromia README).")


if __name__ == "__main__":
    main()