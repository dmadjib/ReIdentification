import argparse
import os
from PIL import Image
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect IQA cache statistics.")
    parser.add_argument(
        "--path",
        default="iqa_cache.npy",
        help="Path to IQA cache .npy (dict saved with allow_pickle=True).",
    )
    args = parser.parse_args()

    cache = np.load(args.path, allow_pickle=True)
    if isinstance(cache, np.ndarray):
        try:
            cache = cache.item()
        except Exception as exc:
            raise SystemExit(f"Failed to read dict from {args.path}: {exc}") from exc

    if not isinstance(cache, dict):
        raise SystemExit(f"Unexpected cache type: {type(cache)}")

    values = np.array(list(cache.values()), dtype=float)
    if values.size == 0:
        raise SystemExit("Cache is empty.")

    # Identify min/max entries
    min_key = min(cache, key=cache.get)
    max_key = max(cache, key=cache.get)

    print(f"count: {values.size}")
    print(f"min: {values.min():.6f}")
    print(f"max: {values.max():.6f}")
    print(f"mean: {values.mean():.6f}")
    print(f"std: {values.std(ddof=0):.6f}")
    print(f"min_path: {min_key}")
    print(f"max_path: {max_key}")

    # Try to display images (best-effort)
    for label, path in (("min", min_key), ("max", max_key)):
        if not os.path.exists(path):
            print(f"[warn] {label} image not found: {path}")
            continue
        try:
            Image.open(path).show(title=f"IQA {label}")
        except Exception as exc:
            print(f"[warn] failed to display {label} image: {exc}")
    return 0


main()
