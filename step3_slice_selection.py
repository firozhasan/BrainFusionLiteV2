import json
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


DATA_DIR   = Path("./brats2020/BraTS2020_training_data/content/data")
CACHE_FILE = Path("./brats2020/best_slices.json")


def mask_tumor_pixels(h5_path: Path) -> int:
    with h5py.File(h5_path, "r") as f:
        mask = f["mask"][:]          # (240, 240, 3)
    return int(mask.sum())           # total tumor pixels across all 3 sub-regions


def find_best_slice_for_volume(volume_id: int, meta_df: pd.DataFrame) -> dict:
    rows = meta_df[meta_df["volume"] == volume_id]
    best_pixels, best_slice, best_path = -1, -1, None

    for _, row in rows.iterrows():
        rel_path = row["slice_path"].replace("/content/data", "")
        h5_path  = DATA_DIR / rel_path.lstrip("/")
        if not h5_path.exists():
            continue
        pixels = mask_tumor_pixels(h5_path)
        if pixels > best_pixels:
            best_pixels = pixels
            best_slice  = int(row["slice"])
            best_path   = str(h5_path)

    return {"volume": volume_id, "best_slice": best_slice,
            "tumor_pixels": best_pixels, "path": best_path}


def build_slice_cache(cache_file: Path = CACHE_FILE) -> dict:
    meta_df = pd.read_csv(DATA_DIR / "meta_data.csv")
    volumes = sorted(meta_df["volume"].unique())
    print(f"Building best-slice cache for {len(volumes)} volumes...")

    cache, skipped = {}, []
    for vol in tqdm(volumes, unit="vol"):
        try:
            result = find_best_slice_for_volume(vol, meta_df)
            if result["best_slice"] >= 0:
                cache[str(vol)] = result
            else:
                skipped.append(vol)
        except Exception as e:
            skipped.append(vol)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"Cached {len(cache)} volumes -> {cache_file}")
    if skipped:
        print(f"Skipped {len(skipped)} volumes: {skipped}")
    return cache


def load_slice_cache(cache_file: Path = CACHE_FILE) -> dict:
    with open(cache_file) as f:
        return json.load(f)


def summarise_cache(cache: dict):
    slices = [v["best_slice"]   for v in cache.values()]
    pixels = [v["tumor_pixels"] for v in cache.values()]
    print(f"\n--- Slice cache ({len(cache)} volumes) ---")
    print(f"Best slice index : min={min(slices)}, max={max(slices)}, mean={np.mean(slices):.1f}")
    print(f"Tumor pixels     : min={min(pixels)}, max={max(pixels)}, mean={np.mean(pixels):.1f}")


def main():
    if not DATA_DIR.exists():
        print(f"ERROR: {DATA_DIR} not found. Run step1_download.py first.")
        return

    if CACHE_FILE.exists():
        print(f"Cache already exists: {CACHE_FILE}. Loading...")
        cache = load_slice_cache()
    else:
        cache = build_slice_cache()

    summarise_cache(cache)
    print("\nProceed to Stage 2 preprocessing.")


if __name__ == "__main__":
    main()
