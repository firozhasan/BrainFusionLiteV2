import json
import h5py
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset
from pathlib import Path
from tqdm import tqdm


DATA_DIR   = Path("./brats2020/BraTS2020_training_data/content/data")
CACHE_FILE = Path("./brats2020/best_slices.json")
META_CSV   = Path("./brats2020/metadata.csv")

# Segmentation-free slice cache (see Section III-B correction in the paper):
# CACHE_FILE above is built from expert tumor masks (mask_tumor_pixels), which
# are not available before classification in a real diagnostic workflow.
# CACHE_FILE_NO_MASK is built purely from raw image intensities
# (brain_tissue_pixels) and never touches the mask.
CACHE_FILE_NO_MASK = Path("./brats2020/best_slices_no_mask.json")

IMG_SIZE   = 224

# All-metadata (retrospective): includes Survival_days and Extent_of_Resection
# (res_GTR/res_STR/res_NA), both of which are only known AFTER treatment and
# therefore leak outcome/post-surgical information into what is framed as a
# pre-treatment grading task. Kept for retrospective/oracle comparison only —
# not a deployable feature set. See BrainFusionLite_Paper.md, "Data Leakage
# and Clinical Validity" section.
META_COLS  = ["Age_norm", "Survival_days", "res_GTR", "res_STR", "res_NA", "metadata_missing"]

# Clinically valid (inference-time) metadata: only patient age is known at
# the point an initial MRI would be graded, before surgery/resection and
# without knowledge of eventual survival. This is the feature set used for
# all "clinically valid" / "proposed fusion" results in the paper.
META_COLS_CLINICAL = ["Age_norm"]


# ---------------------------------------------------------------------------
# Image pipeline helpers
# ---------------------------------------------------------------------------

def _h5_path(volume_id: int, slice_idx: int) -> Path:
    return DATA_DIR / f"volume_{volume_id}_slice_{slice_idx}.h5"


def load_image_tensor(volume_id: int, slice_idx: int) -> np.ndarray:
    path = _h5_path(volume_id, slice_idx)
    with h5py.File(path, "r") as f:
        img = f["image"][:]          # (240, 240, 4)  already normalized

    img = img.transpose(2, 0, 1).astype(np.float32)   # → (4, 240, 240)

    # Resize each channel to 224×224
    resized = np.stack([
        cv2.resize(img[c], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        for c in range(4)
    ], axis=0)                        # (4, 224, 224)
    return resized


def mask_tumor_pixels(volume_id: int, slice_idx: int) -> int:
    path = _h5_path(volume_id, slice_idx)
    with h5py.File(path, "r") as f:
        return int(f["mask"][:].sum())


def brain_tissue_pixels(volume_id: int, slice_idx: int, threshold: float = 0.01) -> int:
    """
    Segmentation-free proxy for slice informativeness. Counts foreground
    (non-background) pixels across all 4 MRI modalities, using ONLY the raw
    image intensities -- this never reads the expert tumor mask, unlike
    mask_tumor_pixels() above, so it can be computed identically at training
    time and at real deployment time, when no ground-truth segmentation
    exists. See build_slice_cache_no_mask() and the paper's Section III-B
    correction.
    """
    path = _h5_path(volume_id, slice_idx)
    with h5py.File(path, "r") as f:
        img = f["image"][:]   # (240, 240, 4), pre-normalized to [0,1] per modality
    return int((img > threshold).sum())


# ---------------------------------------------------------------------------
# Slice cache  (avoids scanning all 57K H5 files every epoch)
# ---------------------------------------------------------------------------

def build_slice_cache(cache_file: Path = CACHE_FILE) -> dict:
    meta_df = pd.read_csv(DATA_DIR / "meta_data.csv")
    volumes = sorted(meta_df["volume"].unique())
    print(f"Building best-slice cache for {len(volumes)} volumes...")

    cache, skipped = {}, []
    for vol in tqdm(volumes, unit="vol"):
        rows = meta_df[meta_df["volume"] == vol]
        best_pixels, best_slice = -1, -1
        for _, row in rows.iterrows():
            slc = int(row["slice"])
            if not _h5_path(vol, slc).exists():
                continue
            px = mask_tumor_pixels(vol, slc)
            if px > best_pixels:
                best_pixels = px
                best_slice  = slc
        if best_slice >= 0:
            cache[str(vol)] = {"best_slice": best_slice, "tumor_pixels": best_pixels}
        else:
            skipped.append(vol)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"Cached {len(cache)} volumes -> {cache_file}")
    if skipped:
        print(f"Skipped {len(skipped)} volumes")
    return cache


def load_slice_cache(cache_file: Path = CACHE_FILE) -> dict:
    with open(cache_file) as f:
        return json.load(f)


def build_slice_cache_no_mask(cache_file: Path = CACHE_FILE_NO_MASK) -> dict:
    """
    Segmentation-free counterpart to build_slice_cache(): selects, for each
    volume, the axial slice with the largest total brain-tissue footprint
    across all 4 modalities, WITHOUT ever consulting the expert tumor mask.
    This is what an automatic slice-selection step could compute at
    deployment time, when no ground-truth segmentation is available.
    """
    meta_df = pd.read_csv(DATA_DIR / "meta_data.csv")
    volumes = sorted(meta_df["volume"].unique())
    print(f"Building segmentation-free (mask-free) slice cache for {len(volumes)} volumes...")

    cache, skipped = {}, []
    for vol in tqdm(volumes, unit="vol"):
        rows = meta_df[meta_df["volume"] == vol]
        best_pixels, best_slice = -1, -1
        for _, row in rows.iterrows():
            slc = int(row["slice"])
            if not _h5_path(vol, slc).exists():
                continue
            px = brain_tissue_pixels(vol, slc)
            if px > best_pixels:
                best_pixels = px
                best_slice  = slc
        if best_slice >= 0:
            cache[str(vol)] = {"best_slice": best_slice, "brain_tissue_pixels": best_pixels}
        else:
            skipped.append(vol)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(cache, f, indent=2)
    print(f"Cached {len(cache)} volumes -> {cache_file}")
    if skipped:
        print(f"Skipped {len(skipped)} volumes")
    return cache


# ---------------------------------------------------------------------------
# Metadata pipeline
# ---------------------------------------------------------------------------

def build_metadata_table(out_csv: Path = META_CSV) -> pd.DataFrame:
    name_map = pd.read_csv(DATA_DIR / "name_mapping.csv")
    survival = pd.read_csv(DATA_DIR / "survival_info.csv")

    # volume_id is 1-indexed and maps to name_map row index (volume N → row N-1)
    name_map["volume_id"] = range(1, len(name_map) + 1)

    df = name_map.merge(survival,
                        left_on="BraTS_2020_subject_ID",
                        right_on="Brats20ID",
                        how="left")

    df["label"]               = (df["Grade"] == "HGG").astype(int)
    df["Age"]                 = df["Age"].fillna(df["Age"].median())
    df["Survival_days"]       = df["Survival_days"].fillna(-1)
    df["Extent_of_Resection"] = df["Extent_of_Resection"].fillna("NA")
    df["metadata_missing"]    = (df["Survival_days"] == -1).astype(int)
    df["Age_norm"]            = (df["Age"] - df["Age"].min()) / (df["Age"].max() - df["Age"].min())

    df = pd.get_dummies(df, columns=["Extent_of_Resection"], prefix="res")
    for col in ["res_GTR", "res_STR", "res_NA"]:
        if col not in df.columns:
            df[col] = 0

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Metadata saved -> {out_csv}  ({len(df)} rows)")
    print(df["label"].value_counts().rename({1: "HGG", 0: "LGG"}).to_string())
    return df


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class BraTSDataset(Dataset):
    """
    Returns:
        image    : FloatTensor [4, 224, 224]
        metadata : FloatTensor [6]
        label    : LongTensor  scalar  (1=HGG, 0=LGG)
    """

    def __init__(self, df: pd.DataFrame, slice_cache: dict, transform=None, meta_cols=None):
        self.df          = df.reset_index(drop=True)
        self.cache       = slice_cache
        self.transform   = transform
        self.meta_cols   = list(meta_cols) if meta_cols is not None else META_COLS

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row       = self.df.iloc[idx]
        volume_id = int(row["volume_id"])
        key       = str(volume_id)

        slice_idx = (self.cache[key]["best_slice"]
                     if key in self.cache else 77)   # fallback: mid-brain slice

        image    = torch.from_numpy(load_image_tensor(volume_id, slice_idx))
        if self.transform:
            image = self.transform(image)

        metadata = torch.tensor(
            row[self.meta_cols].values.astype(np.float32)
        )
        label    = torch.tensor(int(row["label"]), dtype=torch.long)
        return image, metadata, label


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def smoke_test(df: pd.DataFrame, cache: dict):
    print("\n--- Smoke test (first sample) ---")
    ds = BraTSDataset(df, slice_cache=cache)
    img, meta, label = ds[0]
    print(f"image    : shape={tuple(img.shape)}, dtype={img.dtype}, "
          f"min={img.min():.3f}, max={img.max():.3f}")
    print(f"metadata : {meta.numpy().round(3)}  (len={len(meta)})")
    print(f"label    : {label.item()}  ({'HGG' if label.item() == 1 else 'LGG'})")


def main():
    if not DATA_DIR.exists():
        print(f"ERROR: {DATA_DIR} not found. Run step1_download.py first.")
        return

    df    = pd.read_csv(META_CSV) if META_CSV.exists() else build_metadata_table()
    cache = load_slice_cache()    if CACHE_FILE.exists() else build_slice_cache()

    slices = [v["best_slice"] for v in cache.values()]
    print(f"Slice stats: min={min(slices)}, max={max(slices)}, mean={np.mean(slices):.1f}")

    smoke_test(df, cache)
    print("\nStage 2 complete. Proceed to stage3_model.py.")


if __name__ == "__main__":
    main()
