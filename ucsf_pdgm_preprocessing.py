"""
ucsf_pdgm_preprocessing.py -- Preprocesses the UCSF-PDGM external cohort
(Kaggle mirror: usmansadiqcs/ucsf-pdgm-v3-dataset) into the same
segmentation-free, 2-channel (FLAIR + T1ce) tensor format used by
brats_2channel_control.py, for genuine external validation (Section VI-I).

This cohort distributes only FLAIR, T1c (contrast-enhanced), and tumor
segmentation per subject -- no native T1 or T2 -- which is why the BraTS
side of the comparison is a matched 2-channel control rather than the
paper's full 4-channel deployable model (brats_2channel_control.py).

Slice selection replicates Section III-C's segmentation-free rule exactly
(largest cross-modality foreground footprint, raw intensities only, no
mask): s* = argmax_k sum_m ||I_m(:,:,k) > tau||_1, tau=0.01, computed after
the same per-slice, per-modality z-score normalization empirically verified
against this pipeline's own cached BraTS tensors (mean 0, unbounded range;
NOT a min-max-to-[0,1] scheme, despite an inaccurate comment elsewhere in
this codebase). Age is normalized with the BraTS-fitted Age_min/Age_max
(18.975 / 86.652, from metadata_age_corrected.csv) rather than refit on
this external cohort, since a deployed model would apply its own fixed
normalization to any new patient.

WHO CNS Grade (2021 scheme, values 1-4) is mapped to the binary HGG/LGG
label this pipeline uses throughout: Grade 3-4 -> HGG (1), Grade 2 -> LGG
(0). Grade 1 (rare, most-benign) subjects are excluded as neither HGG nor
LGG in this cohort's own grading scheme conventions; none were observed in
this dataset's metadata at the time of writing.

Output: brats2020/results/ucsf_pdgm_processed.npz (images, ages, labels,
subject IDs) -- built once, cached, so the external validation script
(external_validation_ucsf_pdgm.py) does not need to re-run this each time.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
import nibabel as nib

sys.stdout.reconfigure(line_buffering=True)

RAW_DIR = Path("./external_validation/ucsf_pdgm_raw")
OUT_FILE = Path("./brats2020/results/ucsf_pdgm_processed.npz")
IMG_SIZE = 224
FG_THRESHOLD = 0.01
AGE_MIN, AGE_MAX = 18.975, 86.652  # fitted on BraTS 2020 training data, reused as-is


def find_file(subject_dir: Path, pattern: str):
    # Kaggle's mirror nests each real file one level inside a same-named
    # directory (e.g. ".../X_FLAIR_bias.nii/" is a directory containing the
    # actual "X_FLAIR_bias.nii" file) -- rglob matches both by name, so we
    # must filter to real files explicitly or we pick up the directory.
    matches = [p for p in subject_dir.rglob(pattern) if p.is_file()]
    return matches[0] if matches else None


def zscore_slice(slice_2d: np.ndarray) -> np.ndarray:
    mean, std = slice_2d.mean(), slice_2d.std()
    if std < 1e-8:
        return np.zeros_like(slice_2d)
    return (slice_2d - mean) / std


def select_best_slice(flair_vol: np.ndarray, t1c_vol: np.ndarray) -> int:
    """Segmentation-free selection: largest cross-modality foreground footprint."""
    n_slices = flair_vol.shape[2]
    best_idx, best_count = 0, -1
    for k in range(n_slices):
        f = zscore_slice(flair_vol[:, :, k])
        t = zscore_slice(t1c_vol[:, :, k])
        count = int((f > FG_THRESHOLD).sum() + (t > FG_THRESHOLD).sum())
        if count > best_count:
            best_count, best_idx = count, k
    return best_idx


def process_subject(subject_id: str, root: Path):
    dir_matches = [p for p in root.rglob(f"*{subject_id}_nifti") if p.is_dir()]
    if not dir_matches:
        return None
    subj_dir = dir_matches[0]
    flair_path = find_file(subj_dir, f"*{subject_id}_FLAIR_bias.nii")
    t1c_path = (find_file(subj_dir, f"*{subject_id}_T1gad_bias.nii")
                or find_file(subj_dir, f"*{subject_id}_T1c_bias.nii"))
    if flair_path is None or t1c_path is None:
        return None

    flair_vol = nib.load(str(flair_path)).get_fdata()
    t1c_vol = nib.load(str(t1c_path)).get_fdata()
    if flair_vol.shape != t1c_vol.shape:
        return None

    best_k = select_best_slice(flair_vol, t1c_vol)
    flair_slice = zscore_slice(flair_vol[:, :, best_k]).astype(np.float32)
    t1c_slice = zscore_slice(t1c_vol[:, :, best_k]).astype(np.float32)

    flair_resized = cv2.resize(flair_slice, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    t1c_resized = cv2.resize(t1c_slice, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img = np.stack([flair_resized, t1c_resized], axis=0)  # [2, 224, 224], channel order matches [FLAIR, T1ce]
    return img, best_k


def main():
    meta_path = RAW_DIR / "UCSF-PDGM-metadata.csv"
    df = pd.read_csv(meta_path)
    print(f"Metadata rows: {len(df)}", flush=True)

    df = df[df["WHO CNS Grade"].isin([2, 3, 4])].reset_index(drop=True)
    df["label"] = (df["WHO CNS Grade"] >= 3).astype(int)  # 1=HGG, 0=LGG, matches this pipeline's convention
    print(f"After grade filter (2/3/4): {len(df)}  "
          f"(HGG={int(df['label'].sum())}, LGG={int((df['label']==0).sum())})", flush=True)

    images, ages, labels, ids, best_slices = [], [], [], [], []
    skipped = []
    for i, row in df.iterrows():
        subject_id = row["ID"]  # metadata uses 3-digit IDs (e.g. UCSF-PDGM-004);
        # the imaging file tree zero-pads to 4 digits (UCSF-PDGM-0004_nifti) --
        # reconcile here rather than assume the two ID schemes match.
        num_part = subject_id.split("-")[-1]
        file_subject_id = f"UCSF-PDGM-{int(num_part):04d}"
        result = process_subject(file_subject_id, RAW_DIR)
        if result is None:
            skipped.append(subject_id)
            continue
        img, best_k = result
        images.append(img)
        age_norm = (row["Age at MRI"] - AGE_MIN) / (AGE_MAX - AGE_MIN)
        ages.append(age_norm)
        labels.append(int(row["label"]))
        ids.append(subject_id)
        best_slices.append(best_k)
        if len(images) % 25 == 0:
            print(f"  Processed {len(images)}/{len(df)} (skipped so far: {len(skipped)})", flush=True)

    print(f"\nDone: {len(images)} subjects processed, {len(skipped)} skipped "
          f"(missing files).", flush=True)
    if skipped:
        print(f"  Skipped IDs (first 20): {skipped[:20]}", flush=True)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_FILE,
        images=np.stack(images).astype(np.float32),
        ages=np.array(ages, dtype=np.float32),
        labels=np.array(labels, dtype=np.int64),
        ids=np.array(ids),
        best_slices=np.array(best_slices),
    )
    print(f"Saved -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
