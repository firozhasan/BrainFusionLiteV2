"""
multislice_aggregation_probe.py — A cheap, real feasibility probe for the
peer-review action item "Consider multi-slice aggregation, 2.5D input,
lightweight 3D CNNs, or slice-attention/MIL," responding to the concern
that a single axial slice per subject can miss infiltrative margins,
necrosis, non-enhancing tumor, and edema extent visible on other slices.

A full 3D CNN or learned MIL redesign is a substantial architecture and
retraining project, disproportionate to what "consider" asks for as a
first step. This script instead asks the cheapest real version of the
question: using the ALREADY-TRAINED single-slice corrected-age checkpoints
(no retraining), does averaging predicted probabilities across the best
slice AND its two immediate axial neighbors (best_slice-1, best_slice+1;
clamped at the volume boundary) -- a minimal, MIL-style "mean pooling over
a small slice neighborhood" -- change pooled AUC relative to the single
best slice alone?

This is a probe, not a proposed architecture: it tells us whether nearby
slices carry complementary or redundant information for this task using
the model as already trained, which is informative regardless of the
answer. A learned multi-slice or 3D approach (retrained from scratch to
use volumetric input, e.g. Section III-C/D) remains future work either way
and is discussed as such (Section VII-C).

Results saved to brats2020/results/multislice_aggregation_results.json.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score

from stage2_preprocessing import (
    load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL,
    load_image_tensor,
)
from stage3_model import BrainFusionLiteV2

RESULTS_DIR = Path("./brats2020/results")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
CKPT_DIR = Path("./brats2020/checkpoints/seed42/BrainFusionLiteV2_corrected_age_seg.-free_deployable")
N_SLICES_PER_VOLUME = 155


@torch.no_grad()
def infer_probs_for_neighborhood(model, volume_id, best_slice, age_norm, device):
    """Returns (prob_single, prob_averaged_3) for one subject."""
    slice_ids = sorted({max(0, best_slice - 1), best_slice, min(N_SLICES_PER_VOLUME - 1, best_slice + 1)})
    imgs = torch.stack([torch.from_numpy(load_image_tensor(volume_id, s)) for s in slice_ids]).to(device)
    meta = torch.tensor([[age_norm]] * len(slice_ids), dtype=torch.float32).to(device)
    logits = model(imgs, meta)
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
    single_idx = slice_ids.index(best_slice)
    return float(probs[single_idx]), float(probs.mean())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)

    labels_all = df["label"].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_idx, single_probs, avg3_probs, all_labels = [], [], [], []
    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(df)), labels_all), 1):
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()

        for i in val_idx:
            row = df.iloc[i]
            volume_id = int(row["volume_id"])
            key = str(volume_id)
            best_slice = cache[key]["best_slice"] if key in cache else 77
            p_single, p_avg3 = infer_probs_for_neighborhood(
                model, volume_id, best_slice, float(row["Age_norm"]), device)
            all_idx.append(i)
            single_probs.append(p_single)
            avg3_probs.append(p_avg3)
            all_labels.append(int(row["label"]))
        print(f"  Fold {fold}: n={len(val_idx)} done", flush=True)

    order = np.argsort(all_idx)
    labels_sorted = np.array(all_labels)[order]
    single_sorted = np.array(single_probs)[order]
    avg3_sorted = np.array(avg3_probs)[order]

    auc_single = roc_auc_score(labels_sorted, single_sorted)
    auc_avg3 = roc_auc_score(labels_sorted, avg3_sorted)
    acc_single = accuracy_score(labels_sorted, (single_sorted >= 0.5).astype(int))
    acc_avg3 = accuracy_score(labels_sorted, (avg3_sorted >= 0.5).astype(int))

    print(f"\nPooled AUC, single best slice        = {auc_single:.4f}  (acc={acc_single:.4f})")
    print(f"Pooled AUC, 3-slice neighborhood mean = {auc_avg3:.4f}  (acc={acc_avg3:.4f})")

    results = {
        "n": int(len(labels_sorted)),
        "auc_single_slice": float(auc_single), "acc_single_slice": float(acc_single),
        "auc_3slice_mean": float(auc_avg3), "acc_3slice_mean": float(acc_avg3),
        "delta_auc": float(auc_avg3 - auc_single),
    }
    out_file = RESULTS_DIR / "multislice_aggregation_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
