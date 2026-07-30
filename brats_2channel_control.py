"""
brats_2channel_control.py -- Trains BrainFusionLiteV2 restricted to the two
MRI channels distributed by the external UCSF-PDGM validation cohort
(FLAIR + T1ce, channel indices 0 and 2 in this pipeline's fixed ordering
[FLAIR, T1, T1ce, T2]; see modality_ablation_retrain.py), rather than the
full 4-channel input used everywhere else in this paper.

Why this exists: the external cohort (Section VI-I) does not distribute
native T1 or T2 in the Kaggle mirror used, so the full 4-channel
BrainFusionLiteV2 checkpoint cannot be evaluated on it without a channel
mismatch. Running the external cohort through a model that was trained on
4 channels but fed only 2 (zero-padded) would not be a fair test of either
model. Instead, this script trains a genuinely new control -- same
architecture, same protocol, same corrected-age metadata, segmentation-free
slices -- restricted to exactly the 2 channels both cohorts can provide, so
the BraTS-side and external-side numbers are a fair, apples-to-apples
comparison.

Segmentation-free slice selection, corrected age imputation, identical
protocol to every other deployable result in this paper (AdamW lr=3e-4,
batch=8, 10 epochs, StratifiedKFold(5)).

Results saved to brats2020/results/brats_2channel_control_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR = Path("./brats2020/results")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
OUT_FILE = RESULTS_DIR / "brats_2channel_control_results.json"
SEEDS = [42, 123, 2024, 3407, 9999]
CHANNELS = [0, 2]  # FLAIR, T1ce -- the only two modalities the external cohort distributes


class TwoChannelDataset(Dataset):
    """Wraps an InMemoryDataset, exposing only the FLAIR and T1ce channels."""

    def __init__(self, mem_ds: InMemoryDataset, channels=CHANNELS):
        self.ds = mem_ds
        self.channels = channels
        self.label_array = mem_ds.label_array

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, meta, lbl = self.ds[i]
        return img[self.channels], meta, lbl


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading full dataset into RAM (corrected age, segmentation-free)...", flush=True)
    mem_ds_full = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    mem_ds = TwoChannelDataset(mem_ds_full, CHANNELS)
    print(f"Dataset ready: {len(mem_ds)} samples, 2 channels (FLAIR, T1ce)", flush=True)

    meta_in = len(META_COLS_CLINICAL)
    model_name = "BrainFusionLiteV2 (corrected age, segmentation-free, FLAIR+T1ce control)"
    epochs = 10
    seeds = SEEDS

    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=40, replace=False))
        mem_ds_full.images = [mem_ds_full.images[i] for i in idx]
        mem_ds_full.metadata = [mem_ds_full.metadata[i] for i in idx]
        mem_ds_full.labels = [mem_ds_full.labels[i] for i in idx]
        mem_ds_full.label_array = mem_ds_full.label_array[idx]
        mem_ds.label_array = mem_ds_full.label_array
        epochs = 1
        seeds = [42]

    # Reuse any already-completed seeds' results/checkpoints rather than retraining them.
    existing_by_seed = {}
    if OUT_FILE.exists() and not args.smoke:
        with open(OUT_FILE) as f:
            prior = json.load(f)
        for r in prior.get("per_seed", []):
            existing_by_seed[r["seed"]] = r
        if existing_by_seed:
            print(f"Reusing already-completed seeds: {sorted(existing_by_seed)}", flush=True)

    results = []
    for seed in seeds:
        if seed in existing_by_seed:
            results.append(existing_by_seed[seed])
            continue
        res = run_variant(
            model_name,
            lambda: BrainFusionLiteV2(meta_in=meta_in, in_chans=2),
            mem_ds, epochs=epochs, batch_size=8, lr=3e-4, device=device, seed=seed,
        )
        results.append(res)
        with open(OUT_FILE, "w") as f:
            json.dump({"per_seed": results}, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    all_fold_aucs = np.array([a for r in results for a in r["fold_aucs"]])
    mean = float(all_fold_aucs.mean())
    std = float(all_fold_aucs.std(ddof=1)) if len(all_fold_aucs) > 1 else 0.0

    summary = {
        "seeds": seeds, "channels": "FLAIR+T1ce",
        "n_folds_total": int(len(all_fold_aucs)),
        "pooled_mean_auc": mean, "pooled_std_auc": std,
        "comparison_4channel_deployable": {"pooled_mean_auc": 0.8978, "pooled_std_auc": 0.0454,
                                            "description": "Table VII-B, full 4-channel deployable pipeline"},
    }
    out = {"summary": summary, "per_seed": results}
    with open(OUT_FILE, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("  FLAIR+T1ce 2-CHANNEL CONTROL -- SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    for r in results:
        folds_str = ", ".join(f"{a:.3f}" for a in r["fold_aucs"])
        print(f"  seed={r['seed']:<6} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f}  fold AUCs=[{folds_str}]", flush=True)
    print(f"\n  Pooled: mean AUC={mean:.4f}, std={std:.4f}", flush=True)
    print(f"  Reference: 4-channel deployable pooled AUC = 0.8978", flush=True)
    print(f"\nSaved -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
