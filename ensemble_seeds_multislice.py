"""
ensemble_seeds_multislice.py -- Leakage-free out-of-fold seed ensembling
(same methodology as ensemble_seeds.py / ensemble_seeds_tuned.py, Section
VI-B3) applied to the 5 already-trained MultiSliceBrainFusionLiteV2
checkpoints (multislice_trained_experiment.py) instead of the single-slice
deployable model.

Why this is leakage-free: each seed uses an independent
StratifiedKFold(5, seed=X) partition of all 369 subjects, so for any given
subject, each of the 5 seeds holds that subject out in exactly one fold's
validation set. This script reloads all 25 already-trained checkpoints and
averages each subject's 5 out-of-fold predicted probabilities (one per
seed); no model is retrained and no held-out label ever informs the
average.

Results saved to brats2020/results/ensemble_seeds_multislice_results.json.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, brier_score_loss

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import MultiSliceBrainFusionLiteV2
from multislice_model import MultiSliceInMemoryDataset
from baselines import FullSubset

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
CHECKPOINT_ROOT = Path("./brats2020/checkpoints")
RESULTS_DIR = Path("./brats2020/results")
SEEDS = [42, 123, 2024, 3407, 9999]
MODEL_DIR_NAME = "MultiSliceBrainFusionLiteV2_corrected_age_segmentation-free_3-slice"


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, metadata, y in loader:
        images, metadata = images.to(device), metadata.to(device)
        p = torch.softmax(model(images, metadata), dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(y.numpy())
    return np.array(probs), np.array(labels)


def calibration_stats(labels, probs, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(probs, bin_edges[1:-1])
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_b = mask.sum()
        if n_b == 0:
            continue
        ece += (n_b / len(probs)) * abs(labels[mask].mean() - probs[mask].mean())
    return float(ece), float(brier_score_loss(labels, probs))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading dataset into RAM (3-slice windows, corrected age)...", flush=True)
    mem_ds = MultiSliceInMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    labels_all = mem_ds.label_array
    n = len(mem_ds)

    per_subject_probs = np.full((n, len(SEEDS)), np.nan)
    per_subject_labels = np.full(n, -1)

    for s_idx, seed in enumerate(SEEDS):
        ckpt_dir = CHECKPOINT_ROOT / f"seed{seed}" / MODEL_DIR_NAME
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(skf.split(np.arange(n), labels_all), 1):
            ckpt = ckpt_dir / f"fold{fold}_best.pt"
            model = MultiSliceBrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
            val_loader = torch.utils.data.DataLoader(
                FullSubset(mem_ds, val_idx), batch_size=8, shuffle=False, num_workers=0)
            probs, labels = infer(model, val_loader, device)
            per_subject_probs[val_idx, s_idx] = probs
            per_subject_labels[val_idx] = labels
        print(f"  Seed {seed}: done", flush=True)

    assert not np.isnan(per_subject_probs).any(), "every subject must have exactly one OOF prediction per seed"
    assert (per_subject_labels >= 0).all()

    ensemble_probs = per_subject_probs.mean(axis=1)
    labels = per_subject_labels

    ensemble_auc = roc_auc_score(labels, ensemble_probs)
    ensemble_acc = accuracy_score(labels, (ensemble_probs >= 0.5).astype(int))
    ensemble_hgg_sens = recall_score(labels, (ensemble_probs >= 0.5).astype(int), pos_label=1)
    ensemble_lgg_sens = recall_score(labels, (ensemble_probs >= 0.5).astype(int), pos_label=0)
    ensemble_ece, ensemble_brier = calibration_stats(labels, ensemble_probs)

    per_seed_pooled_auc = [float(roc_auc_score(labels, per_subject_probs[:, i])) for i in range(len(SEEDS))]

    print(f"\n{'='*70}", flush=True)
    print("  MULTI-SLICE SEED-ENSEMBLE RESULTS (mean of 5 OOF predictions)", flush=True)
    print(f"{'='*70}", flush=True)
    for seed, auc in zip(SEEDS, per_seed_pooled_auc):
        print(f"  Seed {seed} alone (pooled AUC): {auc:.4f}", flush=True)
    print(f"\n  Ensemble (mean of 5 seeds): AUC={ensemble_auc:.4f}  Acc={ensemble_acc:.4f}  "
          f"HGG_sens={ensemble_hgg_sens:.4f}  LGG_sens={ensemble_lgg_sens:.4f}  "
          f"ECE={ensemble_ece:.4f}  Brier={ensemble_brier:.4f}", flush=True)
    print(f"  Reference: single-slice untuned ensemble = 0.9202 (ensemble_seeds_results.json)", flush=True)
    print(f"  Reference: multi-slice pooled, no ensemble = 0.9083 (multislice_trained_results.json)", flush=True)

    results = {
        "seeds": SEEDS,
        "per_seed_pooled_auc": per_seed_pooled_auc,
        "ensemble": {
            "auc": float(ensemble_auc), "acc": float(ensemble_acc),
            "hgg_sensitivity": float(ensemble_hgg_sens), "lgg_sensitivity": float(ensemble_lgg_sens),
            "ece": ensemble_ece, "brier": ensemble_brier,
        },
        "comparison_single_slice_untuned_ensemble": {"auc": 0.9202, "acc": 0.870},
        "comparison_multislice_no_ensemble": {"auc": 0.9083, "acc": None},
        "probs": ensemble_probs.tolist(), "labels": labels.tolist(),
    }
    out_file = RESULTS_DIR / "ensemble_seeds_multislice_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
