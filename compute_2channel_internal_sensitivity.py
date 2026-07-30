"""
compute_2channel_internal_sensitivity.py -- Recomputes genuine, leakage-free
internal (BraTS 2020) HGG/LGG sensitivity for the FLAIR+T1ce 2-channel
control model (brats_2channel_control.py), pooled across all 25
already-trained checkpoints (5 seeds x 5 folds).

Why this script exists: brats_2channel_control.py only ever saved AUC,
accuracy, and F1 per fold -- never per-class (HGG/LGG) sensitivity, unlike
external_validation_ucsf_pdgm.py, which does report hgg_sensitivity and
lgg_sensitivity. Table VI-B (Sec. IV-C2) needs both internal and external
HGG/LGG sensitivity side by side; rather than estimate or omit the internal
figures, this script reconstructs the exact same StratifiedKFold(5,
shuffle=True, random_state=seed) split used at training time for each seed,
reloads that fold's saved checkpoint, and runs inference on its held-out
validation subjects only -- a genuine out-of-fold prediction, not a
re-stratified in-sample number. Pooling all 25 folds' OOF predictions
(each of the 369 subjects appears once per seed, 5 times total) and
thresholding at 0.5 matches exactly the convention already used for the
external cohort in external_validation_ucsf_pdgm.py, so the two are
directly comparable.

Results saved to brats2020/results/brats_2channel_control_internal_sensitivity.json.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, brier_score_loss

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset
from brats_2channel_control import TwoChannelDataset, CHANNELS

CHECKPOINT_ROOT = Path("./brats2020/checkpoints")
MODEL_DIR_NAME = "BrainFusionLiteV2_corrected_age_segmentation-free_FLAIR+T1ce_control"
SEEDS = [42, 123, 2024, 3407, 9999]
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
OUT_FILE = Path("./brats2020/results/brats_2channel_control_internal_sensitivity.json")


def calibration_stats(labels, probs, n_bins=10):
    """Identical binning convention to external_validation_ucsf_pdgm.py's
    calibration_stats(), so internal and external ECE are computed the
    same way and are directly comparable."""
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


@torch.no_grad()
def infer(model, mem_ds, idx, device, batch_size=16):
    model.eval()
    probs = []
    for i in range(0, len(idx), batch_size):
        batch_idx = idx[i:i + batch_size]
        imgs = torch.stack([mem_ds[j][0] for j in batch_idx]).to(device)
        metas = torch.stack([mem_ds[j][1] for j in batch_idx]).to(device)
        logits = model(imgs, metas)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
    return np.array(probs)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading full dataset into RAM (corrected age, segmentation-free)...", flush=True)
    mem_ds_full = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    mem_ds = TwoChannelDataset(mem_ds_full, CHANNELS)
    labels_all = mem_ds.label_array
    n = len(mem_ds)
    print(f"Dataset ready: {n} samples, 2 channels (FLAIR, T1ce)", flush=True)

    all_oof_probs = []
    all_oof_labels = []
    all_fold_aucs = []
    all_fold_hgg_sens = []
    all_fold_lgg_sens = []
    missing = []

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        ckpt_dir = CHECKPOINT_ROOT / f"seed{seed}" / MODEL_DIR_NAME
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(n), labels_all), 1):
            ckpt_path = ckpt_dir / f"fold{fold}_best.pt"
            if not ckpt_path.exists():
                print(f"  WARNING: missing {ckpt_path}, skipping", flush=True)
                missing.append(str(ckpt_path))
                continue
            model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL), in_chans=2).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
            probs = infer(model, mem_ds, val_idx, device)
            fold_labels = labels_all[val_idx]
            fold_auc = roc_auc_score(fold_labels, probs) if len(set(fold_labels)) > 1 else float("nan")
            fold_preds = (probs >= 0.5).astype(int)
            fold_hgg_sens = recall_score(fold_labels, fold_preds, pos_label=1) if 1 in set(fold_labels) else float("nan")
            fold_lgg_sens = recall_score(fold_labels, fold_preds, pos_label=0) if 0 in set(fold_labels) else float("nan")
            all_fold_aucs.append(fold_auc)
            all_fold_hgg_sens.append(fold_hgg_sens)
            all_fold_lgg_sens.append(fold_lgg_sens)
            all_oof_probs.append(probs)
            all_oof_labels.append(fold_labels)
            print(f"  seed={seed} fold={fold}: n={len(val_idx)} AUC={fold_auc:.4f} "
                  f"HGGsens={fold_hgg_sens:.4f} LGGsens={fold_lgg_sens:.4f}", flush=True)

    if missing:
        raise RuntimeError(f"{len(missing)} checkpoint(s) missing -- cannot compute a genuine pooled figure: {missing}")

    # Two aggregations, both reported: (a) mean/std of the 25 per-fold
    # statistics -- the same convention this paper's "pooled AUC = X +/- Y"
    # figures use everywhere else (verified: mean of these 25 fold AUCs
    # reproduces the saved summary's 0.9058 +/- 0.0294 to 4 decimals); and
    # (b) a single global statistic on all 25 folds' predictions
    # concatenated together, for reference only.
    mean_fold_auc = float(np.mean(all_fold_aucs))
    std_fold_auc = float(np.std(all_fold_aucs))
    mean_hgg_sens = float(np.mean(all_fold_hgg_sens))
    std_hgg_sens = float(np.std(all_fold_hgg_sens))
    mean_lgg_sens = float(np.mean(all_fold_lgg_sens))
    std_lgg_sens = float(np.std(all_fold_lgg_sens))

    pooled_probs = np.concatenate(all_oof_probs)
    pooled_labels = np.concatenate(all_oof_labels)
    concat_auc = roc_auc_score(pooled_labels, pooled_probs)
    concat_hgg_sens = recall_score(pooled_labels, (pooled_probs >= 0.5).astype(int), pos_label=1)
    concat_lgg_sens = recall_score(pooled_labels, (pooled_probs >= 0.5).astype(int), pos_label=0)
    # ECE/Brier are computed on the pooled OOF probabilities directly (not
    # averaged per-fold), matching how Table VII-B's site-level ECE is
    # computed elsewhere in this paper (calibration_by_site.py) and how
    # external_validation_ucsf_pdgm.py computes the external ECE this is
    # meant to be compared against.
    ece, brier = calibration_stats(pooled_labels, pooled_probs)

    print(f"\n{'='*70}", flush=True)
    print("  INTERNAL (BraTS 2020) -- FLAIR+T1ce 2-channel control", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"  Mean-of-25-folds AUC   = {mean_fold_auc:.4f}+/-{std_fold_auc:.4f} (cf. saved summary 0.9058+/-0.0294)", flush=True)
    print(f"  Mean-of-25-folds HGG sens. = {mean_hgg_sens:.4f}+/-{std_hgg_sens:.4f}", flush=True)
    print(f"  Mean-of-25-folds LGG sens. = {mean_lgg_sens:.4f}+/-{std_lgg_sens:.4f}", flush=True)
    print(f"  Pooled-OOF ECE = {ece:.4f}  Brier = {brier:.4f}", flush=True)
    print(f"  (reference only) concatenated-OOF AUC = {concat_auc:.4f}, HGG sens.={concat_hgg_sens:.4f}, LGG sens.={concat_lgg_sens:.4f}", flush=True)

    out = {
        "seeds": SEEDS,
        "n_folds_total": len(all_fold_aucs),
        "mean_of_folds": {
            "auc": mean_fold_auc, "auc_std": std_fold_auc,
            "hgg_sensitivity": mean_hgg_sens, "hgg_sensitivity_std": std_hgg_sens,
            "lgg_sensitivity": mean_lgg_sens, "lgg_sensitivity_std": std_lgg_sens,
        },
        "pooled_oof_calibration": {"ece": ece, "brier": brier},
        "concatenated_oof_reference_only": {
            "auc": float(concat_auc), "hgg_sensitivity": float(concat_hgg_sens), "lgg_sensitivity": float(concat_lgg_sens),
        },
        "note": "mean_of_folds matches this paper's established 'pooled AUC = "
                "mean +/- std across N folds' convention (verified: its AUC "
                "reproduces the saved 0.9058+/-0.0294 summary exactly); "
                "pooled_oof_calibration scores ECE/Brier on all 25 folds' OOF "
                "probabilities concatenated (uncalibrated raw probabilities, "
                "no isotonic recalibration), the same convention as "
                "calibration_by_site.py and external_validation_ucsf_pdgm.py; "
                "concatenated_oof_reference_only instead scores AUC/sens. on "
                "that same pool and is reported only for comparison.",
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
