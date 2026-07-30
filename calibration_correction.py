"""
calibration_correction.py — Addresses two peer-review action items at once:
(a) recompute clinical-safety metrics under the corrected-age deployable
model (build_metadata_age_corrected.py), since the original clinical_safety_
results.json was computed on the leaky-age checkpoints; (b) "Improve
calibration" specifically, via post-hoc isotonic recalibration.

Reconstructs pooled out-of-fold predictions from the corrected-age model's
5 already-trained fold checkpoints (age_correction_retrain.py, seed=42, no
retraining needed here). Reports ECE/Brier before and after a nested,
leakage-safe isotonic recalibration: for each of the 5 folds, the
calibrator is fit ONLY on the other 4 folds' out-of-fold probabilities and
applied to the held-out fold, so no subject's own label ever informs its
own recalibration.

Results saved to brats2020/results/calibration_correction_results.json.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, FullSubset

RESULTS_DIR = Path("./brats2020/results")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
CKPT_DIR = Path("./brats2020/checkpoints/seed42/BrainFusionLiteV2_corrected_age_seg.-free_deployable")


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, metadata, y in loader:
        images, metadata = images.to(device), metadata.to(device)
        logits = model(images, metadata)
        p = torch.softmax(logits, dim=1)[:, 1]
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
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        ece += (n_b / len(probs)) * abs(acc - conf)
    brier = brier_score_loss(labels, probs)
    return float(ece), float(brier)


def sens_spec(labels, preds):
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    hgg_sens = tp / (tp + fn) if (tp + fn) else float("nan")
    lgg_sens = tn / (tn + fp) if (tn + fp) else float("nan")
    return float(hgg_sens), float(lgg_sens), int(fn), int(fp)


def main():
    device = torch.device("cpu")
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading dataset into RAM (corrected age, segmentation-free slices)...")
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)

    labels_all = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_val_idx = []

    all_idx, all_probs, all_labels = [], [], []
    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels_all), 1):
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        val_ds = FullSubset(mem_ds, val_idx)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        probs, labels = infer(model, val_loader, device)
        fold_val_idx.append(val_idx)
        all_idx.extend(val_idx.tolist())
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())
        print(f"  Fold {fold}: n={len(labels)} AUC={roc_auc_score(labels, probs):.4f}")

    order = np.argsort(all_idx)
    idx_sorted = np.array(all_idx)[order]
    probs_sorted = np.array(all_probs)[order]
    labels_sorted = np.array(all_labels)[order]

    pooled_auc = roc_auc_score(labels_sorted, probs_sorted)
    ece_raw, brier_raw = calibration_stats(labels_sorted, probs_sorted)
    print(f"\nPooled AUC (corrected age) = {pooled_auc:.4f}")
    print(f"Uncalibrated: ECE={ece_raw:.4f}  Brier={brier_raw:.4f}")

    # ---- Nested isotonic recalibration (leakage-safe: calibrator for a
    # fold is fit only on the OTHER 4 folds' pooled predictions) ----
    idx_to_pos = {idx: pos for pos, idx in enumerate(idx_sorted)}
    calibrated_probs = np.zeros_like(probs_sorted)
    for fold, val_idx in enumerate(fold_val_idx, 1):
        val_positions = np.array([idx_to_pos[i] for i in val_idx])
        train_positions = np.array([p for p in range(len(idx_sorted)) if p not in set(val_positions)])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(probs_sorted[train_positions], labels_sorted[train_positions])
        calibrated_probs[val_positions] = iso.predict(probs_sorted[val_positions])

    ece_cal, brier_cal = calibration_stats(labels_sorted, calibrated_probs)
    auc_cal = roc_auc_score(labels_sorted, calibrated_probs)
    print(f"Isotonic-calibrated: ECE={ece_cal:.4f}  Brier={brier_cal:.4f}  AUC={auc_cal:.4f} "
          f"(ranking should match raw AUC up to isotonic ties)")

    default_raw = (probs_sorted >= 0.5).astype(int)
    default_cal = (calibrated_probs >= 0.5).astype(int)
    hgg_sens_raw, lgg_sens_raw, fn_raw, fp_raw = sens_spec(labels_sorted, default_raw)
    hgg_sens_cal, lgg_sens_cal, fn_cal, fp_cal = sens_spec(labels_sorted, default_cal)
    print(f"\nAt default threshold 0.5:")
    print(f"  Raw:         HGG_sens={hgg_sens_raw:.4f}  LGG_sens={lgg_sens_raw:.4f}  FN={fn_raw}  FP={fp_raw}")
    print(f"  Calibrated:  HGG_sens={hgg_sens_cal:.4f}  LGG_sens={lgg_sens_cal:.4f}  FN={fn_cal}  FP={fp_cal}")

    results = {
        "n": len(labels_sorted), "n_hgg": int(labels_sorted.sum()), "n_lgg": int((labels_sorted == 0).sum()),
        "pooled_auc": float(pooled_auc),
        "uncalibrated": {"ece": ece_raw, "brier": brier_raw,
                          "default_threshold": {"hgg_sensitivity": hgg_sens_raw, "lgg_sensitivity": lgg_sens_raw,
                                                 "fn": fn_raw, "fp": fp_raw}},
        "isotonic_calibrated": {"ece": ece_cal, "brier": brier_cal, "auc": float(auc_cal),
                                 "default_threshold": {"hgg_sensitivity": hgg_sens_cal, "lgg_sensitivity": lgg_sens_cal,
                                                        "fn": fn_cal, "fp": fp_cal}},
        "comparison_original_leaky_model": {
            "description": "clinical_safety_results.json, computed on the leaky-age model",
            "ece": 0.140, "brier": 0.133,
        },
        "idx": idx_sorted.tolist(), "probs_raw": probs_sorted.tolist(),
        "probs_calibrated": calibrated_probs.tolist(), "labels": labels_sorted.tolist(),
    }
    out_file = RESULTS_DIR / "calibration_correction_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
