"""
external_validation_ucsf_pdgm.py -- Genuine external validation: evaluates
the BraTS-2020-trained, FLAIR+T1ce 2-channel control (brats_2channel_control.py,
5 seeds x 5 folds = 25 checkpoints) on the UCSF-PDGM cohort (Section VI-I), a
different institution not present in any of the four BraTS 2020 site groups
(Section III-E).

This is a real out-of-distribution test, not a re-stratified internal
breakdown: none of these subjects, images, or labels were seen during
BraTS-side training or model selection, and the age-normalization constants
are reused from BraTS training (never refit on this external cohort).

Reports per-fold, per-seed-pooled, and grand-ensemble AUC/accuracy/sensitivity
on all processed UCSF-PDGM subjects, exactly as `ucsf_pdgm_preprocessing.py`
produced them (no cherry-picking), with a paired bootstrap CI on the grand
ensemble AUC.

Results saved to brats2020/results/external_validation_ucsf_pdgm_results.json.
"""
import json
import numpy as np
import torch
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, brier_score_loss

from stage3_model import BrainFusionLiteV2

CHECKPOINT_ROOT = Path("./brats2020/checkpoints")
MODEL_DIR_NAME = "BrainFusionLiteV2_corrected_age_segmentation-free_FLAIR+T1ce_control"
SEEDS = [42, 123, 2024, 3407, 9999]
PROCESSED_FILE = Path("./brats2020/results/ucsf_pdgm_processed.npz")
OUT_FILE = Path("./brats2020/results/external_validation_ucsf_pdgm_results.json")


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


@torch.no_grad()
def infer_all(model, images, ages, device, batch_size=16):
    model.eval()
    probs = []
    for i in range(0, len(images), batch_size):
        img_batch = torch.from_numpy(images[i:i+batch_size]).to(device)
        age_batch = torch.from_numpy(ages[i:i+batch_size]).float().unsqueeze(1).to(device)
        logits = model(img_batch, age_batch)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
    return np.array(probs)


def paired_bootstrap_auc(labels, probs, n_boot=10000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(labels)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        y = labels[idx]
        if len(set(y)) < 2:
            continue
        aucs.append(roc_auc_score(y, probs[idx]))
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    data = np.load(PROCESSED_FILE, allow_pickle=True)
    images, ages, labels, ids = data["images"], data["ages"], data["labels"], data["ids"]
    n = len(labels)
    print(f"External cohort (UCSF-PDGM): n={n}  HGG={int(labels.sum())}  LGG={int((labels==0).sum())}", flush=True)

    all_fold_probs = []       # one row per fold across all seeds (25 rows)
    per_seed_pooled_auc = {}  # seed -> mean external AUC across its 5 folds
    per_seed_fold_probs = {}  # seed -> [5, n] fold-level probs (for per-seed ensemble)

    for seed in SEEDS:
        ckpt_dir = CHECKPOINT_ROOT / f"seed{seed}" / MODEL_DIR_NAME
        fold_ckpts = sorted(ckpt_dir.glob("fold*_best.pt"))
        if not fold_ckpts:
            print(f"  WARNING: no checkpoints found for seed {seed} in {ckpt_dir}, skipping", flush=True)
            continue
        seed_fold_probs = []
        seed_fold_aucs = []
        for ckpt_path in fold_ckpts:
            model = BrainFusionLiteV2(meta_in=1, in_chans=2).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
            probs = infer_all(model, images, ages, device)
            all_fold_probs.append(probs)
            seed_fold_probs.append(probs)
            auc = roc_auc_score(labels, probs)
            seed_fold_aucs.append(auc)
            print(f"  seed={seed} {ckpt_path.name}: external AUC={auc:.4f}", flush=True)
        per_seed_pooled_auc[seed] = float(np.mean(seed_fold_aucs))
        per_seed_fold_probs[seed] = np.array(seed_fold_probs)
        print(f"  -- seed {seed}: mean external AUC across 5 folds = {per_seed_pooled_auc[seed]:.4f}", flush=True)

    all_fold_probs = np.array(all_fold_probs)  # [n_folds_total, n_external_subjects]
    grand_ensemble_probs = all_fold_probs.mean(axis=0)

    grand_auc = roc_auc_score(labels, grand_ensemble_probs)
    grand_acc = accuracy_score(labels, (grand_ensemble_probs >= 0.5).astype(int))
    hgg_sens = recall_score(labels, (grand_ensemble_probs >= 0.5).astype(int), pos_label=1)
    lgg_sens = recall_score(labels, (grand_ensemble_probs >= 0.5).astype(int), pos_label=0)
    ece, brier = calibration_stats(labels, grand_ensemble_probs)
    ci_lo, ci_hi = paired_bootstrap_auc(labels, grand_ensemble_probs)

    all_fold_aucs = [float(roc_auc_score(labels, all_fold_probs[i])) for i in range(len(all_fold_probs))]

    print(f"\n{'='*70}", flush=True)
    print("  GENUINE EXTERNAL VALIDATION -- UCSF-PDGM (FLAIR+T1ce), 5 seeds x 5 folds", flush=True)
    print(f"{'='*70}", flush=True)
    for seed, auc in per_seed_pooled_auc.items():
        print(f"  Seed {seed}: mean external AUC = {auc:.4f}", flush=True)
    print(f"\n  Per-fold external AUC (all 25 folds): mean={np.mean(all_fold_aucs):.4f} "
          f"std={np.std(all_fold_aucs):.4f} min={np.min(all_fold_aucs):.4f} max={np.max(all_fold_aucs):.4f}", flush=True)
    print(f"  Grand ensemble (mean of all 25 folds' OOF-equivalent probs): "
          f"AUC={grand_auc:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]  Acc={grand_acc:.4f}  "
          f"HGG_sens={hgg_sens:.4f}  LGG_sens={lgg_sens:.4f}  ECE={ece:.4f}  Brier={brier:.4f}", flush=True)
    print(f"  Reference (BraTS-internal, same 2-channel config, 5 seeds): pooled AUC=0.8960 +/- (single-seed 0.0391)", flush=True)

    results = {
        "n_external_subjects": int(n),
        "n_hgg": int(labels.sum()), "n_lgg": int((labels == 0).sum()),
        "seeds": SEEDS,
        "per_seed_pooled_auc": per_seed_pooled_auc,
        "all_fold_aucs": all_fold_aucs,
        "grand_ensemble": {
            "auc": float(grand_auc), "auc_ci95": [ci_lo, ci_hi],
            "acc": float(grand_acc),
            "hgg_sensitivity": float(hgg_sens), "lgg_sensitivity": float(lgg_sens),
            "ece": ece, "brier": brier,
        },
        "comparison_internal_2channel_control": {"pooled_auc": 0.8960},
        "subject_ids": ids.tolist(),
        "probs": grand_ensemble_probs.tolist(), "labels": labels.tolist(),
    }
    with open(OUT_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {OUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
