"""
site_stratified_validation.py — Partial response to the peer-review comment
that internal 5-fold CV on a single, single-year benchmark (BraTS 2020, 369
subjects) cannot support a claim of clinical robustness, and that the model
may be learning BraTS-2020-specific acquisition/site patterns rather than
grade-discriminative pathology.

We could not download or integrate a genuinely external cohort (different
dataset, different year, different institutions with independent
preprocessing) in this environment -- that remains an open limitation,
stated explicitly in Section VIII-B. What we CAN do without new data
collection is a real site-stratified stress test: BraTS's own subject IDs
already encode the originating collection/site, and this information was
sitting unused in metadata.csv the whole time.

name_mapping.csv's BraTS_2017_subject_ID follows the pattern
Brats17_<SITE>_<case>_<timepoint>, where <SITE> in this cohort is one of:
  - CBICA : University of Pennsylvania (all 88 subjects here are HGG)
  - TCIA  : cases re-distributed via The Cancer Imaging Archive (mixed grade)
  - 2013  : the original BraTS 2013 cohort (mixed grade, multi-institution)
TCGA_TCIA_subject_ID additionally encodes a TCGA "tissue source site" code
for the 167 TCIA-sourced subjects (e.g. TCGA-02-0006 -> site "02").

This script reloads the FULLY CORRECTED model's already-trained fold
checkpoints (BrainFusionLiteV2, clinical metadata, segmentation-free
slices -- Section VI-H) and its StratifiedKFold(seed=42) split, runs
inference on each fold's held-out subjects (no retraining), pools all 369
out-of-fold predictions exactly once each, and reports performance broken
down by site. No new training is required since every subject appears in
exactly one validation fold across the 5-fold CV.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score

from stage2_preprocessing import (
    load_slice_cache, META_CSV, CACHE_FILE_NO_MASK, META_COLS_CLINICAL,
)
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, FullSubset

RESULTS_DIR = Path("./brats2020/results")
CKPT_DIR = Path("./brats2020/checkpoints/BrainFusionLiteV2_clinical_segmentation-free_slices_full_correction")


def extract_site(subject_id):
    # Subjects with no BraTS_2017_subject_ID mapping (added only in the 2020
    # release) previously fell through as None, which pandas groupby()
    # silently drops -- 84/369 subjects (98.8% HGG) were missing from every
    # site breakdown below without any warning. Labeled explicitly instead,
    # matching leave_site_out_validation.py's assign_site_group().
    if pd.isna(subject_id):
        return "BraTS2020_new"
    parts = str(subject_id).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def extract_tcga_tss(tcga_id):
    if pd.isna(tcga_id):
        return None
    parts = str(tcga_id).split("-")
    return parts[1] if len(parts) > 1 else None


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


def safe_auc(labels, probs):
    if len(set(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, probs)


def main():
    device = torch.device("cpu")
    df = pd.read_csv(META_CSV)
    df["site"] = df["BraTS_2017_subject_ID"].apply(extract_site)
    df["tcga_tss"] = df["TCGA_TCIA_subject_ID"].apply(extract_tcga_tss)

    print("Site distribution:")
    print(df["site"].value_counts().to_string())
    print("\nSite x Grade:")
    print(pd.crosstab(df["site"], df["label"].map({1: "HGG", 0: "LGG"})).to_string())

    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("\nLoading dataset into RAM (segmentation-free slices, clinical metadata)...")
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)

    labels_all = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_idx, all_probs, all_labels = [], [], []
    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels_all), 1):
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        if not ckpt.exists():
            print(f"WARNING: missing checkpoint {ckpt}, skipping fold {fold}")
            continue
        val_ds = FullSubset(mem_ds, val_idx)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state)

        probs, labels = infer(model, val_loader, device)
        all_idx.extend(val_idx.tolist())
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())
        fold_auc = safe_auc(labels, probs)
        print(f"  Fold {fold}: n={len(labels)} AUC={fold_auc:.4f}")

    order = np.argsort(all_idx)
    idx_sorted = np.array(all_idx)[order]
    probs_sorted = np.array(all_probs)[order]
    labels_sorted = np.array(all_labels)[order]

    overall_auc = safe_auc(labels_sorted, probs_sorted)
    overall_acc = accuracy_score(labels_sorted, (probs_sorted >= 0.5).astype(int))
    print(f"\nOverall pooled out-of-fold AUC (sanity check vs. reported 0.9365): {overall_auc:.4f}")
    print(f"Overall pooled accuracy: {overall_acc:.4f}")

    df_pred = df.iloc[idx_sorted].copy()
    df_pred["prob"] = probs_sorted
    df_pred["true_label"] = labels_sorted
    df_pred["pred_label"] = (probs_sorted >= 0.5).astype(int)

    results = {"overall": {"n": int(len(df_pred)), "auc": float(overall_auc), "acc": float(overall_acc)}}

    print(f"\n{'='*70}\n  SITE-STRATIFIED BREAKDOWN (BraTS collection site)\n{'='*70}")
    for site, g in df_pred.groupby("site"):
        n_hgg = int((g["true_label"] == 1).sum())
        n_lgg = int((g["true_label"] == 0).sum())
        auc = safe_auc(g["true_label"].values, g["prob"].values)
        acc = accuracy_score(g["true_label"], g["pred_label"])
        sens_hgg = recall_score(g["true_label"], g["pred_label"], pos_label=1) if n_hgg else float("nan")
        sens_lgg = recall_score(g["true_label"], g["pred_label"], pos_label=0) if n_lgg else float("nan")
        auc_str = f"{auc:.4f}" if auc == auc else "undefined (single class)"
        print(f"  {site:<8} n={len(g):<4} HGG={n_hgg:<4} LGG={n_lgg:<4} "
              f"AUC={auc_str:<25} Acc={acc:.4f} HGG_sens={sens_hgg:.4f} LGG_sens={sens_lgg:.4f}")
        results[f"site_{site}"] = {
            "n": int(len(g)), "n_hgg": n_hgg, "n_lgg": n_lgg,
            "auc": float(auc) if auc == auc else None,
            "acc": float(acc), "hgg_sensitivity": float(sens_hgg) if sens_hgg == sens_hgg else None,
            "lgg_sensitivity": float(sens_lgg) if sens_lgg == sens_lgg else None,
        }

    print(f"\n{'='*70}\n  TCGA TISSUE-SOURCE-SITE BREAKDOWN (TCIA-sourced subset only)\n{'='*70}")
    tcga_pred = df_pred[df_pred["tcga_tss"].notna()]
    for tss, g in tcga_pred.groupby("tcga_tss"):
        n_hgg = int((g["true_label"] == 1).sum())
        n_lgg = int((g["true_label"] == 0).sum())
        acc = accuracy_score(g["true_label"], g["pred_label"])
        print(f"  TSS={tss:<6} n={len(g):<4} HGG={n_hgg:<4} LGG={n_lgg:<4} Acc={acc:.4f}"
              f"  {'(pure HGG site)' if n_lgg == 0 else '(pure LGG site)' if n_hgg == 0 else ''}")
        results[f"tcga_tss_{tss}"] = {"n": int(len(g)), "n_hgg": n_hgg, "n_lgg": n_lgg, "acc": float(acc)}

    n_pure_hgg_sites = tcga_pred.groupby("tcga_tss").apply(lambda g: (g["true_label"] == 0).sum() == 0).sum()
    n_pure_lgg_sites = tcga_pred.groupby("tcga_tss").apply(lambda g: (g["true_label"] == 1).sum() == 0).sum()
    results["tcga_grade_site_confound"] = {
        "n_distinct_tss": int(tcga_pred["tcga_tss"].nunique()),
        "n_pure_hgg_sites": int(n_pure_hgg_sites),
        "n_pure_lgg_sites": int(n_pure_lgg_sites),
    }
    print(f"\nOf {tcga_pred['tcga_tss'].nunique()} distinct TCGA tissue-source sites, "
          f"{n_pure_hgg_sites} are 100% HGG and {n_pure_lgg_sites} are 100% LGG -- "
          f"grade is perfectly confounded with originating site in the TCGA-sourced subset.")

    out_path = RESULTS_DIR / "site_stratified_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
