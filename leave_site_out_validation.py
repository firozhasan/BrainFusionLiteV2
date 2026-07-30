"""
leave_site_out_validation.py — Real leave-site-out (LOSO) cross-validation,
implementing the peer-review action item: "perform a stricter leave-site/
source-out validation when possible."

Why this is a materially stricter test than site_stratified_validation.py:
that earlier script only re-evaluates the ALREADY-TRAINED, randomly-
stratified 5-fold models broken down by site -- every site's subjects still
appear in the TRAINING set of four of the five folds, so the model may have
learned site-specific acquisition patterns from a given site and then be
tested on held-out subjects FROM THE SAME SITE. That is not a test of
cross-site generalization.

This script instead RETRAINS the deployable model (BrainFusionLiteV2,
clinical Age_norm-only metadata, segmentation-free slice selection --
Section VI-B/D's "fully corrected" configuration) from scratch once per
site, with every subject from that site held out of BOTH the training set
and the sampler/loss class-weight computation entirely. The model has
therefore never seen any subject, and never had its weights updated on any
gradient, from the held-out site. This is the closest proxy to external,
cross-institution validation obtainable from this single-dataset, without
a genuinely independent cohort (Section VII-A documents the concrete access
barriers to obtaining one).

Site grouping (see also Section III-E / Table II):
  - CBICA : 88 subjects, University of Pennsylvania (100% HGG)
  - TCIA  : 167 subjects re-distributed via The Cancer Imaging Archive
            (TCGA-GBM + TCGA-LGG collections; 102 HGG / 65 LGG)
  - 2013  : 30 subjects, the original BraTS 2013 cohort (20 HGG / 10 LGG)
  - BraTS2020_new : 84 subjects present ONLY in the 2020 release, with no
            BraTS_2017_subject_ID at all in name_mapping.csv. This bucket is
            NOT in the paper's current Table II (which only accounts for
            88+167+30 = 285 of 369 subjects) -- an omission this script's
            metadata pass surfaces and that Section III-E should be
            corrected to include. It is 83 HGG / 1 LGG (98.8% HGG), an even
            purer site-grade confound than CBICA.

Each held-out site is evaluated exactly once; pooling all four folds' held-
out predictions gives every one of the 369 subjects exactly one out-of-site
prediction, directly comparable to the pooled out-of-fold AUC already
reported for the random StratifiedKFold split (site_stratified_results.json,
"overall": AUC=0.9056) -- same pooling convention, different (site-
disjoint) train/test assignment.

Model-selection caveat, stated explicitly: as in every other CV script in
this codebase (ablation_study.py, attention_correction_experiments.py,
baselines.py), the "best" checkpoint per fold is the epoch with the highest
val-set AUC -- there is no third, held-out-from-selection split. This means
fold-level AUCs here are optimistically selected exactly as they are
throughout the rest of the paper, so the comparison against the random-
split pooled AUC remains apples-to-apples. For the two folds whose held-out
site is (near-)single-class (CBICA, BraTS2020_new), AUC is undefined, so
model selection there falls back to minimum validation loss instead.

Results saved to brats2020/results/leave_site_out_results.json.
"""
import sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, recall_score, f1_score

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2, make_sampler_and_criterion
from baselines import InMemoryDataset, FullSubset

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
CKPT_DIR     = Path("./brats2020/checkpoints/leave_site_out")
RESULTS_FILE = RESULTS_DIR / "leave_site_out_results.json"

EPOCHS     = 10
BATCH_SIZE = 8
LR         = 3e-4
SEED       = 42


def assign_site_group(subject_id_2017: str) -> str:
    if pd.isna(subject_id_2017):
        return "BraTS2020_new"
    parts = str(subject_id_2017).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = n = 0
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        n += len(labels)
    return total_loss / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = n = 0
    all_probs, all_labels = [], []
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * len(labels)
        n += len(labels)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    return total_loss / n, all_probs, all_labels, auc


def safe_auc(labels, probs):
    if len(set(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, probs)


def run_held_out_site(site, train_idx, val_idx, mem_ds, epochs, batch_size, lr, device, seed):
    print(f"\n{'='*60}", flush=True)
    print(f"  LEAVE-SITE-OUT: held-out site = {site}  "
          f"(train n={len(train_idx)}, test n={len(val_idx)})", flush=True)
    print(f"{'='*60}", flush=True)

    labels = mem_ds.label_array
    train_ds = FullSubset(mem_ds, train_idx)
    val_ds   = FullSubset(mem_ds, val_idx)

    train_labels = labels[train_idx]
    sampler, criterion = make_sampler_and_criterion(train_labels, device)

    # drop_last=True on the train loader only: BatchNorm1d in MetadataBranch errors on a
    # trailing batch of size 1, which several held-out-site train-set sizes hit exactly
    # (e.g. n=281 with batch_size=8). The held-out val loader must keep every subject, so
    # drop_last is never applied there.
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,   num_workers=0)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_classes_in_val = len(set(labels[val_idx].tolist()))
    select_by_auc = n_classes_in_val > 1

    ckpt_dir = CKPT_DIR
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / f"site_{site}_best.pt"

    best_auc, best_loss = -1.0, float("inf")
    best_probs, best_labels_arr = None, None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, probs, labs, val_auc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        improved = (val_auc > best_auc) if select_by_auc else (val_loss < best_loss)
        if improved:
            best_auc = val_auc if select_by_auc else best_auc
            best_loss = val_loss
            best_probs, best_labels_arr = probs, labs
            torch.save(model.state_dict(), best_path)
            flag = "  *"
        else:
            flag = ""

        auc_str = f"{val_auc:.4f}" if val_auc == val_auc else "undefined"
        print(f"  Ep {epoch:02d}/{epochs} ({time.time()-t0:.0f}s) "
              f"val_loss={val_loss:.4f} val_AUC={auc_str}{flag}", flush=True)

    final_auc = safe_auc(best_labels_arr, best_probs)
    acc = accuracy_score(best_labels_arr, (best_probs >= 0.5).astype(int))
    n_hgg = int((best_labels_arr == 1).sum())
    n_lgg = int((best_labels_arr == 0).sum())
    sens_hgg = recall_score(best_labels_arr, (best_probs >= 0.5).astype(int), pos_label=1) if n_hgg else float("nan")
    sens_lgg = recall_score(best_labels_arr, (best_probs >= 0.5).astype(int), pos_label=0) if n_lgg else float("nan")

    print(f"  -- Held-out site {site}: n={len(val_idx)} HGG={n_hgg} LGG={n_lgg} "
          f"AUC={'undefined' if final_auc != final_auc else f'{final_auc:.4f}'} Acc={acc:.4f}", flush=True)

    return {
        "site": site, "n": len(val_idx), "n_hgg": n_hgg, "n_lgg": n_lgg,
        "auc": float(final_auc) if final_auc == final_auc else None,
        "acc": float(acc),
        "hgg_sensitivity": float(sens_hgg) if sens_hgg == sens_hgg else None,
        "lgg_sensitivity": float(sens_lgg) if sens_lgg == sens_lgg else None,
        "selection_criterion": "val_auc" if select_by_auc else "val_loss (site is single/near-single class)",
        "probs": best_probs.tolist(), "labels": best_labels_arr.tolist(),
        "val_idx": val_idx.tolist(),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    ap.add_argument("--corrected-age", action="store_true",
                     help="use metadata_age_corrected.csv (random-imputed age) instead of "
                          "the original constant-median-imputed metadata.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = Path("./brats2020/metadata_age_corrected.csv") if args.corrected_age else META_CSV
    print(f"Metadata source: {csv_path}", flush=True)
    df = pd.read_csv(csv_path)
    df["site_group"] = df["BraTS_2017_subject_ID"].apply(assign_site_group)

    print("Site-group distribution (train/held-out unit for LOSO):", flush=True)
    print(df["site_group"].value_counts().to_string(), flush=True)
    print("\nSite-group x Grade:", flush=True)
    print(pd.crosstab(df["site_group"], df["label"].map({1: "HGG", 0: "LGG"})).to_string(), flush=True)

    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("\nLoading full dataset into RAM (segmentation-free slices, clinical metadata)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples "
          f"(HGG={int(mem_ds.label_array.sum())} LGG={int((mem_ds.label_array==0).sum())})\n", flush=True)

    results_file = (RESULTS_DIR / "leave_site_out_age_corrected_results.json"
                    if args.corrected_age else RESULTS_FILE)
    epochs = args.epochs
    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=60, replace=False))
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        df = df.iloc[idx].reset_index(drop=True)
        epochs = 1
        results_file = RESULTS_DIR / "leave_site_out_smoke.json"

    all_idx = np.arange(len(df))
    sites = df["site_group"].tolist()
    unique_sites = sorted(set(sites))

    fold_results = []
    for site in unique_sites:
        val_idx   = all_idx[[s == site for s in sites]]
        train_idx = all_idx[[s != site for s in sites]]
        if len(val_idx) == 0 or len(train_idx) == 0:
            continue
        res = run_held_out_site(site, train_idx, val_idx, mem_ds,
                                 epochs=epochs, batch_size=BATCH_SIZE, lr=LR,
                                 device=device, seed=SEED)
        fold_results.append(res)
        with open(results_file, "w") as f:
            json.dump({"folds": fold_results}, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    # ---- Pool every subject's single out-of-site prediction ----
    idx_all   = np.concatenate([np.array(r["val_idx"]) for r in fold_results])
    probs_all = np.concatenate([np.array(r["probs"])   for r in fold_results])
    labels_all= np.concatenate([np.array(r["labels"])  for r in fold_results])
    order = np.argsort(idx_all)
    idx_sorted, probs_sorted, labels_sorted = idx_all[order], probs_all[order], labels_all[order]

    pooled_auc = safe_auc(labels_sorted, probs_sorted)
    pooled_acc = accuracy_score(labels_sorted, (probs_sorted >= 0.5).astype(int))
    preds_sorted = (probs_sorted >= 0.5).astype(int)
    pooled_hgg_sens = recall_score(labels_sorted, preds_sorted, pos_label=1)
    pooled_lgg_sens = recall_score(labels_sorted, preds_sorted, pos_label=0)

    summary = {
        "protocol": "Leave-one-site-out CV, BrainFusionLiteV2, clinical (Age_norm) metadata, "
                    "segmentation-free slices, AdamW lr=3e-4, batch=8, 10 epochs, seed=42",
        "n_sites": len(unique_sites),
        "sites": unique_sites,
        "pooled": {
            "n": int(len(idx_sorted)),
            "auc": float(pooled_auc) if pooled_auc == pooled_auc else None,
            "acc": float(pooled_acc),
            "hgg_sensitivity": float(pooled_hgg_sens),
            "lgg_sensitivity": float(pooled_lgg_sens),
        },
        "comparison_baseline": {
            "description": "Pooled out-of-fold AUC/Acc from the random (site-mixed) "
                            "StratifiedKFold(5, seed=42) split, site_stratified_results.json",
            "auc": 0.9056044548230645,
            "acc": 0.8211382113821138,
        },
    }

    for r in fold_results:
        r.pop("probs"); r.pop("labels"); r.pop("val_idx")  # keep JSON compact; per-subject arrays in *_full.json below

    out = {"summary": summary, "folds": fold_results}
    with open(results_file, "w") as f:
        json.dump(out, f, indent=2)

    # separate file keeps full per-subject predictions for later re-analysis
    pred_file = (RESULTS_DIR / "leave_site_out_predictions_age_corrected.json"
                 if args.corrected_age else RESULTS_DIR / "leave_site_out_predictions.json")
    full_out = {"idx": idx_sorted.tolist(), "probs": probs_sorted.tolist(), "labels": labels_sorted.tolist()}
    with open(pred_file, "w") as f:
        json.dump(full_out, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("  LEAVE-SITE-OUT SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    for r in fold_results:
        auc_str = f"{r['auc']:.4f}" if r["auc"] is not None else "undefined (single/near-single class)"
        print(f"  site={r['site']:<15} n={r['n']:<4} HGG={r['n_hgg']:<4} LGG={r['n_lgg']:<4} "
              f"AUC={auc_str:<30} Acc={r['acc']:.4f}", flush=True)
    print(f"\n  Pooled leave-site-out AUC = {pooled_auc:.4f}  Acc = {pooled_acc:.4f}", flush=True)
    print(f"  (vs. pooled random-split AUC = 0.9056  Acc = 0.8211)", flush=True)
    print(f"\nSaved -> {results_file}", flush=True)
    print(f"Saved -> {pred_file}", flush=True)


if __name__ == "__main__":
    main()
