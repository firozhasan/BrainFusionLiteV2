"""
regenerate_real_evaluation.py

Recomputes REAL confusion matrices, ROC curves, and per-fold metrics for all
5 models by running forward-pass evaluation (no training) on the saved
checkpoints in brats2020/checkpoints/. This replaces the synthetic/hardcoded
confusion matrix and ROC figures in generate_figures.py with numbers actually
produced by the trained models.

Fast: inference only, no gradients. Safe to run alongside ablation_study.py.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, confusion_matrix, roc_curve

from stage2_preprocessing import load_slice_cache, META_COLS, META_CSV, CACHE_FILE
from stage3_model import BrainFusionLite
from baselines import (
    InMemoryDataset, FullSubset, T1ceSubset,
    ResNet50T1ce, EfficientNetImageOnly, ViTSmallImageOnly, ConcatFusion,
    CHECKPOINT_DIR,
)

sys.stdout.reconfigure(line_buffering=True)
RESULTS_DIR = __import__("pathlib").Path("./brats2020/results")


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


def evaluate_model(name, model_fn, mem_ds, ckpt_subdir, t1ce_only, device):
    labels_all = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_probs, all_labels = [], []
    fold_aucs = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels_all), 1):
        ckpt = CHECKPOINT_DIR / ckpt_subdir / f"fold{fold}_best.pt" if ckpt_subdir else CHECKPOINT_DIR / f"fold{fold}_best.pt"
        if not ckpt.exists():
            print(f"  [{name}] fold {fold}: checkpoint missing at {ckpt} -- skipping")
            continue
        SubsetCls = T1ceSubset if t1ce_only else FullSubset
        val_ds = SubsetCls(mem_ds, val_idx)
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

        model = model_fn().to(device)
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state)

        probs, labels = infer(model, val_loader, device)
        all_probs.append(probs)
        all_labels.append(labels)
        fold_auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
        fold_aucs.append(float(fold_auc))
        print(f"  [{name}] fold {fold}: n={len(labels)} AUC={fold_auc:.4f}")

    if not all_probs:
        return None

    probs_cat = np.concatenate(all_probs)
    labels_cat = np.concatenate(all_labels)
    preds_cat = (probs_cat >= 0.5).astype(int)
    cm = confusion_matrix(labels_cat, preds_cat, labels=[0, 1])  # rows/cols = [LGG, HGG]
    fpr, tpr, _ = roc_curve(labels_cat, probs_cat)

    return {
        "name": name,
        "fold_aucs": fold_aucs,
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "overall_acc": float(accuracy_score(labels_cat, preds_cat)),
        "overall_f1_macro": float(f1_score(labels_cat, preds_cat, average="macro")),
        "confusion_matrix": cm.tolist(),   # [[TN(LGG->LGG), FP(LGG->HGG)], [FN(HGG->LGG), TP(HGG->HGG)]]
        "roc_fpr": fpr.tolist(),
        "roc_tpr": tpr.tolist(),
    }


def main():
    df = pd.read_csv(META_CSV)
    cache = load_slice_cache() if CACHE_FILE.exists() else {}
    device = torch.device("cpu")

    print("Loading full dataset into RAM...")
    mem_ds = InMemoryDataset(df, cache)
    print(f"Dataset ready: {len(mem_ds)} samples\n")

    meta_in = len(META_COLS)
    specs = [
        ("ResNet-50 (T1ce only)",    lambda: ResNet50T1ce(),                        "ResNet-50_T1ce_only", True),
        ("EfficientNet-B0 (4-mod)",  lambda: EfficientNetImageOnly(),               "EfficientNet-B0_4-mod", False),
        ("ViT-Small (4-mod)",        lambda: ViTSmallImageOnly(),                   "ViT-Small_4-mod", False),
        ("Concat Fusion",            lambda: ConcatFusion(meta_in=meta_in),         "Concat_Fusion", False),
        ("BrainFusionLite (ours)",   lambda: BrainFusionLite(meta_in=meta_in),      None, False),
    ]

    results = {}
    for name, model_fn, subdir, t1ce in specs:
        print(f"\n=== {name} ===")
        res = evaluate_model(name, model_fn, mem_ds, subdir, t1ce, device)
        if res:
            results[name] = res
            print(f"  >> {name}: mean AUC={res['mean_auc']:.4f}+/-{res['std_auc']:.4f} "
                  f"Acc={res['overall_acc']:.4f} F1={res['overall_f1_macro']:.4f} "
                  f"CM={res['confusion_matrix']}")

    out_path = RESULTS_DIR / "real_confusion_and_roc.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved real confusion matrices + ROC data -> {out_path}")


if __name__ == "__main__":
    main()
