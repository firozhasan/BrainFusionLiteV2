"""
clinical_safety_analysis.py — Addresses the peer-review comment that this
paper's clinical safety framing is too optimistic: it emphasized the
reduction in missed LGG cases (false negatives for the minority class)
without explicitly analyzing HGG-missed-as-LGG, which is the more dangerous
error mode (a missed HGG can delay aggressive treatment for an aggressive
tumor). Reviewer required: high-HGG-sensitivity operating points,
calibration, PPV/NPV, PR-AUC, decision-curve analysis, threshold selection,
and an explicit statement of intended deployment role (triage / second
reader / decision support, not autonomous diagnosis).

No new training is needed: every subject appears in exactly one validation
fold across this paper's 5-fold CV, so reloading the 5 saved fold
checkpoints of the fully corrected model (BrainFusionLiteV2, clinical,
segmentation-free slices -- Section VI-H) and running inference reconstructs
one held-out prediction per subject for all 369 subjects. This script reuses
that same reconstruction (see site_stratified_validation.py) and adds the
full safety analysis on top of it.

Convention: label=1 is HGG (majority, aggressive, dangerous-to-miss),
label=0 is LGG (minority, indolent). "Positive" in sensitivity/PPV below
refers to HGG unless stated otherwise.
"""
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix,
    precision_recall_curve, brier_score_loss,
)

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, FullSubset

RESULTS_DIR = Path("./brats2020/results")
FIG_DIR = Path("./brats2020/paper_figures")
CKPT_DIR = Path("./brats2020/checkpoints/BrainFusionLiteV2_clinical_segmentation-free_slices_full_correction")


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, metadata, y in loader:
        images, metadata = images.to(device), metadata.to(device)
        logits = model(images, metadata)
        p = torch.softmax(logits, dim=1)[:, 1]   # P(HGG)
        probs.extend(p.cpu().numpy())
        labels.extend(y.numpy())
    return np.array(probs), np.array(labels)


def reconstruct_pooled_predictions():
    device = torch.device("cpu")
    df = pd.read_csv(META_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading dataset into RAM (segmentation-free slices, clinical metadata)...")
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)

    labels_all = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_idx, all_probs, all_labels = [], [], []
    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels_all), 1):
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        val_ds = FullSubset(mem_ds, val_idx)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        probs, labels = infer(model, val_loader, device)
        all_idx.extend(val_idx.tolist())
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())
        print(f"  Fold {fold}: n={len(labels)}")

    order = np.argsort(all_idx)
    probs = np.array(all_probs)[order]
    labels = np.array(all_labels)[order]
    return probs, labels


def sens_spec_ppv_npv(labels, preds):
    """labels/preds: 1=HGG, 0=LGG. Returns dict of HGG-positive metrics."""
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    hgg_sens = tp / (tp + fn) if (tp + fn) else float("nan")     # recall of HGG
    lgg_sens = tn / (tn + fp) if (tn + fp) else float("nan")     # recall of LGG (= HGG specificity)
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")          # P(HGG | predicted HGG)
    npv = tn / (tn + fn) if (tn + fn) else float("nan")          # P(LGG | predicted LGG)
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "hgg_sensitivity": hgg_sens, "lgg_sensitivity_hgg_specificity": lgg_sens,
            "ppv_hgg": ppv, "npv_lgg": npv}


def find_threshold_for_sensitivity(labels, probs, target_sens, positive_label=1):
    """Find the highest threshold achieving at least target_sens sensitivity for `positive_label`."""
    thresholds = np.linspace(0.01, 0.99, 981)
    best_t, best_metrics = None, None
    for t in thresholds:
        preds = (probs >= t).astype(int)
        m = sens_spec_ppv_npv(labels, preds)
        sens = m["hgg_sensitivity"] if positive_label == 1 else m["lgg_sensitivity_hgg_specificity"]
        if sens >= target_sens:
            best_t, best_metrics = t, m
    return best_t, best_metrics


def calibration_stats(labels, probs, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(probs, bin_edges[1:-1])
    rows = []
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        n_b = mask.sum()
        if n_b == 0:
            continue
        conf = probs[mask].mean()
        acc = labels[mask].mean()   # fraction that are actually HGG
        rows.append({"bin": b, "n": int(n_b), "mean_pred_prob": float(conf), "observed_hgg_frac": float(acc)})
        ece += (n_b / len(probs)) * abs(acc - conf)
    brier = brier_score_loss(labels, probs)
    return rows, float(ece), float(brier)


def decision_curve(labels, probs, thresholds):
    n = len(labels)
    prevalence = labels.mean()
    rows = []
    for pt in thresholds:
        preds = (probs >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        nb_model = (tp / n) - (fp / n) * (pt / (1 - pt))
        nb_all = prevalence - (1 - prevalence) * (pt / (1 - pt))
        rows.append({"threshold": float(pt), "net_benefit_model": float(nb_model),
                     "net_benefit_treat_all_hgg": float(nb_all), "net_benefit_treat_none": 0.0})
    return rows


def main():
    probs, labels = reconstruct_pooled_predictions()
    n_hgg, n_lgg = int(labels.sum()), int((labels == 0).sum())
    print(f"\nPooled predictions: n={len(labels)} (HGG={n_hgg}, LGG={n_lgg})")

    roc_auc = roc_auc_score(labels, probs)
    pr_auc_hgg = average_precision_score(labels, probs)              # HGG as positive
    pr_auc_lgg = average_precision_score(1 - labels, 1 - probs)      # LGG as positive
    print(f"ROC-AUC={roc_auc:.4f}  PR-AUC(HGG+)={pr_auc_hgg:.4f}  PR-AUC(LGG+)={pr_auc_lgg:.4f}")

    default_preds = (probs >= 0.5).astype(int)
    default_metrics = sens_spec_ppv_npv(labels, default_preds)
    print(f"\nAt threshold=0.50: {default_metrics}")

    print("\n--- High-HGG-sensitivity operating points ---")
    op_points = {}
    for target in [0.90, 0.95, 0.99, 1.00]:
        t, m = find_threshold_for_sensitivity(labels, probs, target, positive_label=1)
        op_points[f"hgg_sens_{target}"] = {"target_sensitivity": target, "threshold": t, **(m or {})}
        if t is not None:
            print(f"  Target HGG sens >= {target:.2f}: threshold={t:.3f}  "
                  f"actual_HGG_sens={m['hgg_sensitivity']:.4f}  LGG_sens={m['lgg_sensitivity_hgg_specificity']:.4f}  "
                  f"PPV_HGG={m['ppv_hgg']:.4f}  NPV_LGG={m['npv_lgg']:.4f}  FN={m['fn']}  FP={m['fp']}")
        else:
            print(f"  Target HGG sens >= {target:.2f}: NOT ACHIEVABLE at any threshold in [0.01,0.99]")

    cal_rows, ece, brier = calibration_stats(labels, probs, n_bins=10)
    print(f"\nCalibration: ECE={ece:.4f}  Brier={brier:.4f}")

    dca_thresholds = np.arange(0.05, 0.96, 0.05)
    dca_rows = decision_curve(labels, probs, dca_thresholds)

    # --- Figure: PR curve + calibration + decision curve ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    prec, rec, _ = precision_recall_curve(labels, probs)
    axes[0].plot(rec, prec, color="#2980B9", lw=2, label=f"HGG-positive (AP={pr_auc_hgg:.3f})")
    prec_l, rec_l, _ = precision_recall_curve(1 - labels, 1 - probs)
    axes[0].plot(rec_l, prec_l, color="#C0392B", lw=2, label=f"LGG-positive (AP={pr_auc_lgg:.3f})")
    axes[0].axhline(n_hgg / len(labels), color="#2980B9", ls="--", alpha=0.4)
    axes[0].axhline(n_lgg / len(labels), color="#C0392B", ls="--", alpha=0.4)
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curves")
    axes[0].legend(fontsize=9); axes[0].grid(alpha=0.3)

    confs = [r["mean_pred_prob"] for r in cal_rows]
    accs = [r["observed_hgg_frac"] for r in cal_rows]
    ns = [r["n"] for r in cal_rows]
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    axes[1].scatter(confs, accs, s=[20 + 3 * n for n in ns], color="#8E44AD", alpha=0.8, label="Observed bins")
    axes[1].set_xlabel("Mean predicted P(HGG)"); axes[1].set_ylabel("Observed HGG frequency")
    axes[1].set_title("Calibration Curve")
    axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1)

    ts = [r["threshold"] for r in dca_rows]
    axes[2].plot(ts, [r["net_benefit_model"] for r in dca_rows], color="#27AE60", lw=2, label="BrainFusionLiteV2")
    axes[2].plot(ts, [r["net_benefit_treat_all_hgg"] for r in dca_rows], color="#7F8C8D", ls="--", label="Treat all as HGG")
    axes[2].axhline(0, color="#C0392B", ls="--", label="Treat none as HGG")
    axes[2].set_xlabel("Threshold probability (pt)"); axes[2].set_ylabel("Net benefit")
    axes[2].set_title("Decision Curve Analysis"); axes[2].legend(fontsize=9); axes[2].grid(alpha=0.3)
    axes[2].set_ylim(-0.1, 1.0)

    plt.tight_layout()
    out_fig = FIG_DIR / "fig12_clinical_safety.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved figure -> {out_fig}")

    results = {
        "n": len(labels), "n_hgg": n_hgg, "n_lgg": n_lgg,
        "roc_auc": float(roc_auc), "pr_auc_hgg_positive": float(pr_auc_hgg),
        "pr_auc_lgg_positive": float(pr_auc_lgg),
        "default_threshold_0.5": default_metrics,
        "operating_points": op_points,
        "calibration": {"bins": cal_rows, "ece": ece, "brier_score": brier},
        "decision_curve": dca_rows,
        "probs": probs.tolist(), "labels": labels.tolist(),
    }
    out_json = RESULTS_DIR / "clinical_safety_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
