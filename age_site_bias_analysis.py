"""
age_site_bias_analysis.py — Addresses the peer-review concern that the
age-only MLP's surprisingly high AUC (0.9071, Table V) may partly reflect
dataset construction (grade-site confound, Section III-E/VI-D) rather than
purely biological signal, and asks for (1) age distribution plots by grade
and by site, (2) a test of whether the imaging model still adds value once
age AND site are already known.

Two analyses:
  1. Age-by-grade and age-by-site distribution plot (boxplot), so the
     epidemiological age-grade relationship Section VII-B relies on, and
     the age-by-site null result already reported in site_confound_statistics.py,
     are shown visually rather than only in a stats table.
  2. An age+site-only baseline: logistic regression on [Age_norm, one-hot
     site_group] -- no image information at all -- under the identical
     StratifiedKFold(5, seed=42) protocol used throughout this paper. If
     this trivial, image-blind baseline already reaches close to the fused
     model's AUC, that would mean the fused model's apparent performance is
     substantially explained by age+site rather than image content; if it
     falls well short, that is real evidence the image branch contributes
     information beyond what age and site provenance alone predict.

Results saved to brats2020/results/age_site_bias_results.json.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

META_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR = Path("./brats2020/results")
FIG_DIR = Path("./brats2020/paper_figures")


def assign_site_group(subject_id_2017: str) -> str:
    if pd.isna(subject_id_2017):
        return "BraTS2020_new"
    parts = str(subject_id_2017).split("_")
    return parts[1] if len(parts) > 1 else "unknown"


def cv_auc(X, y, seed=42, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_aucs, all_probs, all_labels, all_idx = [], [], [], []
    for train_idx, val_idx in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[train_idx], y[train_idx])
        probs = clf.predict_proba(X[val_idx])[:, 1]
        fold_aucs.append(roc_auc_score(y[val_idx], probs))
        all_probs.extend(probs.tolist())
        all_labels.extend(y[val_idx].tolist())
        all_idx.extend(val_idx.tolist())
    order = np.argsort(all_idx)
    pooled_probs = np.array(all_probs)[order]
    pooled_labels = np.array(all_labels)[order]
    pooled_auc = roc_auc_score(pooled_labels, pooled_probs)
    return {
        "fold_aucs": [float(a) for a in fold_aucs],
        "mean_auc": float(np.mean(fold_aucs)),
        "std_auc": float(np.std(fold_aucs)),
        "pooled_auc": float(pooled_auc),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(META_CSV)
    df["site_group"] = df["BraTS_2017_subject_ID"].apply(assign_site_group)
    df["grade_str"] = df["label"].map({1: "HGG", 0: "LGG"})

    # ---------------------------------------------------------------
    # 1. Age-by-grade and age-by-site plot
    # ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    grades = ["LGG", "HGG"]
    data_by_grade = [df[df["grade_str"] == g]["Age"].values for g in grades]
    bp0 = axes[0].boxplot(data_by_grade, tick_labels=grades, patch_artist=True, showmeans=True,
                           boxprops=dict(facecolor="#2980B9", alpha=0.55))
    for i, (g, vals) in enumerate(zip(grades, data_by_grade)):
        jitter = np.random.RandomState(0).uniform(-0.08, 0.08, size=len(vals))
        axes[0].scatter(np.full(len(vals), i + 1) + jitter, vals, s=10, alpha=0.4, color="#1B4F72")
    axes[0].set_title("Age by grade")
    axes[0].set_ylabel("Age (years)")
    axes[0].grid(axis="y", alpha=0.25)

    sites = ["2013", "BraTS2020_new", "CBICA", "TCIA"]
    data_by_site = [df[df["site_group"] == s]["Age"].values for s in sites]
    axes[1].boxplot(data_by_site, tick_labels=sites, patch_artist=True, showmeans=True,
                     boxprops=dict(facecolor="#E67E22", alpha=0.55))
    for i, (s, vals) in enumerate(zip(sites, data_by_site)):
        jitter = np.random.RandomState(1).uniform(-0.08, 0.08, size=len(vals))
        axes[1].scatter(np.full(len(vals), i + 1) + jitter, vals, s=10, alpha=0.4, color="#873600")
    axes[1].set_title("Age by site/vintage")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig_age_by_grade_site_corrected.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {fig_path}")

    # ---------------------------------------------------------------
    # 2. Age+site-only baseline (no image information)
    # ---------------------------------------------------------------
    y = df["label"].values
    age = df[["Age_norm"]].values

    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    site_onehot = enc.fit_transform(df[["site_group"]])

    age_only_X = age
    age_site_X = np.hstack([age, site_onehot])
    site_only_X = site_onehot

    results = {
        "metadata_source": str(META_CSV),
        "age_only_logreg": cv_auc(age_only_X, y),
        "site_only_logreg": cv_auc(site_only_X, y),
        "age_plus_site_logreg": cv_auc(age_site_X, y),
        "comparison": {
            "age_only_mlp_corrected": 0.5734,
            "age_only_mlp_original_leaky": 0.9071,
            "fused_deployable_corrected_single_seed": 0.8864,
            "fused_deployable_original_leaky_single_seed": 0.9365,
        },
    }

    with open(RESULTS_DIR / "age_site_bias_results_corrected.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("  AGE / SITE BASELINE VS. FUSED MODEL")
    print("=" * 70)
    for name, key in [("Age-only (logreg)", "age_only_logreg"),
                      ("Site-only (logreg)", "site_only_logreg"),
                      ("Age+Site (logreg)", "age_plus_site_logreg")]:
        r = results[key]
        print(f"  {name:<20} mean AUC={r['mean_auc']:.4f}+/-{r['std_auc']:.4f}  pooled AUC={r['pooled_auc']:.4f}")
    print(f"\n  Reference: age-only MLP corrected=0.5734 (was 0.9071 with leaky imputation)")
    print(f"  Reference: fused deployable, corrected single seed=0.8864 (was 0.9365 leaky)")
    print(f"\nSaved -> {RESULTS_DIR / 'age_site_bias_results_corrected.json'}")


if __name__ == "__main__":
    main()
