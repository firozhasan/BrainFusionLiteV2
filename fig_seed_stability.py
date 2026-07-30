"""
fig_seed_stability.py — Boxplot of per-fold AUC distribution across the 5
seeds run by repeated_seeds_segfree.py, addressing the peer-review request
for a figure demonstrating that the deployable segmentation-free pipeline's
reported AUC is not an artifact of a single favorable seed/fold-split.

Follows the plotting conventions already established in
regenerate_real_figures.py (Agg backend, brats2020/paper_figures output,
dpi=150, tight bbox) for visual consistency with this paper's other figures.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RES_DIR = Path("./brats2020/results")
FIG_DIR = Path("./brats2020/paper_figures")

CORRECTED = True  # use corrected-age results (build_metadata_age_corrected.py)
results_name = ("repeated_seeds_segfree_age_corrected_results.json" if CORRECTED
                else "repeated_seeds_segfree_results.json")
with open(RES_DIR / results_name) as f:
    DATA = json.load(f)

BAR_COLOR = "#2980B9"
MEAN_COLOR = "#C0392B"


def main():
    per_seed = DATA["per_seed"]
    seeds = [r["seed"] for r in per_seed]
    fold_aucs_by_seed = [r["fold_aucs"] for r in per_seed]
    pooled_mean = DATA["summary"]["pooled_mean_auc"]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bp = ax.boxplot(fold_aucs_by_seed, positions=range(len(seeds)), widths=0.55,
                     patch_artist=True, showmeans=True, showfliers=False,
                     medianprops=dict(color="#1B4F72", linewidth=1.6),
                     meanprops=dict(marker="D", markerfacecolor=MEAN_COLOR,
                                    markeredgecolor="white", markersize=7),
                     boxprops=dict(facecolor=BAR_COLOR, alpha=0.55, edgecolor="#1B4F72"),
                     whiskerprops=dict(color="#1B4F72"), capprops=dict(color="#1B4F72"))

    for i, (seed, aucs) in enumerate(zip(seeds, fold_aucs_by_seed)):
        jitter = np.random.RandomState(seed).uniform(-0.08, 0.08, size=len(aucs))
        ax.scatter(np.full(len(aucs), i) + jitter, aucs, color="#1B4F72",
                   s=22, zorder=3, alpha=0.75, edgecolor="white", linewidth=0.5)

    ax.axhline(pooled_mean, color=MEAN_COLOR, linestyle="--", linewidth=1.4, alpha=0.8,
               label=f"Pooled mean AUC = {pooled_mean:.4f} (25 folds, 5 seeds)")

    ax.set_xticks(range(len(seeds)))
    ax.set_xticklabels([f"seed={s}" for s in seeds])
    ax.set_ylabel("Fold AUC", fontsize=11)
    title_suffix = " (corrected age)" if CORRECTED else ""
    ax.set_title(f"Segmentation-free deployable pipeline{title_suffix}: AUC across 5 seeds x 5 folds",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.9, edgecolor="#ccc")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(min(0.75, min(a for aucs in fold_aucs_by_seed for a in aucs) - 0.03), 1.0)

    plt.tight_layout()
    out_name = "fig_seed_stability_corrected.png" if CORRECTED else "fig_seed_stability.png"
    out = FIG_DIR / out_name
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
