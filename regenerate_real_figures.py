"""
regenerate_real_figures.py

Rebuilds the figures that were previously synthetic/hardcoded, using only
data verified from real model runs:
  - fig4_roc_real.png   : overall ROC per model, from real_confusion_and_roc.json
  - fig5_confusion_matrix.png : real confusion matrices (BrainFusionLite vs
    EfficientNet-B0 image-only), from real_confusion_and_roc.json
  - fig8_ablation.png   : real ablation AUCs (all_results.json + ablation_results.json)

Figure 7 (training curves) and the old Figure 9 (simulated Grad-CAM) are
intentionally NOT regenerated here -- they are dropped / replaced with the
real Grad-CAM images already in brats2020/results/gradcam/.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIG_DIR = Path("./brats2020/paper_figures")
RES_DIR = Path("./brats2020/results")

with open(RES_DIR / "real_confusion_and_roc.json") as f:
    REAL = json.load(f)
with open(RES_DIR / "all_results.json") as f:
    ALL_RESULTS = {r["name"]: r for r in json.load(f)}
with open(RES_DIR / "ablation_results.json") as f:
    ABLATION = {r["name"]: r for r in json.load(f)}

COLORS = {
    "ResNet-50 (T1ce only)":    "#E74C3C",
    "EfficientNet-B0 (4-mod)":  "#F39C12",
    "ViT-Small (4-mod)":        "#9B59B6",
    "Concat Fusion":            "#27AE60",
    "BrainFusionLite (ours)":   "#2980B9",
}

# ===========================================================================
# Figure 3 (real) — comparison bars, Accuracy/F1 corrected to best-AUC checkpoint
# ===========================================================================
def fig_comparison_bars_real():
    models = list(COLORS.keys())
    short_names = ["ResNet-50\n(T1ce only)", "EfficientNet-B0\n(4-mod)",
                   "ViT-Small\n(4-mod)", "Concat\nFusion", "BrainFusionLite\n(ours)"]
    aucs = [ALL_RESULTS[m]["auc"] for m in models]
    stds = [ALL_RESULTS[m]["auc_std"] for m in models]
    accs = [REAL[m]["overall_acc"] for m in models]
    f1s = [REAL[m]["overall_f1_macro"] for m in models]
    colors = [COLORS[m] for m in models]

    x = np.arange(len(models))
    width = 0.26

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - width, aucs, width, label="AUC", color=colors, alpha=0.95,
                edgecolor="white", linewidth=1.2,
                yerr=stds, capsize=4, error_kw={"linewidth": 1.5, "color": "#333"})
    b2 = ax.bar(x, accs, width, label="Accuracy", color=colors, alpha=0.65,
                edgecolor="white", linewidth=1.2, hatch="//")
    b3 = ax.bar(x + width, f1s, width, label="F1 macro", color=colors, alpha=0.45,
                edgecolor="white", linewidth=1.2, hatch="xx")

    for bar, v, s in zip(b1, aucs, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.005,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, v in zip(b2, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b3, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.axvline(x=4 - width*1.5, color="gold", linewidth=2, linestyle="--", alpha=0.7)
    ax.axvline(x=4 + width*1.5, color="gold", linewidth=2, linestyle="--", alpha=0.7)
    ax.axvspan(4 - width*1.6, 4 + width*1.6, alpha=0.08, color="gold")
    ax.text(4, 0.15, "Proposed", ha="center", va="bottom", fontsize=9,
            color="#B8860B", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gold"))

    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x); ax.set_xticklabels(short_names, fontsize=10)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Figure 3: Model Performance Comparison — 5-Fold Cross-Validation\n"
                  "(Accuracy/F1 corrected to each model's real best-AUC checkpoint)",
                  fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    legend_patches = [
        plt.matplotlib.patches.Patch(facecolor="gray", alpha=0.95, label="AUC (±std)"),
        plt.matplotlib.patches.Patch(facecolor="gray", alpha=0.65, hatch="//", label="Accuracy"),
        plt.matplotlib.patches.Patch(facecolor="gray", alpha=0.45, hatch="xx", label="F1 macro"),
    ]
    ax.legend(handles=legend_patches, loc="upper left", fontsize=10, framealpha=0.9, edgecolor="#ccc")

    plt.tight_layout()
    out = FIG_DIR / "fig3_comparison_bars.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ===========================================================================
# Figure 4 (real) — overall ROC per model, from actual checkpoint predictions
# ===========================================================================
def fig_roc_real():
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random (AUC=0.50)", alpha=0.5)
    for name, col in COLORS.items():
        d = REAL[name]
        auc = ALL_RESULTS[name]["auc"]
        lw = 2.6 if "BrainFusion" in name else 1.8
        ls = "-" if "BrainFusion" in name else "--"
        ax.plot(d["roc_fpr"], d["roc_tpr"], color=col, lw=lw, linestyle=ls,
                 label=f"{name} (AUC={auc:.4f})")
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.01])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title("Figure 4: ROC Curves — All Models\n"
                  "(pooled predictions across 5 validation folds, from saved checkpoints)",
                  fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.92)
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    out = FIG_DIR / "fig4_roc_real.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ===========================================================================
# Figure 5 (real) — confusion matrices
# ===========================================================================
def fig_confusion_real():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("Figure 5: Confusion Matrices — 5-Fold Pooled Predictions (Real)",
                 fontsize=13, fontweight="bold")

    names = ["BrainFusionLite (ours)", "EfficientNet-B0 (4-mod)"]
    labels = ["LGG (Neg)", "HGG (Pos)"]

    for ax, name in zip(axes, names):
        cm = np.array(REAL[name]["confusion_matrix"])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        base_color = "#2980B9" if "Brain" in name else "#E67E22"
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#FDFEFE", base_color])
        im = ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
        for i in range(2):
            for j in range(2):
                color = "white" if cm_norm[i, j] > 0.6 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)",
                        ha="center", va="center", fontsize=13, fontweight="bold", color=color)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=11); ax.set_yticklabels(labels, fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=11); ax.set_ylabel("True Label", fontsize=11)
        sens_lgg = cm[0, 0] / cm[0].sum()
        sens_hgg = cm[1, 1] / cm[1].sum()
        ax.set_title(f"{name}\nAUC={ALL_RESULTS[name]['auc']:.4f}  |  Acc={REAL[name]['overall_acc']:.4f}\n"
                     f"LGG Recall={sens_lgg:.3f}  |  HGG Recall={sens_hgg:.3f}",
                     fontsize=10, fontweight="bold")
    plt.tight_layout()
    out = FIG_DIR / "fig5_confusion_matrix.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ===========================================================================
# Figure 8 (real) — ablation study
# ===========================================================================
def fig_ablation_real():
    variants = [
        "Image only\n(EfficNet-B0)",
        "Metadata only\n(MLP)",
        "Concat\nFusion",
        "XAttn\n1 head",
        "XAttn 4 heads\nno FFN",
        "BrainFusion\nLite (ours)",
    ]
    aucs = [
        ALL_RESULTS["EfficientNet-B0 (4-mod)"]["auc"],
        ABLATION["Metadata only (MLP, no image)"]["auc"],
        ALL_RESULTS["Concat Fusion"]["auc"],
        ABLATION["Cross-attention 1 head"]["auc"],
        ABLATION["Cross-attention 4 heads no FFN"]["auc"],
        ALL_RESULTS["BrainFusionLite (ours)"]["auc"],
    ]
    cols = ["#BDC3C7", "#E74C3C", "#27AE60", "#F39C12", "#8E44AD", "#2980B9"]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(variants, aucs, color=cols, edgecolor="white", linewidth=1.5, width=0.55)
    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_ylim(0.85, 1.0)
    ax.set_ylabel("Mean AUC (5-Fold CV)", fontsize=12)
    ax.set_title("Figure 8: Ablation Study — Real 5-Fold CV Results\n"
                  "(Note: BrainFusionLite trained 30 epochs; all other variants trained 10 epochs — see text)",
                  fontsize=11, fontweight="bold")
    ax.axhline(aucs[-1], color="#2980B9", linestyle="--", linewidth=1.5, alpha=0.6)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    out = FIG_DIR / "fig8_ablation.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ===========================================================================
# Figure 10 (real) — leakage-free re-analysis: clinical vs. retrospective
# metadata, for both the concat baseline and the proposed fusion model.
# ===========================================================================
def fig_leakage_comparison_real():
    with open(RES_DIR / "clinical_results.json") as f:
        CLINICAL = {r["name"]: r for r in json.load(f)}
    with open(RES_DIR / "attention_correction_results.json") as f:
        ATTN_FIX = {r["name"]: r for r in json.load(f)}

    image_only_auc = ALL_RESULTS["EfficientNet-B0 (4-mod)"]["auc"]
    image_only_std = ALL_RESULTS["EfficientNet-B0 (4-mod)"]["auc_std"]
    age_only = CLINICAL["Age-only / clinically-valid metadata-only (MLP, no image)"]
    all_meta = ABLATION["Metadata only (MLP, no image)"]
    concat_clin = CLINICAL["Concat Fusion (clinical)"]
    concat_retro = ALL_RESULTS["Concat Fusion"]
    film_clin = ATTN_FIX["FiLM Fusion (clinical)"]
    bfl_clin_orig = CLINICAL["BrainFusionLite (clinical, proposed)"]
    bfl_retro = ALL_RESULTS["BrainFusionLite (ours)"]
    bfl_v2_clin = ATTN_FIX["BrainFusionLite v2 (clinical, real spatial cross-attention)"]

    labels = [
        "Image only\n(no metadata)",
        "Age-only /\nclinically valid\nmetadata-only",
        "All-metadata\n(retrospective,\nincl. leakage)",
        "Concat Fusion\n(clinical)",
        "Concat Fusion\n(retrospective)",
        "FiLM Fusion\n(clinical)",
        "Proposed Fusion\n(clinical, ORIGINAL\ndegenerate attn.)",
        "Proposed Fusion\n(retrospective,\nORIGINAL design)",
        "Proposed FusionV2\n(clinical, CORRECTED\nattn. -- headline)",
    ]
    aucs = [image_only_auc, age_only["auc"], all_meta["auc"],
            concat_clin["auc"], concat_retro["auc"], film_clin["auc"],
            bfl_clin_orig["auc"], bfl_retro["auc"], bfl_v2_clin["auc"]]
    stds = [image_only_std, age_only["auc_std"], all_meta["auc_std"],
            concat_clin["auc_std"], concat_retro["auc_std"], film_clin["auc_std"],
            bfl_clin_orig["auc_std"], bfl_retro["auc_std"], bfl_v2_clin["auc_std"]]
    # clinically valid / unaffected = solid; retrospective (includes
    # Survival_days + Extent_of_Resection leakage) = hatched, flagged red edge.
    # The corrected model (last bar) gets its own color to stand out as the
    # paper's actual proposed model.
    hatch    = [None, None, "\\\\", None, "\\\\", None, "..", "\\\\", None]
    colors   = ["#BDC3C7", "#16A085", "#C0392B", "#27AE60", "#C0392B", "#8E44AD",
                "#2980B9", "#C0392B", "#F1C40F"]

    fig, ax = plt.subplots(figsize=(14, 5.8))
    bars = ax.bar(labels, aucs, color=colors, edgecolor="white", linewidth=1.5,
                  hatch=hatch, width=0.62, yerr=stds, capsize=4,
                  error_kw={"linewidth": 1.3, "color": "#333"})
    for bar, v, s in zip(bars, aucs, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.006,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylim(0.60, 1.05)
    ax.set_ylabel("Mean AUC (5-fold CV)", fontsize=12)
    ax.set_title("Figure 10: Clinically Valid vs. Retrospective Metadata,\n"
                 "and Corrected (Real Multi-Token) vs. Original (Degenerate) Attention\n"
                 "(hatched red = retrospective/leaky, non-deployable; dotted purple = "
                 "original single-token design, math flawed; gold = paper's actual proposed model)",
                 fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    legend_patches = [
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="black", label="Clinically valid (inference-time)"),
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="black", hatch="\\\\", label="Retrospective (includes leakage)"),
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="black", hatch="..", label="Original design (degenerate softmax)"),
        plt.matplotlib.patches.Patch(facecolor="#F1C40F", edgecolor="black", label="Corrected design -- headline result"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8.5, framealpha=0.92)
    plt.xticks(fontsize=7.8)
    plt.tight_layout()
    out = FIG_DIR / "fig10_leakage_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


# ===========================================================================
# Figure 11 (real) — cost of removing the mask-selection oracle
# ===========================================================================
def fig_segfree_comparison_real():
    with open(RES_DIR / "attention_correction_results.json") as f:
        ATTN_FIX = {r["name"]: r for r in json.load(f)}
    with open(RES_DIR / "segfree_results.json") as f:
        SEGFREE = {r["name"]: r for r in json.load(f)}

    image_only_oracle = ALL_RESULTS["EfficientNet-B0 (4-mod)"]
    image_only_segfree = SEGFREE["Image only (EfficientNet-B0, segmentation-free slices)"]
    bfl_v2_oracle = ATTN_FIX["BrainFusionLite v2 (clinical, real spatial cross-attention)"]
    bfl_v2_segfree = SEGFREE["BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)"]

    labels = [
        "Image only\n(oracle mask\nslice selection)",
        "Image only\n(segmentation-free\nslice selection)",
        "BrainFusionLiteV2\n(oracle mask\nslice selection)",
        "BrainFusionLiteV2\n(segmentation-free,\nfull correction)",
    ]
    aucs = [image_only_oracle["auc"], image_only_segfree["auc"],
            bfl_v2_oracle["auc"], bfl_v2_segfree["auc"]]
    stds = [image_only_oracle["auc_std"], image_only_segfree["auc_std"],
            bfl_v2_oracle["auc_std"], bfl_v2_segfree["auc_std"]]
    hatch  = ["..", None, "..", None]
    colors = ["#BDC3C7", "#7F8C8D", "#8E44AD", "#F1C40F"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(labels, aucs, color=colors, edgecolor="white", linewidth=1.5,
                  hatch=hatch, width=0.55, yerr=stds, capsize=4,
                  error_kw={"linewidth": 1.3, "color": "#333"})
    for bar, v, s in zip(bars, aucs, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.006,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylim(0.60, 1.05)
    ax.set_ylabel("Mean AUC (5-fold CV)", fontsize=12)
    ax.set_title("Figure 11: Cost of Removing the Expert-Mask Slice-Selection Oracle\n"
                 "(dotted purple/grey = trained on oracle mask-selected slices; "
                 "gold = fully corrected, deployable result)",
                 fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)
    legend_patches = [
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="black", hatch="..", label="Oracle (expert tumor mask) slice selection"),
        plt.matplotlib.patches.Patch(facecolor="white", edgecolor="black", label="Segmentation-free slice selection"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=9, framealpha=0.92)
    plt.tight_layout()
    out = FIG_DIR / "fig11_segfree_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    fig_comparison_bars_real()
    fig_roc_real()
    fig_confusion_real()
    fig_ablation_real()
    fig_leakage_comparison_real()
    fig_segfree_comparison_real()
    print("Done.")
