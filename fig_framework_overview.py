"""
fig_framework_overview.py -- Generates a conceptual diagram showing the
paper's single, unified narrative: a deployment-oriented evaluation
framework, realized concretely in BrainFusionLiteV2, validated by the
empirical findings that result. Referenced as Fig. 1 (before the
architecture diagram) to make the framework/architecture relationship
visually explicit rather than relying on prose alone.

Saved to brats2020/paper_figures/fig_framework_overview.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path("./brats2020/paper_figures/fig_framework_overview.png")


def box(ax, xy, w, h, text, fc="#EAF1FB", ec="#2A5DA8", fontsize=8.5, weight="normal"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.3, edgecolor=ec, facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
             fontsize=fontsize, weight=weight, color="#1A1A1A", wrap=True)


def arrow(ax, start, end):
    a = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                         linewidth=1.3, color="#444444")
    ax.add_patch(a)


def main():
    fig, ax = plt.subplots(figsize=(4.6, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 15)
    ax.axis("off")

    # Problem
    box(ax, (1.0, 13.0), 8.0, 1.4,
        "Problem: multimodal glioma grading is often evaluated under\n"
        "conditions that do not hold at deployment",
        fc="#FBEAEA", ec="#B33A3A", fontsize=8)
    arrow(ax, (5.0, 13.0), (5.0, 12.1))

    # Proposed framework
    box(ax, (0.6, 9.6), 8.8, 2.4,
        "Proposed Framework\n"
        "leakage-free metadata  |  verifiable fusion mechanism\n"
        "segmentation-free preprocessing  |  multi-seed statistical testing\n"
        "calibration  |  leave-site-out validation",
        fc="#EAF1FB", ec="#2A5DA8", fontsize=8, weight="bold")
    arrow(ax, (5.0, 9.6), (5.0, 8.7))

    box(ax, (2.0, 8.0), 6.0, 0.7, "realized concretely in",
        fc="none", ec="none", fontsize=8)
    arrow(ax, (5.0, 8.0), (5.0, 7.3))

    # BrainFusionLiteV2
    box(ax, (1.0, 5.4), 8.0, 1.9,
        "BrainFusionLiteV2\n"
        "(single-slice) + MultiSliceBrainFusionLiteV2\n"
        "(multi-slice extension, same framework)",
        fc="#EAF7EC", ec="#2E7D46", fontsize=8, weight="bold")
    arrow(ax, (5.0, 5.4), (5.0, 4.5))

    # Empirical findings
    box(ax, (0.6, 2.2), 8.8, 2.3,
        "Empirical Findings\n"
        "fusion mechanism: null result  |  site confound: quantified (97%)\n"
        "leave-site-out: reassuring  |  multi-slice: modest, real gain",
        fc="#FFF6E6", ec="#B8860B", fontsize=8)
    arrow(ax, (5.0, 2.2), (5.0, 1.3))

    # Deployment
    box(ax, (1.5, 0.2), 7.0, 1.1,
        "Trustworthy, deployment-realistic evaluation",
        fc="#F0EAFB", ec="#6A3AB3", fontsize=8.5, weight="bold")

    plt.tight_layout(pad=0.3)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT, dpi=220, bbox_inches="tight")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
