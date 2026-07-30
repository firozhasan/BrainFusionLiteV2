"""
fig_clinical_workflow_v2.py -- Simplified, larger clinical-deployment
workflow figure for the 6-page ICCE submission (generate_icce_paper_6page.py
only; the original fig_clinical_workflow.png used by generate_icce_paper.py
and generate_paper_ieee2col.py is left untouched).

Addresses a peer-review note that the original 6-box, single-row figure
(2179x400px, a 5.45:1 aspect ratio) becomes too small to read once shrunk to
a single ~3.4in IEEE two-column width: at that width the original's per-box
subtitle text is well under printable size.

Fix: a 2-row x 3-column wrapped layout (nearly 2:1 aspect ratio instead of
5.45:1), letting each box be drawn much larger at the same print width; every
per-box subtitle line is dropped (that was exactly the "small internal text"
flagged as unreadable) so each box carries only its single, large-font label,
simplified to the reviewer's exact wording: MRI + age -> BrainFusionLiteV2 ->
calibrated probability -> high-sensitivity threshold -> radiologist review ->
final decision. This also fixes a naming inconsistency in the original figure,
which labeled the model step "BrainFusionLite" (missing "V2").

Saved to brats2020/paper_figures/fig_clinical_workflow_v2.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path("./brats2020/paper_figures/fig_clinical_workflow_v2.png")

BOXES = [
    # (row, col, label, color)
    (0, 0, "1. MRI + Age", "#D9E2F3"),
    (0, 1, "2. BrainFusionLiteV2", "#FBE0CE"),
    (0, 2, "3. Calibrated\nProbability", "#D9E2F3"),
    (1, 0, "4. High-Sensitivity\nThreshold", "#D9E2F3"),
    (1, 1, "5. Radiologist\nReview", "#D6EAD8"),
    (1, 2, "6. Final Decision", "#D6EAD8"),
]

BOX_W, BOX_H = 3.3, 1.55
COL_GAP, ROW_GAP = 0.55, 1.15
FONT_SIZE = 20
MODEL_BOX_FONT_SIZE = 17

fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=300)
ax.set_xlim(-0.3, 3 * BOX_W + 2 * COL_GAP + 0.3)
ax.set_ylim(-0.3, 2 * BOX_H + ROW_GAP + 0.3)
ax.axis("off")
ax.invert_yaxis()  # row 0 (top) drawn above row 1 (bottom)

centers = {}
for row, col, label, color in BOXES:
    x0 = col * (BOX_W + COL_GAP)
    y0 = row * (BOX_H + ROW_GAP)
    box = FancyBboxPatch(
        (x0, y0), BOX_W, BOX_H,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=2.2, edgecolor="#333333", facecolor=color,
    )
    ax.add_patch(box)
    fs = MODEL_BOX_FONT_SIZE if "BrainFusionLiteV2" in label else FONT_SIZE
    ax.text(
        x0 + BOX_W / 2, y0 + BOX_H / 2, label,
        ha="center", va="center", fontsize=fs, fontweight="bold",
        color="#1a1a1a",
    )
    centers[(row, col)] = (x0, y0)


def h_arrow(row, col_from, col_to):
    x0 = col_from * (BOX_W + COL_GAP) + BOX_W
    x1 = col_to * (BOX_W + COL_GAP)
    y = row * (BOX_H + ROW_GAP) + BOX_H / 2
    ax.add_patch(FancyArrowPatch(
        (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=32,
        linewidth=2.4, color="#333333",
    ))


def wrap_arrow(col, row_from, row_to):
    x = col * (BOX_W + COL_GAP) + BOX_W / 2
    y0 = row_from * (BOX_H + ROW_GAP) + BOX_H
    y1 = row_to * (BOX_H + ROW_GAP)
    ax.add_patch(FancyArrowPatch(
        (x, y0), (x, y1), arrowstyle="-|>", mutation_scale=32,
        linewidth=2.4, color="#333333", connectionstyle="arc3,rad=0",
    ))


h_arrow(0, 0, 1)
h_arrow(0, 1, 2)
wrap_arrow(2, 0, 1)
h_arrow(1, 0, 1)
h_arrow(1, 1, 2)

plt.tight_layout(pad=0.4)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, transparent=True, bbox_inches="tight")
print(f"Saved -> {OUT}")

from PIL import Image
im = Image.open(OUT)
print(f"Size: {im.size}")
