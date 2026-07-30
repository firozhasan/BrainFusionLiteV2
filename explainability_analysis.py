"""
explainability_analysis.py — Addresses the peer-review comment that this
paper's explainability evidence was underdeveloped: four qualitative,
all-correct Grad-CAM examples at a single low-resolution target layer,
with no quantitative tumor-mask overlap, no per-modality attribution, no
comparison of correct vs. incorrect cases, and no failure-mode analysis.

This script runs on the fully corrected model (BrainFusionLiteV2, clinical,
segmentation-free slices) and, with no additional training, produces:

  1. Grad-CAM at TWO target layers: the final MBConv block (7x7, matching
     the original single-resolution analysis) and an earlier block (14x14,
     2x the spatial resolution) -- a real "higher-resolution target layer"
     as the reviewer requested, not just a claim of one.
  2. The model's OWN genuine attention weights from the corrected
     SpatialCrossAttentionFusion module (Section IV-D2) reshaped to a 7x7
     map -- a complementary explanation method that is not a post-hoc
     gradient approximation but the actual mechanism the model uses to
     route image information.
  3. Quantitative tumor-mask overlap (Dice coefficient) between each of the
     three maps above and the real ground-truth tumor segmentation mask,
     computed for every one of the 369 subjects (via 5-fold out-of-fold
     checkpoint reload), broken down by whether the prediction was correct.
  4. Per-modality occlusion attribution: for each of the 4 MRI channels,
     zero it out and measure the resulting drop in the model's predicted
     probability for its own predicted class -- a real, quantified
     per-modality importance score, which overlaying one Grad-CAM map on
     four channels (as the original figure did) cannot provide.
  5. Qualitative panels for BOTH correct and incorrect predictions (one
     correct HGG, one correct LGG, one missed HGG false negative, one
     misclassified LGG false positive) -- failure modes, not only
     successes.
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import h5py
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from pytorch_grad_cam import GradCAM

from stage2_preprocessing import (
    load_slice_cache, META_CSV, CACHE_FILE_NO_MASK, META_COLS_CLINICAL,
    DATA_DIR, IMG_SIZE,
)
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, FullSubset

RESULTS_DIR = Path("./brats2020/results")
FIG_DIR = Path("./brats2020/paper_figures")
CKPT_DIR = Path("./brats2020/checkpoints/seed42/BrainFusionLiteV2_corrected_age_seg.-free_deployable")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")

MODALITY_NAMES = ["FLAIR", "T1", "T1ce", "T2"]


class FixedMetaWrapper(nn.Module):
    """Wraps BrainFusionLiteV2 so GradCAM only sees the image input (metadata fixed)."""
    def __init__(self, model, fixed_meta):
        super().__init__()
        self.model = model
        self.fixed_meta = fixed_meta

    def forward(self, x):
        return self.model(x, self.fixed_meta)


def load_mask(volume_id: int, slice_idx: int) -> np.ndarray:
    path = DATA_DIR / f"volume_{volume_id}_slice_{slice_idx}.h5"
    with h5py.File(path, "r") as f:
        mask = f["mask"][:]              # (240, 240, 3)
    union = (mask.sum(axis=-1) > 0).astype(np.float32)   # (240, 240)
    union = cv2.resize(union, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    return union   # (224, 224), binary


def dice(map_bin: np.ndarray, mask_bin: np.ndarray) -> float:
    inter = (map_bin * mask_bin).sum()
    denom = map_bin.sum() + mask_bin.sum()
    if denom == 0:
        return float("nan")   # both empty -- undefined, not zero
    return float(2 * inter / denom)


def binarize_map(m: np.ndarray, frac_of_max: float = 0.5) -> np.ndarray:
    thresh = m.max() * frac_of_max
    return (m >= thresh).astype(np.float32)


def get_attention_map(model, image_input, meta_input):
    with torch.no_grad():
        logits, attn_w = model(image_input, meta_input, return_attn=True)   # attn_w: [1, heads, 1, 49]
    attn = attn_w.mean(dim=1).squeeze().reshape(7, 7).cpu().numpy()          # average over heads -> [7,7]
    attn_up = cv2.resize(attn, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return _norm01(attn_up), logits


def _norm01(x):
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn + 1e-8)


def occlusion_importance(model, image_input, meta_input, pred_class):
    with torch.no_grad():
        base_logits = model(image_input, meta_input)
        base_prob = torch.softmax(base_logits, dim=1)[0, pred_class].item()
    importances = {}
    for c, name in enumerate(MODALITY_NAMES):
        occluded = image_input.clone()
        occluded[:, c, :, :] = occluded[:, c, :, :].mean()   # replace with channel mean (not zero, avoids OOD black)
        with torch.no_grad():
            occ_logits = model(occluded, meta_input)
            occ_prob = torch.softmax(occ_logits, dim=1)[0, pred_class].item()
        importances[name] = float(base_prob - occ_prob)   # positive = modality supports the prediction
    return importances, base_prob


def main():
    device = torch.device("cpu")
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading dataset into RAM (segmentation-free slices, clinical metadata)...")
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    labels_all = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    per_subject = []   # list of dicts, one per subject

    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels_all), 1):
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()

        target_layer_lowres = [model.image_branch.backbone.blocks[-1]]   # 7x7
        target_layer_highres = [model.image_branch.backbone.blocks[4]]   # 14x14

        for local_i, idx in enumerate(val_idx):
            row = df.iloc[idx]
            volume_id = int(row["volume_id"])
            slice_idx = cache[str(volume_id)]["best_slice"] if str(volume_id) in cache else 77
            image, metadata, label = mem_ds[idx]
            img_input = image.unsqueeze(0).to(device)
            meta_input = metadata.unsqueeze(0).to(device)
            true_label = int(label.item())

            with torch.no_grad():
                logits = model(img_input, meta_input)
                probs = torch.softmax(logits, dim=1)[0]
                pred_class = int(logits.argmax(1).item())

            wrapper = FixedMetaWrapper(model, meta_input)
            cam_low = GradCAM(model=wrapper, target_layers=target_layer_lowres)(input_tensor=img_input)[0]
            cam_high = GradCAM(model=wrapper, target_layers=target_layer_highres)(input_tensor=img_input)[0]
            attn_map, _ = get_attention_map(model, img_input, meta_input)

            mask = load_mask(volume_id, slice_idx)
            has_tumor_pixels = mask.sum() > 0

            dice_low = dice(binarize_map(cam_low), mask)
            dice_high = dice(binarize_map(cam_high), mask)
            dice_attn = dice(binarize_map(attn_map), mask)

            occ_importance, base_prob = occlusion_importance(model, img_input, meta_input, pred_class)

            per_subject.append({
                "volume_id": volume_id, "slice": int(slice_idx),
                "true_label": true_label, "pred_label": pred_class,
                "correct": true_label == pred_class,
                "prob_hgg": float(probs[1].item()),
                "mask_has_tumor": bool(has_tumor_pixels),
                "dice_gradcam_lowres": dice_low, "dice_gradcam_highres": dice_high,
                "dice_attention": dice_attn,
                "occlusion_importance": occ_importance,
            })
        print(f"  Fold {fold}: processed {len(val_idx)} subjects")

    df_res = pd.DataFrame(per_subject)
    df_res.to_json(RESULTS_DIR / "explainability_per_subject_corrected.json", orient="records", indent=2)

    # --- Aggregate stats: correct vs incorrect ---
    print(f"\n{'='*70}\n  QUANTITATIVE OVERLAP: Dice(explanation map, tumor mask)\n{'='*70}")
    summary = {}
    for col in ["dice_gradcam_lowres", "dice_gradcam_highres", "dice_attention"]:
        overall = df_res[col].mean(skipna=True)
        correct_mean = df_res.loc[df_res["correct"], col].mean(skipna=True)
        incorrect_mean = df_res.loc[~df_res["correct"], col].mean(skipna=True)
        n_valid = df_res[col].notna().sum()
        print(f"  {col:<22} overall={overall:.4f} (n={n_valid})  correct={correct_mean:.4f}  incorrect={incorrect_mean:.4f}")
        summary[col] = {"overall": float(overall), "correct": float(correct_mean),
                         "incorrect": float(incorrect_mean), "n_valid": int(n_valid)}

    n_zero_tumor = int((~df_res["mask_has_tumor"]).sum())
    print(f"\n  Subjects with ZERO tumor pixels in the model's actual input slice: "
          f"{n_zero_tumor}/{len(df_res)} ({100*n_zero_tumor/len(df_res):.1f}%) "
          f"-- Dice is undefined (NaN) for these, not zero.")

    print(f"\n{'='*70}\n  PER-MODALITY OCCLUSION IMPORTANCE (mean over all subjects)\n{'='*70}")
    occ_df = pd.DataFrame(list(df_res["occlusion_importance"]))
    occ_summary = {}
    for name in MODALITY_NAMES:
        m = occ_df[name].mean()
        m_correct = occ_df[name][df_res["correct"]].mean()
        m_incorrect = occ_df[name][~df_res["correct"]].mean()
        print(f"  {name:<6} mean_delta_prob={m:+.4f}  (correct={m_correct:+.4f}, incorrect={m_incorrect:+.4f})")
        occ_summary[name] = {"overall": float(m), "correct": float(m_correct), "incorrect": float(m_incorrect)}

    accuracy = df_res["correct"].mean()
    print(f"\nOverall accuracy (sanity check): {accuracy:.4f}")

    results = {
        "n_subjects": len(df_res), "accuracy": float(accuracy),
        "dice_overlap_summary": summary,
        "n_zero_tumor_pixel_subjects": n_zero_tumor,
        "occlusion_importance_summary": occ_summary,
    }
    with open(RESULTS_DIR / "explainability_summary_corrected.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {RESULTS_DIR / 'explainability_summary.json'}")

    # --- Qualitative figure: correct HGG, correct LGG, missed HGG (FN), misclassified LGG (FP) ---
    make_qualitative_figure(df_res, mem_ds, df, cache, device)


def make_qualitative_figure(df_res, mem_ds, df, cache, device):
    def pick(cond):
        sub = df_res[cond]
        return None if len(sub) == 0 else sub.iloc[0]

    cases = {
        "Correct HGG": pick((df_res.true_label == 1) & (df_res.correct)),
        "Correct LGG": pick((df_res.true_label == 0) & (df_res.correct)),
        "Missed HGG (FN)": pick((df_res.true_label == 1) & (~df_res.correct)),
        "Misclassified LGG (FP)": pick((df_res.true_label == 0) & (~df_res.correct)),
    }
    cases = {k: v for k, v in cases.items() if v is not None}
    if not cases:
        print("No cases found for qualitative figure.")
        return

    # need model to recompute maps for these specific picks (fold-appropriate checkpoint)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_of_idx = {}
    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), mem_ds.label_array), 1):
        for i in val_idx:
            fold_of_idx[i] = fold
    # map volume_id back to df row idx
    vol_to_idx = {int(df.iloc[i]["volume_id"]): i for i in range(len(df))}

    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.6 * n))
    if n == 1:
        axes = axes.reshape(1, -1)

    for row_i, (title, rec) in enumerate(cases.items()):
        idx = vol_to_idx[rec["volume_id"]]
        fold = fold_of_idx[idx]
        ckpt = CKPT_DIR / f"fold{fold}_best.pt"
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()

        image, metadata, label = mem_ds[idx]
        img_input = image.unsqueeze(0).to(device)
        meta_input = metadata.unsqueeze(0).to(device)
        wrapper = FixedMetaWrapper(model, meta_input)

        cam_low = GradCAM(model=wrapper, target_layers=[model.image_branch.backbone.blocks[-1]])(input_tensor=img_input)[0]
        cam_high = GradCAM(model=wrapper, target_layers=[model.image_branch.backbone.blocks[4]])(input_tensor=img_input)[0]
        attn_map, _ = get_attention_map(model, img_input, meta_input)
        mask = load_mask(rec["volume_id"], rec["slice"])

        flair = _norm01(image.cpu().numpy()[0])
        axes[row_i, 0].imshow(flair, cmap="gray")
        axes[row_i, 0].imshow(mask, cmap="Reds", alpha=0.35)

        axes[row_i, 1].imshow(flair, cmap="gray")
        axes[row_i, 1].imshow(cam_low, cmap="jet", alpha=0.45)

        axes[row_i, 2].imshow(flair, cmap="gray")
        axes[row_i, 2].imshow(cam_high, cmap="jet", alpha=0.45)

        axes[row_i, 3].imshow(flair, cmap="gray")
        axes[row_i, 3].imshow(attn_map, cmap="jet", alpha=0.45)

        # Column headers once, on the top row only (peer review: reduce
        # repeated annotation density -- was a full title on every row).
        if row_i == 0:
            axes[row_i, 0].set_title("FLAIR + Tumor Mask", fontsize=11)
            axes[row_i, 1].set_title("Grad-CAM 7x7", fontsize=11)
            axes[row_i, 2].set_title("Grad-CAM 14x14", fontsize=11)
            axes[row_i, 3].set_title("Model's Own Attention", fontsize=11)

        # Row label (case type) once, at the left edge of column 0.
        axes[row_i, 0].set_ylabel(title, fontsize=10, fontweight="bold")
        axes[row_i, 0].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for spine in axes[row_i, 0].spines.values():
            spine.set_visible(False)

        # Dice score: compact in-panel annotation instead of a long title.
        for col, dice in zip(
            (1, 2, 3),
            (rec["dice_gradcam_lowres"], rec["dice_gradcam_highres"], rec["dice_attention"]),
        ):
            axes[row_i, col].text(
                0.03, 0.06, f"Dice={dice:.2f}", transform=axes[row_i, col].transAxes,
                fontsize=9, color="white", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.55, edgecolor="none"),
            )

        for ax in axes[row_i]:
            ax.set_xticks([]); ax.set_yticks([])
        for col in (1, 2, 3):
            axes[row_i, col].axis("off")

    plt.tight_layout()
    out = FIG_DIR / "fig13_explainability_failure_modes_corrected.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved qualitative figure -> {out}")


if __name__ == "__main__":
    main()
