"""
segfree_experiments.py — Removes the mask-based slice-selection oracle
flagged in peer review.

Reviewer concern: build_slice_cache() (stage2_preprocessing.py) selects, for
each volume, the axial slice with the maximum EXPERT TUMOR MASK pixel count.
Expert segmentation masks are not available before classification in a real
diagnostic workflow -- using them at preprocessing time hands the model an
oracle-selected, tumor-centered input and makes reported performance
unrepresentative of a deployable system.

Fix implemented in stage2_preprocessing.py: build_slice_cache_no_mask() /
brain_tissue_pixels() select the slice with the largest brain-tissue
footprint computed purely from the raw image intensities -- it never reads
f["mask"], so it is computable identically at real deployment time.

Comparison against the oracle cache (see slice_selection_comparison.txt):
  - Only 3/369 volumes (0.8%) get the exact same slice as the oracle.
  - Mean |slice index difference| = 15.07 (median 14).
  - The segmentation-free slices retain only 65.7% of the oracle's total
    tumor-mask pixel content, and MISS the tumor entirely (0 tumor pixels)
    for 28/369 volumes (7.6%).
This is a real, non-trivial change to the input distribution, not a
relabeling exercise -- so every model must be retrained on it, not just
re-evaluated.

This script retrains, under the identical 5-fold protocol used throughout
this paper (StratifiedKFold seed=42, 10 epochs, batch_size=8, AdamW
lr=3e-4, WeightedRandomSampler + class-weighted cross-entropy):
  1. EfficientNet-B0 (4-mod, image only) on segmentation-free slices --
     isolates the cost of removing the mask oracle from the image branch
     alone (metadata-free, so unaffected by the earlier leakage fix).
  2. BrainFusionLiteV2 (clinical, real spatial cross-attention) on
     segmentation-free slices -- this paper's actual proposed model, now
     addressing all three peer-review corrections simultaneously: (a)
     clinically valid metadata only, (b) mathematically genuine multi-token
     attention, (c) segmentation-free slice selection.

Results saved to brats2020/results/segfree_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import (
    CACHE_FILE_NO_MASK, META_CSV, META_COLS_CLINICAL,
    build_slice_cache_no_mask, load_slice_cache,
)
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, EfficientNetImageOnly
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "segfree_results.json"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    args = ap.parse_args()

    df = pd.read_csv(META_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK) if CACHE_FILE_NO_MASK.exists() else build_slice_cache_no_mask()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)   # = 1 (Age_norm only)
    print(f"Using segmentation-free slice cache: {CACHE_FILE_NO_MASK}", flush=True)
    print(f"Clinically valid metadata columns: {META_COLS_CLINICAL} (meta_in={meta_in})", flush=True)

    print("\nLoading full dataset into RAM (segmentation-free slices, clinical metadata)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples "
          f"(HGG={int(mem_ds.label_array.sum())} LGG={int((mem_ds.label_array==0).sum())})\n", flush=True)

    if args.smoke:
        idx = np.arange(40)
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        args.epochs = 1

    specs = [
        ("Image only (EfficientNet-B0, segmentation-free slices)",
         lambda: EfficientNetImageOnly()),
        ("BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)",
         lambda: BrainFusionLiteV2(meta_in=meta_in)),
    ]

    results = []
    out_file = RESULTS_DIR / ("segfree_smoke.json" if args.smoke else "segfree_results.json")
    for name, model_fn in specs:
        res = run_variant(name, model_fn, mem_ds, epochs=args.epochs, batch_size=8, lr=3e-4,
                           device=device)
        results.append(res)
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSegmentation-free results saved -> {out_file}", flush=True)
    print(f"\n{'='*75}", flush=True)
    print("  SEGMENTATION-FREE SLICE SELECTION -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for r in results:
        print(f"  {r['name']:<65} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f} "
              f"Acc={r['acc']:.4f} F1={r['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
