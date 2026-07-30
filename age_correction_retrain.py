"""
age_correction_retrain.py — Quantifies how much of the paper's reported
performance was attributable to the Age missingness artifact documented in
build_metadata_age_corrected.py, by retraining under corrected age
imputation and comparing directly to the original (leaky) numbers.

Two models, both under the identical protocol used throughout this paper
(StratifiedKFold(5, seed=42), 10 epochs, batch=8, lr=3e-4, AdamW,
CosineAnnealingLR, WeightedRandomSampler + class-weighted CrossEntropyLoss),
using brats2020/metadata_age_corrected.csv (random-from-observed-
distribution age imputation) instead of metadata.csv (constant-median
imputation):

  1. Age-only MLP (corrected)      -- compare to the original 0.9071
  2. BrainFusionLiteV2 (corrected, clinical, segmentation-free, deployable)
                                     -- compare to the original 0.9365

Results saved to brats2020/results/age_correction_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset
from ablation_study import MetadataOnlyModel, run_variant

sys.stdout.reconfigure(line_buffering=True)

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR   = Path("./brats2020/results")
RESULTS_FILE  = RESULTS_DIR / "age_correction_results.json"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)
    print("Loading full dataset into RAM (corrected age, segmentation-free slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples\n", flush=True)

    epochs = args.epochs
    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=40, replace=False))
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        epochs = 1

    specs = [
        ("Age-only MLP (corrected imputation)", lambda: MetadataOnlyModel(meta_in=meta_in)),
        ("BrainFusionLiteV2 (corrected age, seg.-free, deployable)",
         lambda: BrainFusionLiteV2(meta_in=meta_in)),
    ]

    results = []
    out_file = RESULTS_DIR / ("age_correction_smoke.json" if args.smoke else "age_correction_results.json")
    for name, model_fn in specs:
        res = run_variant(name, model_fn, mem_ds, epochs=epochs, batch_size=8, lr=3e-4,
                           device=device, seed=42)
        results.append(res)
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    comparison = {
        "age_only_mlp": {"corrected": results[0]["auc"], "corrected_std": results[0]["auc_std"],
                          "original_leaky": 0.9071},
        "fused_deployable": {"corrected": results[1]["auc"], "corrected_std": results[1]["auc_std"],
                              "original_leaky": 0.9365},
    }
    out = {"results": results, "comparison": comparison}
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*75}", flush=True)
    print("  AGE-MISSINGNESS CORRECTION -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    print(f"  Age-only MLP:  corrected={results[0]['auc']:.4f}+/-{results[0]['auc_std']:.4f}  "
          f"vs. original (leaky)=0.9071", flush=True)
    print(f"  Fused deployable: corrected={results[1]['auc']:.4f}+/-{results[1]['auc_std']:.4f}  "
          f"vs. original (leaky)=0.9365", flush=True)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
