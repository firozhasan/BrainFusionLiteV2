"""
segfree_fusion_comparison.py -- Fills the one genuine gap peer review
identified in the main-text results: Table V's fusion-mechanism comparison
(Concat Fusion, FiLM Fusion, BrainFusionLiteV2) has only ever been run under
expert-mask ORACLE slice selection, never under the segmentation-free,
deployable slice-selection heuristic of Section III-C. Age-only and
image-only baselines already exist under segmentation-free slices (Table VI,
Table I-B), and BrainFusionLiteV2's own segmentation-free number is Table
VII-B's 5-seed pooled figure -- but Concat and FiLM were never retrained on
segmentation-free slices, so no single main-text table could previously show
age-only, image-only, Concat, FiLM, and BrainFusionLiteV2 side by side under
one consistent, deployable protocol.

This script trains exactly the two missing configurations -- Concat Fusion
and FiLM Fusion, segmentation-free slices, corrected-age metadata -- under
the identical protocol used everywhere else in this paper (StratifiedKFold
k=5, 10 epochs, batch=8, AdamW lr=3e-4, CosineAnnealingLR, WeightedRandom-
Sampler + class-weighted cross-entropy), seeds 42 and 123 to match Table V's
2-seed pooled convention exactly, so the new segmentation-free comparison is
an apples-to-apples counterpart to Table V rather than a differently-powered
one-off.

Results saved to brats2020/results/segfree_fusion_comparison_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, ConcatFusion, FiLMFusion
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "segfree_fusion_comparison_results.json"
SEEDS = [42, 123]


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
    print("Loading full dataset into RAM (corrected age, SEGMENTATION-FREE slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples\n", flush=True)

    epochs = args.epochs
    seeds = SEEDS
    out_file = RESULTS_FILE
    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=40, replace=False))
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        epochs = 1
        seeds = [42]
        out_file = RESULTS_DIR / "segfree_fusion_comparison_smoke.json"

    # Reuse any already-completed (seed, name) pairs rather than retraining them.
    existing = {}
    if out_file.exists() and not args.smoke:
        with open(out_file) as f:
            prior = json.load(f)
        for r in prior:
            existing[(r["seed"], r["name"])] = r
        if existing:
            print(f"Reusing {len(existing)} already-completed runs", flush=True)

    specs = [
        ("Concat Fusion (corrected age, segmentation-free)", lambda: ConcatFusion(meta_in=meta_in)),
        ("FiLM Fusion (corrected age, segmentation-free)", lambda: FiLMFusion(meta_in=meta_in)),
    ]

    results = []
    for seed in seeds:
        for name, model_fn in specs:
            if (seed, name) in existing:
                results.append(existing[(seed, name)])
                continue
            res = run_variant(name, model_fn, mem_ds, epochs=epochs, batch_size=8, lr=3e-4,
                               device=device, seed=seed)
            results.append(res)
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    print(f"\n{'='*75}", flush=True)
    print("  SEGMENTATION-FREE FUSION-MECHANISM COMPARISON -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for name, _ in specs:
        aucs = [r["auc"] for r in results if r["name"] == name]
        pooled_folds = [a for r in results if r["name"] == name for a in r["fold_aucs"]]
        print(f"  {name:<55} per-seed AUCs={['%.4f'%a for a in aucs]}  "
              f"pooled mean={np.mean(pooled_folds):.4f}+/-{np.std(pooled_folds):.4f} (n={len(pooled_folds)})", flush=True)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
