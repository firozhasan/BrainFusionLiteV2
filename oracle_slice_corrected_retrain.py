"""
oracle_slice_corrected_retrain.py — Redoes Table V's oracle-slice fusion
comparison (Concat Fusion, FiLM Fusion, BrainFusionLiteV2; the comparison
underlying peer-review comment #3's "architectural novelty is limited"
finding, AUC=0.9563 vs 0.9552, p=0.873) under the corrected age imputation
(build_metadata_age_corrected.py), since the original comparison used the
leaky, constant-median-imputed Age_norm.

Both seeds used in the original 2-seed pooled comparison (42, 123), oracle
slices (CACHE_FILE, expert-mask-guided, isolating fusion-mechanism
differences from the slice-selection question per Section VI-B), identical
protocol otherwise: StratifiedKFold(5), 10 epochs, batch=8, lr=3e-4, AdamW,
CosineAnnealingLR, WeightedRandomSampler + class-weighted CrossEntropyLoss
(ablation_study.run_variant).

Results saved to brats2020/results/oracle_slice_corrected_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, CACHE_FILE, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, ConcatFusion, FiLMFusion
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "oracle_slice_corrected_results.json"
SEEDS = [42, 123]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)
    print("Loading full dataset into RAM (corrected age, ORACLE slices)...", flush=True)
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
        out_file = RESULTS_DIR / "oracle_slice_corrected_smoke.json"

    specs = [
        ("Concat Fusion (corrected age, oracle)", lambda: ConcatFusion(meta_in=meta_in)),
        ("FiLM Fusion (corrected age, oracle)", lambda: FiLMFusion(meta_in=meta_in)),
        ("BrainFusionLiteV2 (corrected age, oracle)", lambda: BrainFusionLiteV2(meta_in=meta_in)),
    ]

    results = []
    for seed in seeds:
        for name, model_fn in specs:
            res = run_variant(name, model_fn, mem_ds, epochs=epochs, batch_size=8, lr=3e-4,
                               device=device, seed=seed)
            results.append(res)
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    print(f"\n{'='*75}", flush=True)
    print("  ORACLE-SLICE CORRECTED-AGE COMPARISON -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for name, _ in specs:
        aucs = [r["auc"] for r in results if r["name"] == name]
        pooled_folds = [a for r in results if r["name"] == name for a in r["fold_aucs"]]
        print(f"  {name:<45} per-seed AUCs={['%.4f'%a for a in aucs]}  "
              f"pooled mean={np.mean(pooled_folds):.4f}+/-{np.std(pooled_folds):.4f} (n={len(pooled_folds)})", flush=True)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
