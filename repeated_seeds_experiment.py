"""
repeated_seeds_experiment.py — Addresses the peer-review comment that
ablation/baseline comparisons are not fully fair: BrainFusionLite (original,
retrospective) was trained for 30 epochs while baselines and most ablation
variants used 10, and no result in the paper was replicated across more than
one random seed/fold-split, so a single StratifiedKFold(seed=42) 5-fold
result cannot support a confident claim that cross-attention fusion beats
concat/gated (FiLM) fusion.

Scope: the paper's live, equal-epoch comparison is already Table X/XI
(Section VI-G/H) -- Concat Fusion (clinical), FiLM Fusion (clinical), and
BrainFusionLiteV2 (clinical) were ALL trained for 10 epochs under
StratifiedKFold(seed=42). The specific 0.9665-vs-0.9748 comparison the
review quotes is the deprecated, 30-epoch, leakage-including pathway,
already superseded by three corrections (Sections III-E, IV-D2, III-B2);
we do not re-litigate that deprecated number here.

What this script adds: a second independent random seed (123) for the same
three clinically valid, oracle-slice models (Concat Fusion, FiLM Fusion,
BrainFusionLiteV2), under the identical 10-epoch protocol, using
ablation_study.run_variant(seed=...) which re-seeds StratifiedKFold AND
model initialization per fold. Combined with the existing seed=42 results,
this gives 2 seeds x 5 folds = 10 paired samples per model for a
repeated-seed paired comparison and 95% confidence intervals, directly
answering the reviewer's question: does cross-attention still beat
concat/gated fusion under equal training budgets, replicated across seeds?

Results saved to brats2020/results/repeated_seeds_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, ConcatFusion, FiLMFusion
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "repeated_seeds_results.json"
SEEDS = [123]   # additional seed(s) beyond the existing seed=42 runs


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(META_CSV)
    cache = load_slice_cache() if CACHE_FILE.exists() else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)
    print("Loading full dataset into RAM (clinically valid metadata, oracle slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples\n", flush=True)

    if args.smoke:
        idx = np.arange(40)
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        args.epochs = 1

    specs = [
        ("Concat Fusion (clinical)", lambda: ConcatFusion(meta_in=meta_in)),
        ("FiLM Fusion (clinical)", lambda: FiLMFusion(meta_in=meta_in)),
        ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", lambda: BrainFusionLiteV2(meta_in=meta_in)),
    ]

    results = []
    out_file = RESULTS_DIR / ("repeated_seeds_smoke.json" if args.smoke else "repeated_seeds_results.json")
    for seed in SEEDS:
        for name, model_fn in specs:
            res = run_variant(name, model_fn, mem_ds, epochs=args.epochs, batch_size=8, lr=3e-4,
                               device=device, seed=seed)
            results.append(res)
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\nRepeated-seed results saved -> {out_file}", flush=True)
    print(f"\n{'='*75}", flush=True)
    print("  REPEATED-SEED COMPARISON -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for r in results:
        print(f"  seed={r['seed']:<4} {r['name']:<60} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
