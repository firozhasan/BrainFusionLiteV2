"""
repeated_seeds_segfree.py — Repeats the deployable segmentation-free
pipeline across multiple seeds, implementing the peer-review action item:
"Repeat the full segmentation-free pipeline across at least three to five
seeds and report pooled confidence intervals."

Why this is a distinct gap from repeated_seeds_experiment.py: that earlier
script already answers a related but different reviewer question (does
cross-attention beat concat/FiLM under equal epoch budgets, replicated
across seeds?) using ORACLE slices (CACHE_FILE) -- Section VI-A's Table V.
The paper's actual deployable, clinically valid configuration substitutes
segmentation-free slice selection (CACHE_FILE_NO_MASK, Section III-C) for
the oracle, and that substitution has only ever been evaluated at a single
seed (42): AUC=0.9365+/-0.0310, Section VI-B/Table VII, with a wide 0.890-
0.978 fold-to-fold spread the reviewer correctly notes is large relative to
the fusion-mechanism differences reported elsewhere in the paper. This
script closes that gap directly: five independent StratifiedKFold splits
(seeds 42, 123, 2024, 3407, 9999), each a full 5-fold retraining of
BrainFusionLiteV2 under the identical protocol used everywhere else in this
paper (10 epochs, batch=8, lr=3e-4, AdamW, CosineAnnealingLR,
WeightedRandomSampler + class-weighted CrossEntropyLoss,
ablation_study.run_variant, which re-seeds both the StratifiedKFold split
and model initialization per fold) -- 25 total train/test evaluations.

Results saved to brats2020/results/repeated_seeds_segfree_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy import stats

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "repeated_seeds_segfree_results.json"
SEEDS = [42, 123, 2024, 3407, 9999]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    ap.add_argument("--corrected-age", action="store_true",
                     help="use metadata_age_corrected.csv (random-imputed age, see "
                          "build_metadata_age_corrected.py) instead of the original "
                          "constant-median-imputed metadata.csv")
    args = ap.parse_args()

    csv_path = Path("./brats2020/metadata_age_corrected.csv") if args.corrected_age else META_CSV
    df = pd.read_csv(csv_path)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    print(f"Metadata source: {csv_path}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)
    print("Loading full dataset into RAM (clinical metadata, segmentation-free slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples "
          f"(HGG={int(mem_ds.label_array.sum())} LGG={int((mem_ds.label_array==0).sum())})\n", flush=True)

    epochs = args.epochs
    seeds = SEEDS
    model_name = ("BrainFusionLiteV2 (corrected age, segmentation-free, deployable)"
                  if args.corrected_age else
                  "BrainFusionLiteV2 (clinical, segmentation-free, deployable)")
    epoch_suffix = "" if epochs == 10 else f"_ep{epochs}"
    if epoch_suffix:
        model_name = model_name + f", {epochs} epochs"
    out_file = (RESULTS_DIR / f"repeated_seeds_segfree_age_corrected_results{epoch_suffix}.json"
                if args.corrected_age else RESULTS_FILE)
    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=40, replace=False))
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        epochs = 1
        seeds = [42, 123]
        out_file = RESULTS_DIR / "repeated_seeds_segfree_smoke.json"

    results = []
    for seed in seeds:
        res = run_variant(
            model_name,
            lambda: BrainFusionLiteV2(meta_in=meta_in),
            mem_ds, epochs=epochs, batch_size=8, lr=3e-4, device=device, seed=seed,
        )
        results.append(res)
        with open(out_file, "w") as f:
            json.dump({"per_seed": results}, f, indent=2)

    if args.smoke:
        print("\nSmoke test completed OK.", flush=True)
        return

    all_fold_aucs = np.array([a for r in results for a in r["fold_aucs"]])
    n = len(all_fold_aucs)
    mean = float(all_fold_aucs.mean())
    std = float(all_fold_aucs.std(ddof=1))
    sem = std / np.sqrt(n)
    ci95 = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)

    seed_means = np.array([r["auc"] for r in results])
    between_seed_range = float(seed_means.max() - seed_means.min())

    summary = {
        "seeds": seeds,
        "n_folds_total": int(n),
        "pooled_mean_auc": mean,
        "pooled_std_auc": std,
        "pooled_95ci": [float(ci95[0]), float(ci95[1])],
        "per_seed_mean_auc": [r["auc"] for r in results],
        "per_seed_std_auc": [r["auc_std"] for r in results],
        "between_seed_range_auc": between_seed_range,
        "between_seed_range_pct_of_mean": float(100 * between_seed_range / mean),
        "comparison_single_seed_result": {"seed": 42, "auc": 0.9365, "auc_std": 0.0310,
                                           "description": "Originally reported deployable AUC (Section VI-B/Table VII)"},
    }

    out = {"summary": summary, "per_seed": results}
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("  REPEATED-SEED SUMMARY (segmentation-free deployable pipeline)", flush=True)
    print(f"{'='*70}", flush=True)
    for r in results:
        folds_str = ", ".join(f"{a:.3f}" for a in r["fold_aucs"])
        print(f"  seed={r['seed']:<6} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f}  fold AUCs=[{folds_str}]", flush=True)
    print(f"\n  Pooled across {n} folds ({len(seeds)} seeds): "
          f"mean AUC={mean:.4f}, std={std:.4f}, 95% CI=[{ci95[0]:.4f}, {ci95[1]:.4f}]", flush=True)
    print(f"  Between-seed range: {between_seed_range:.4f} "
          f"({summary['between_seed_range_pct_of_mean']:.1f}% of pooled mean)", flush=True)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
