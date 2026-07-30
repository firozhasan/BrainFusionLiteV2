"""
multislice_trained_experiment.py -- Trains MultiSliceBrainFusionLiteV2
(stage3_model.py) across the identical 5-seed, 5-fold protocol used for
every other deployable result in this paper (AdamW lr=3e-4, batch=8, 10
epochs, StratifiedKFold(5, seed in {42,123,2024,3407,9999}),
segmentation-free slice selection, corrected-age metadata), for a
direct, apples-to-apples comparison against the single-slice deployable
pipeline's pooled AUC=0.8978 (Table VII-B).

This is a real architectural experiment answering the peer-review
novelty comment together with the multi-slice/2.5D limitation already
flagged in Section VI-F4/VII-C: it is reported honestly regardless of
whether it beats the single-slice baseline, using the same paired
statistical methodology (Section V-C) as every other comparison in this
paper.

Results saved to brats2020/results/multislice_trained_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy import stats

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import MultiSliceBrainFusionLiteV2
from multislice_model import MultiSliceInMemoryDataset
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR = Path("./brats2020/results")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
OUT_FILE = RESULTS_DIR / "multislice_trained_results.json"
SEEDS = [42, 123, 2024, 3407, 9999]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading full dataset into RAM (3-slice windows, corrected age, "
          "segmentation-free)...", flush=True)
    mem_ds = MultiSliceInMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples "
          f"(HGG={int(mem_ds.label_array.sum())} LGG={int((mem_ds.label_array==0).sum())})\n",
          flush=True)

    meta_in = len(META_COLS_CLINICAL)
    model_name = "MultiSliceBrainFusionLiteV2 (corrected age, segmentation-free, 3-slice)"
    epochs = 10
    seeds = SEEDS
    out_file = OUT_FILE

    if args.smoke:
        idx = np.sort(np.random.RandomState(0).choice(len(df), size=40, replace=False))
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        epochs = 1
        seeds = [42, 123]
        out_file = RESULTS_DIR / "multislice_trained_smoke.json"

    results = []
    for seed in seeds:
        res = run_variant(
            model_name,
            lambda: MultiSliceBrainFusionLiteV2(meta_in=meta_in),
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

    # Paired comparison against the single-slice deployable pipeline's
    # per-fold AUCs (repeated_seeds_segfree_age_corrected_results.json),
    # same seeds/folds, so folds are directly paired by (seed, fold index).
    single_slice_file = RESULTS_DIR / "repeated_seeds_segfree_age_corrected_results.json"
    paired_t = paired_w = None
    if single_slice_file.exists():
        with open(single_slice_file) as f:
            single = json.load(f)
        single_fold_aucs = np.array([a for r in single["per_seed"] for a in r["fold_aucs"]])
        if len(single_fold_aucs) == len(all_fold_aucs):
            diffs = all_fold_aucs - single_fold_aucs
            t_res = stats.ttest_rel(all_fold_aucs, single_fold_aucs)
            w_res = stats.wilcoxon(diffs) if np.any(diffs != 0) else None
            paired_t = float(t_res.pvalue)
            paired_w = float(w_res.pvalue) if w_res is not None else None

    summary = {
        "seeds": seeds,
        "n_folds_total": int(n),
        "pooled_mean_auc": mean,
        "pooled_std_auc": std,
        "pooled_95ci": [float(ci95[0]), float(ci95[1])],
        "per_seed_mean_auc": [r["auc"] for r in results],
        "per_seed_std_auc": [r["auc_std"] for r in results],
        "comparison_single_slice_deployable": {
            "pooled_mean_auc": 0.8978, "pooled_std_auc": 0.0454,
            "description": "Table VII-B, single-slice deployable pipeline",
            "paired_t_pvalue": paired_t, "wilcoxon_pvalue": paired_w,
        },
    }

    out = {"summary": summary, "per_seed": results}
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("  MULTI-SLICE (3-SLICE, TRAINED END-TO-END) RESULTS", flush=True)
    print(f"{'='*70}", flush=True)
    for r in results:
        folds_str = ", ".join(f"{a:.3f}" for a in r["fold_aucs"])
        print(f"  seed={r['seed']:<6} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f}  fold AUCs=[{folds_str}]", flush=True)
    print(f"\n  Pooled across {n} folds ({len(seeds)} seeds): "
          f"mean AUC={mean:.4f}, std={std:.4f}, 95% CI=[{ci95[0]:.4f}, {ci95[1]:.4f}]", flush=True)
    print(f"  Comparison: single-slice deployable (Table VII-B) = 0.8978 +/- 0.0454", flush=True)
    if paired_t is not None:
        print(f"  Paired t-test vs. single-slice (n={n}): p={paired_t:.4f}  "
              f"(Wilcoxon p={paired_w:.4f})", flush=True)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
