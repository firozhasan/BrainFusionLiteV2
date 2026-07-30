"""
clinical_experiments.py — Leakage-free re-analysis requested in peer review.

Reviewer concern: the metadata vector used throughout the original paper
(META_COLS in stage2_preprocessing.py) includes Survival_days (36% missing,
imputed as -1) and Extent_of_Resection (50.4% missing, imputed as "NA").
Both are only observed AFTER treatment/surgery, so a model trained on them
is not grading tumors from information available at the intended decision
point (initial diagnostic MRI). The paper's own metadata-only AUC of 0.9165
is a symptom of this: Survival_days is a near-direct proxy for HGG/LGG
status because prognosis is downstream of grade.

This script reruns the core comparison using ONLY clinically valid,
inference-time metadata (patient age — the sole pre-treatment variable
available in this dataset; see META_COLS_CLINICAL) and trains fresh models
so every number is real and reproducible, using the identical protocol as
baselines.py / ablation_study.py: StratifiedKFold(5, seed=42), 10 epochs,
batch_size=8, lr=3e-4, AdamW, CosineAnnealingLR, WeightedRandomSampler +
class-weighted CrossEntropyLoss.

Produces three new results, saved to brats2020/results/clinical_results.json:
  1. Age-only / clinically-valid-metadata-only (MLP, no image)
     -- with only Age available pre-treatment, this IS the "clinically valid
        metadata-only" condition the reviewer asked for; there is no separate
        richer clinically-valid feature set in this dataset.
  2. Concat Fusion (clinical)      -- image + Age_norm only, concat fusion
  3. BrainFusionLite (clinical)    -- image + Age_norm only, proposed cross-
                                       attention fusion (this is now the
                                       paper's headline, deployable result)

Existing results that are NOT retrained here (reused as-is):
  - Image-only baselines (ResNet-50 T1ce, EfficientNet-B0, ViT-Small)
    -- these never touched metadata, so they are unaffected by the leakage.
  - "All-metadata" / Concat Fusion / BrainFusionLite results already in
    all_results.json / ablation_results.json / real_confusion_and_roc.json
    -- kept and clearly relabeled in the paper as a *retrospective, non-
       deployable upper bound* that includes Survival_days + Extent_of_
       Resection, reported for transparency, not as the proposed method.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE, META_COLS_CLINICAL
from stage3_model import BrainFusionLite
from baselines import InMemoryDataset, ConcatFusion
from ablation_study import MetadataOnlyModel, run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "clinical_results.json"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    args = ap.parse_args()

    df = pd.read_csv(META_CSV)
    cache = load_slice_cache() if CACHE_FILE.exists() else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    meta_in = len(META_COLS_CLINICAL)   # = 1 (Age_norm only)
    print(f"Clinically valid metadata columns: {META_COLS_CLINICAL} (meta_in={meta_in})", flush=True)

    print("\nLoading full dataset into RAM (clinically valid metadata only)...", flush=True)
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
        ("Age-only / clinically-valid metadata-only (MLP, no image)",
         lambda: MetadataOnlyModel(meta_in=meta_in)),
        ("Concat Fusion (clinical)",
         lambda: ConcatFusion(meta_in=meta_in)),
        ("BrainFusionLite (clinical, proposed)",
         lambda: BrainFusionLite(meta_in=meta_in)),
    ]

    results = []
    out_file = RESULTS_DIR / ("clinical_smoke.json" if args.smoke else "clinical_results.json")
    for name, model_fn in specs:
        res = run_variant(name, model_fn, mem_ds, epochs=args.epochs, batch_size=8, lr=3e-4,
                           device=device)
        results.append(res)
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nClinical (leakage-free) results saved -> {out_file}", flush=True)
    print(f"\n{'='*75}", flush=True)
    print("  CLINICALLY VALID METADATA -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for r in results:
        print(f"  {r['name']:<55} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f} "
              f"Acc={r['acc']:.4f} F1={r['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
