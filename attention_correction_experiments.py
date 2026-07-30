"""
attention_correction_experiments.py — Fixes the degenerate single-token
"cross-attention" flagged in peer review.

Reviewer concern: CrossAttentionFusion (stage3_model.py) uses Q=image
([B,1,256]) and K/V=metadata ([B,1,256]) -- a single query token attending
over a single key/value token. Softmax over a length-1 sequence is
identically 1, so the module cannot select among anything; it is
functionally a learned residual transform of the image vector conditioned
on metadata, not attention.

Fix implemented in stage3_model.py:
  - ImageBranchSpatial exposes EfficientNet-B0's pre-pool feature map as 49
    real spatial tokens (7x7 for a 224x224 input at stride 32).
  - SpatialCrossAttentionFusion uses metadata as the query (1 token) and
    these 49 spatial tokens as keys/values, so softmax operates over 49
    real options.
  - BrainFusionLiteV2 combines the attended, age-conditioned summary with
    the globally pooled image feature (residual + LayerNorm) before
    classification. This is the model the paper now proposes; the original
    BrainFusionLite/CrossAttentionFusion is retained only as a labeled
    historical/ablation artifact (see Section IV-D2).

Also trains a FiLM (Feature-wise Linear Modulation) baseline, per the
reviewer's suggestion of a "FiLM/DAFT-style conditioning module with a
fair baseline comparison" -- a real conditioning mechanism that makes no
attention claim at all.

Both models are trained on the clinically valid metadata only (Age_norm),
consistent with the leakage correction already applied in
clinical_experiments.py, under the identical 5-fold protocol used
throughout this paper: StratifiedKFold(5, seed=42), 10 epochs, batch_size=8,
lr=3e-4, AdamW, CosineAnnealingLR, WeightedRandomSampler + class-weighted
CrossEntropyLoss.

Results saved to brats2020/results/attention_correction_results.json.
"""
import sys, json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from stage2_preprocessing import load_slice_cache, META_CSV, CACHE_FILE, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2
from baselines import InMemoryDataset, FiLMFusion
from ablation_study import run_variant

sys.stdout.reconfigure(line_buffering=True)

RESULTS_DIR  = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "attention_correction_results.json"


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
        ("FiLM Fusion (clinical)",
         lambda: FiLMFusion(meta_in=meta_in)),
        ("BrainFusionLite v2 (clinical, real spatial cross-attention)",
         lambda: BrainFusionLiteV2(meta_in=meta_in)),
    ]

    results = []
    out_file = RESULTS_DIR / ("attention_correction_smoke.json" if args.smoke else "attention_correction_results.json")
    for name, model_fn in specs:
        res = run_variant(name, model_fn, mem_ds, epochs=args.epochs, batch_size=8, lr=3e-4,
                           device=device)
        results.append(res)
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nAttention-correction results saved -> {out_file}", flush=True)
    print(f"\n{'='*75}", flush=True)
    print("  CORRECTED-ATTENTION / FiLM COMPARISON -- SUMMARY", flush=True)
    print(f"{'='*75}", flush=True)
    for r in results:
        print(f"  {r['name']:<60} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f} "
              f"Acc={r['acc']:.4f} F1={r['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
