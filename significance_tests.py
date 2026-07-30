"""
significance_tests.py

Paired statistical significance tests comparing BrainFusionLite against every
baseline and every ablation variant, using the real per-fold AUC values
already verified in:
  - brats2020/results/real_confusion_and_roc.json  (5 main models)
  - brats2020/results/ablation_results.json        (3 ablation-only variants)

All models share identical StratifiedKFold(n_splits=5, shuffle=True,
random_state=42) splits over the same 369-subject dataframe, so fold i's
validation set is the same subjects for every model -- this makes a paired
test (paired by fold) the statistically appropriate choice, and more
powerful than an unpaired test would be.

With only 5 folds, this is a very small sample for hypothesis testing:
- A paired t-test assumes approximate normality of the per-fold differences,
  which cannot really be checked with n=5. We report it as the conventional
  choice but flag the caveat.
- A Wilcoxon signed-rank test is the standard nonparametric alternative, but
  with n=5 its smallest achievable two-sided p-value is 0.0625, so it can
  never reach the conventional 0.05 threshold even for a perfectly
  consistent difference. We report it anyway for transparency, not because
  it's a good test here.
- We apply a Holm-Bonferroni correction across the family of comparisons run
  against BrainFusionLite, since running 7 pairwise tests without correction
  inflates the false-positive rate.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

RES_DIR = Path("./brats2020/results")

with open(RES_DIR / "real_confusion_and_roc.json") as f:
    MAIN = json.load(f)
with open(RES_DIR / "ablation_results.json") as f:
    ABLATION = {r["name"]: r for r in json.load(f)}
with open(RES_DIR / "clinical_results.json") as f:
    CLINICAL = {r["name"]: r for r in json.load(f)}
with open(RES_DIR / "attention_correction_results.json") as f:
    ATTN_FIX = {r["name"]: r for r in json.load(f)}
with open(RES_DIR / "segfree_results.json") as f:
    SEGFREE = {r["name"]: r for r in json.load(f)}
with open(RES_DIR / "repeated_seeds_results.json") as f:
    _seed123 = json.load(f)
REPEATED_SEEDS = {r["name"]: r for r in _seed123}   # seed=123 runs

# All fold_aucs are ordered fold1..fold5, from an identical StratifiedKFold split.
FOLD_AUCS = {
    "ResNet-50 (T1ce only)":            MAIN["ResNet-50 (T1ce only)"]["fold_aucs"],
    "EfficientNet-B0 (4-mod, image only)": MAIN["EfficientNet-B0 (4-mod)"]["fold_aucs"],
    "ViT-Small (4-mod)":                MAIN["ViT-Small (4-mod)"]["fold_aucs"],
    "Concat Fusion":                    MAIN["Concat Fusion"]["fold_aucs"],
    "Metadata only (MLP, no image)":    ABLATION["Metadata only (MLP, no image)"]["fold_aucs"],
    "Cross-attention 1 head":           ABLATION["Cross-attention 1 head"]["fold_aucs"],
    "Cross-attention 4 heads no FFN":   ABLATION["Cross-attention 4 heads no FFN"]["fold_aucs"],
    "BrainFusionLite (ours)":           MAIN["BrainFusionLite (ours)"]["fold_aucs"],
}

REFERENCE = "BrainFusionLite (ours)"
ref = np.array(FOLD_AUCS[REFERENCE])

results = []
for name, folds in FOLD_AUCS.items():
    if name == REFERENCE:
        continue
    arr = np.array(folds)
    diff = ref - arr
    t_stat, t_p = stats.ttest_rel(ref, arr)
    try:
        w_stat, w_p = stats.wilcoxon(ref, arr)
    except ValueError:
        # all differences identical / zero -> wilcoxon undefined
        w_stat, w_p = float("nan"), float("nan")
    cohend = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) > 0 else float("inf")
    results.append({
        "comparison": f"BrainFusionLite vs {name}",
        "mean_auc_diff": float(diff.mean()),
        "std_auc_diff": float(diff.std(ddof=1)),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": float(w_stat) if w_stat == w_stat else None,
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
        "cohend_paired": float(cohend) if cohend != float("inf") else None,
    })

# Holm-Bonferroni correction across the t-test family (primary test)
pvals = [r["t_pvalue"] for r in results]
order = np.argsort(pvals)
m = len(pvals)
holm_adj = [None] * m
running_max = 0.0
for rank, idx in enumerate(order):
    adj = (m - rank) * pvals[idx]
    running_max = max(running_max, adj)
    holm_adj[idx] = min(running_max, 1.0)
for r, adj in zip(results, holm_adj):
    r["t_pvalue_holm"] = adj
    r["significant_holm_0.05"] = adj < 0.05

# ---- Also test the key ablation contrasts not involving BrainFusionLite ----
extra_pairs = [
    ("Cross-attention 1 head", "Concat Fusion"),
    ("Cross-attention 4 heads no FFN", "Concat Fusion"),
    ("EfficientNet-B0 (4-mod, image only)", "Metadata only (MLP, no image)"),
]
extra_results = []
for a, b in extra_pairs:
    arr_a = np.array(FOLD_AUCS[a])
    arr_b = np.array(FOLD_AUCS[b])
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(arr_a, arr_b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    extra_results.append({
        "comparison": f"{a} vs {b}",
        "mean_auc_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
    })

out = {"vs_brainfusionlite": results, "other_ablation_contrasts": extra_results,
       "fold_aucs_used": FOLD_AUCS}

print("=== BrainFusionLite vs. each other model (paired, n=5 folds) ===")
for r in results:
    print(f"{r['comparison']:<50} mean_diff={r['mean_auc_diff']:+.4f}  "
          f"t_p={r['t_pvalue']:.4f}  holm_p={r['t_pvalue_holm']:.4f}  "
          f"wilcoxon_p={r['wilcoxon_pvalue']}  d={r['cohend_paired']}")

print("\n=== Other ablation contrasts ===")
for r in extra_results:
    print(f"{r['comparison']:<50} mean_diff={r['mean_auc_diff']:+.4f}  "
          f"t_p={r['t_pvalue']:.4f}  wilcoxon_p={r['wilcoxon_pvalue']}")

# ---------------------------------------------------------------------------
# Leakage-free re-analysis: clinically valid (Age_norm only) vs. retrospective
# (Survival_days + Extent_of_Resection included) metadata. See
# clinical_experiments.py and BrainFusionLite_Paper "Data Leakage and
# Clinically Valid Metadata" section.
# ---------------------------------------------------------------------------
CLINICAL_FOLD_AUCS = {
    "Age-only / clinically-valid metadata-only":
        CLINICAL["Age-only / clinically-valid metadata-only (MLP, no image)"]["fold_aucs"],
    "Concat Fusion (clinical)":
        CLINICAL["Concat Fusion (clinical)"]["fold_aucs"],
    "BrainFusionLite (clinical, proposed)":
        CLINICAL["BrainFusionLite (clinical, proposed)"]["fold_aucs"],
}
FOLD_AUCS_ALL = {**FOLD_AUCS, **CLINICAL_FOLD_AUCS}

leakage_pairs = [
    # cost of removing Survival_days/EoR from the proposed fusion model
    ("BrainFusionLite (clinical, proposed)", "BrainFusionLite (ours)"),
    # does cross-attention still beat concatenation once leakage is removed?
    ("BrainFusionLite (clinical, proposed)", "Concat Fusion (clinical)"),
    # does the (now leakage-free) metadata still add value over image alone?
    ("BrainFusionLite (clinical, proposed)", "EfficientNet-B0 (4-mod, image only)"),
    # does the image branch still add value over metadata alone?
    ("BrainFusionLite (clinical, proposed)", "Age-only / clinically-valid metadata-only"),
    # cost of removing leakage from the concat baseline
    ("Concat Fusion (clinical)", "Concat Fusion"),
    # how much of the retrospective "all-metadata" AUC was just age?
    ("Age-only / clinically-valid metadata-only", "Metadata only (MLP, no image)"),
]
leakage_results = []
for a, b in leakage_pairs:
    arr_a = np.array(FOLD_AUCS_ALL[a])
    arr_b = np.array(FOLD_AUCS_ALL[b])
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(arr_a, arr_b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    leakage_results.append({
        "comparison": f"{a} vs {b}",
        "mean_auc_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
    })

print("\n=== Leakage-free re-analysis: clinical vs. retrospective metadata ===")
for r in leakage_results:
    print(f"{r['comparison']:<70} mean_diff={r['mean_auc_diff']:+.4f}  "
          f"t_p={r['t_pvalue']:.4f}  wilcoxon_p={r['wilcoxon_pvalue']}")

out["leakage_free_contrasts"] = leakage_results
out["fold_aucs_used"] = FOLD_AUCS_ALL

# ---------------------------------------------------------------------------
# Attention correction: does the corrected multi-token design (BrainFusionLiteV2,
# real 49-way softmax) actually beat the degenerate single-token design, plain
# concatenation, and the FiLM conditioning baseline -- all under the same
# clinically valid (Age_norm-only) metadata? See attention_correction_experiments.py
# and BrainFusionLite_Paper "Correcting the Degenerate Single-Token Design".
# ---------------------------------------------------------------------------
ATTN_FOLD_AUCS = {
    "FiLM Fusion (clinical)": ATTN_FIX["FiLM Fusion (clinical)"]["fold_aucs"],
    "BrainFusionLiteV2 (clinical, real spatial cross-attention)":
        ATTN_FIX["BrainFusionLite v2 (clinical, real spatial cross-attention)"]["fold_aucs"],
}
FOLD_AUCS_ALL2 = {**FOLD_AUCS_ALL, **ATTN_FOLD_AUCS}

attn_pairs = [
    # does the corrected multi-token design beat the degenerate single-token one?
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "BrainFusionLite (clinical, proposed)"),
    # does it beat plain concatenation (same clinical metadata)?
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "Concat Fusion (clinical)"),
    # does it beat the FiLM conditioning baseline (fair comparison requested by reviewer)?
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "FiLM Fusion (clinical)"),
    # does it beat image-only at all?
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "EfficientNet-B0 (4-mod, image only)"),
    # is FiLM itself better than plain concatenation?
    ("FiLM Fusion (clinical)", "Concat Fusion (clinical)"),
]
attn_results = []
for a, b in attn_pairs:
    arr_a = np.array(FOLD_AUCS_ALL2[a])
    arr_b = np.array(FOLD_AUCS_ALL2[b])
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(arr_a, arr_b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    attn_results.append({
        "comparison": f"{a} vs {b}",
        "mean_auc_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
    })

print("\n=== Attention correction: BrainFusionLiteV2 (real multi-token) vs. alternatives ===")
for r in attn_results:
    print(f"{r['comparison']:<85} mean_diff={r['mean_auc_diff']:+.4f}  "
          f"t_p={r['t_pvalue']:.4f}  wilcoxon_p={r['wilcoxon_pvalue']}")

out["attention_correction_contrasts"] = attn_results
out["fold_aucs_used"] = FOLD_AUCS_ALL2

# ---------------------------------------------------------------------------
# Segmentation-free slice selection: cost of removing the expert-tumor-mask
# oracle from best-slice preprocessing. See segfree_experiments.py and
# BrainFusionLite_Paper "Correcting Mask-Based Slice Selection".
# ---------------------------------------------------------------------------
SEGFREE_FOLD_AUCS = {
    "Image only (EfficientNet-B0, segmentation-free slices)":
        SEGFREE["Image only (EfficientNet-B0, segmentation-free slices)"]["fold_aucs"],
    "BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)":
        SEGFREE["BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)"]["fold_aucs"],
}
FOLD_AUCS_ALL3 = {**FOLD_AUCS_ALL2, **SEGFREE_FOLD_AUCS}

segfree_pairs = [
    # cost of removing the mask oracle from the image-only baseline
    ("Image only (EfficientNet-B0, segmentation-free slices)", "EfficientNet-B0 (4-mod, image only)"),
    # cost of removing the mask oracle from the fully-corrected proposed model
    ("BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)",
     "BrainFusionLiteV2 (clinical, real spatial cross-attention)"),
    # does the fully-corrected proposed model still beat segmentation-free image-only?
    ("BrainFusionLiteV2 (clinical, segmentation-free slices, full correction)",
     "Image only (EfficientNet-B0, segmentation-free slices)"),
]
segfree_results = []
for a, b in segfree_pairs:
    arr_a = np.array(FOLD_AUCS_ALL3[a])
    arr_b = np.array(FOLD_AUCS_ALL3[b])
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(arr_a, arr_b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    segfree_results.append({
        "comparison": f"{a} vs {b}",
        "mean_auc_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
    })

print("\n=== Segmentation-free slice selection: cost of removing the mask oracle ===")
for r in segfree_results:
    print(f"{r['comparison']:<95} mean_diff={r['mean_auc_diff']:+.4f}  "
          f"t_p={r['t_pvalue']:.4f}  wilcoxon_p={r['wilcoxon_pvalue']}")

out["segfree_contrasts"] = segfree_results
out["fold_aucs_used"] = FOLD_AUCS_ALL3

# ---------------------------------------------------------------------------
# Repeated-seed robustness check: peer review noted that a single
# StratifiedKFold(seed=42) 5-fold split, combined with an unequal training
# budget (30 vs. 10 epochs) elsewhere in the paper, cannot support a
# confident claim that cross-attention beats concat/gated (FiLM) fusion.
# The equal-epoch, clinically-valid comparison (Concat Fusion, FiLM Fusion,
# BrainFusionLiteV2, all 10 epochs) already exists at seed=42 (Table X); here
# we pool it with an independent seed=123 replicate (repeated_seeds_experiment.py)
# to get 2 seeds x 5 folds = 10 paired samples per model, report 95% CIs, and
# re-run the paired tests on the pooled sample.
# ---------------------------------------------------------------------------
def ci95(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    mean = arr.mean()
    if n < 2:
        return mean, mean, mean
    sem = arr.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return float(mean), float(mean - tcrit * sem), float(mean + tcrit * sem)

REPEATED_MODELS = [
    "Concat Fusion (clinical)",
    "FiLM Fusion (clinical)",
    "BrainFusionLiteV2 (clinical, real spatial cross-attention)",
]
POOLED_FOLD_AUCS = {}
for name in REPEATED_MODELS:
    seed42_folds = FOLD_AUCS_ALL2[name]   # already normalized names, see ATTN_FOLD_AUCS/CLINICAL_FOLD_AUCS above
    seed123_folds = REPEATED_SEEDS[name]["fold_aucs"]
    POOLED_FOLD_AUCS[name] = list(seed42_folds) + list(seed123_folds)

print("\n=== Repeated-seed (seed=42 + seed=123) pooled 95% CIs, n=10 per model ===")
ci_results = {}
for name in REPEATED_MODELS:
    mean, lo, hi = ci95(POOLED_FOLD_AUCS[name])
    ci_results[name] = {"mean": mean, "ci95_lo": lo, "ci95_hi": hi,
                         "seed42_fold_aucs": FOLD_AUCS_ALL2[name],
                         "seed123_fold_aucs": REPEATED_SEEDS[name]["fold_aucs"]}
    print(f"{name:<60} mean={mean:.4f}  95% CI=[{lo:.4f}, {hi:.4f}]")

print("\n=== Repeated-seed paired comparisons (pooled n=10 per model) ===")
repeated_pairs = [
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "Concat Fusion (clinical)"),
    ("BrainFusionLiteV2 (clinical, real spatial cross-attention)", "FiLM Fusion (clinical)"),
]
repeated_results = []
for a, b in repeated_pairs:
    arr_a = np.array(POOLED_FOLD_AUCS[a])
    arr_b = np.array(POOLED_FOLD_AUCS[b])
    diff = arr_a - arr_b
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(arr_a, arr_b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    repeated_results.append({
        "comparison": f"{a} vs {b} (pooled seed 42+123, n=10)",
        "mean_auc_diff": float(diff.mean()),
        "t_stat": float(t_stat),
        "t_pvalue": float(t_p),
        "wilcoxon_pvalue": float(w_p) if w_p == w_p else None,
    })
    print(f"{a} vs {b:<40} mean_diff={diff.mean():+.4f}  t_p={t_p:.4f}  wilcoxon_p={w_p}")

out["repeated_seed_cis"] = ci_results
out["repeated_seed_contrasts"] = repeated_results
with open(RES_DIR / "significance_tests.json", "w") as f:
    json.dump(out, f, indent=2)

print(f"\nSaved -> {RES_DIR / 'significance_tests.json'}")
