"""
ensemble_paired_bootstrap.py -- Paired bootstrap significance test
comparing the multi-slice seed-ensemble (Table VII-F) against the two
single-slice seed-ensembles (Table VII-D), responding to the review
comment that Table VII-F reports an AUC difference without a
significance test.

Why bootstrap rather than a paired t-test on fold-level AUCs (as used
elsewhere in this paper, Section V-C): each ensemble is a single set of
369 out-of-fold subject-level predictions (a mean over 5 seeds), not 25
independent fold-level AUC values, so there is no natural "n" to pair
across configurations the way Table VII-B/VII-E's per-fold comparisons
do. A paired bootstrap over subjects -- resampling the same 369 subject
indices with replacement for both configurations in each resample,
since all three ensembles were computed over the identical, identically
ordered 369 subjects (verified: label vectors match exactly across all
three result files) -- gives a distribution of the AUC difference that
respects this pairing.

Results saved to brats2020/results/ensemble_paired_bootstrap_results.json.
"""
import json
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

RESULTS_DIR = Path("./brats2020/results")
N_BOOT = 10000
SEED = 42


def load(name):
    with open(RESULTS_DIR / name) as f:
        d = json.load(f)
    return np.array(d["labels"]), np.array(d["probs"])


def paired_bootstrap(labels, probs_a, probs_b, n_boot=N_BOOT, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(labels)
    auc_a = roc_auc_score(labels, probs_a)
    auc_b = roc_auc_score(labels, probs_b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, size=n)
        y = labels[idx]
        # skip degenerate resamples with only one class present
        if len(set(y)) < 2:
            diffs[i] = np.nan
            continue
        diffs[i] = roc_auc_score(y, probs_a[idx]) - roc_auc_score(y, probs_b[idx])
    diffs = diffs[~np.isnan(diffs)]
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided empirical p-value: proportion of resamples on the other
    # side of zero from the observed difference, doubled
    observed = auc_a - auc_b
    if observed >= 0:
        p = 2 * min((diffs <= 0).mean(), 0.5)
    else:
        p = 2 * min((diffs >= 0).mean(), 0.5)
    p = min(p, 1.0)
    return {
        "auc_a": float(auc_a), "auc_b": float(auc_b),
        "observed_diff": float(observed),
        "bootstrap_ci95": [float(ci_lo), float(ci_hi)],
        "p_value": float(p), "n_boot": int(len(diffs)),
    }


def main():
    labels_ms, probs_ms = load("ensemble_seeds_multislice_results.json")
    labels_un, probs_un = load("ensemble_seeds_results.json")
    labels_tu, probs_tu = load("ensemble_seeds_tuned_results.json")

    assert np.array_equal(labels_ms, labels_un) and np.array_equal(labels_ms, labels_tu), \
        "label vectors must match across all three ensembles for a valid paired bootstrap"
    labels = labels_ms

    print("Multi-slice ensemble vs. single-slice UNTUNED ensemble:", flush=True)
    vs_untuned = paired_bootstrap(labels, probs_ms, probs_un)
    print(f"  AUC {vs_untuned['auc_a']:.4f} vs {vs_untuned['auc_b']:.4f}  "
          f"diff={vs_untuned['observed_diff']:.4f}  "
          f"95% CI=[{vs_untuned['bootstrap_ci95'][0]:.4f}, {vs_untuned['bootstrap_ci95'][1]:.4f}]  "
          f"p={vs_untuned['p_value']:.4f}", flush=True)

    print("\nMulti-slice ensemble vs. single-slice TUNED ensemble:", flush=True)
    vs_tuned = paired_bootstrap(labels, probs_ms, probs_tu)
    print(f"  AUC {vs_tuned['auc_a']:.4f} vs {vs_tuned['auc_b']:.4f}  "
          f"diff={vs_tuned['observed_diff']:.4f}  "
          f"95% CI=[{vs_tuned['bootstrap_ci95'][0]:.4f}, {vs_tuned['bootstrap_ci95'][1]:.4f}]  "
          f"p={vs_tuned['p_value']:.4f}", flush=True)

    out = {
        "method": "paired bootstrap (subject-level resampling with replacement, "
                   "n_boot=10000, seed=42), two-sided empirical p-value",
        "multislice_ensemble_vs_untuned_single_slice_ensemble": vs_untuned,
        "multislice_ensemble_vs_tuned_single_slice_ensemble": vs_tuned,
    }
    out_file = RESULTS_DIR / "ensemble_paired_bootstrap_results.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
