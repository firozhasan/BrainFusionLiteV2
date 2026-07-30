"""
export_reproducibility_artifacts.py — Addresses the peer-review comment
that "code available from the authors upon request" is insufficient for a
paper whose main contribution is evaluation methodology; reviewers need
fixed fold splits, preprocessing/training/analysis scripts, site-label
reconstruction logic, and checkpoint identities to verify claims without
re-deriving them.

This script does not re-run any experiment. It exports the two artifacts
that cannot be reconstructed from the scripts alone even if someone re-runs
them: (1) the EXACT patient-to-fold assignment for every StratifiedKFold
split this paper reports (subject-level, by row index into metadata.csv),
so a reader can verify a claim against the precise split used rather than
a freshly reshuffled one; (2) a SHA-256 hash manifest of every saved model
checkpoint referenced in the paper, so a checkpoint's identity/integrity
can be verified independent of trusting the filename.

Both, plus this repository's own script inventory, are intended to
accompany a public code release (Section VII-C / Appendix A); this script
prepares that release's fixed-artifact content but does not itself publish
anything -- pushing to a public host is a repository/hosting decision for
the authors to make.

Outputs:
  brats2020/results/fixed_splits.json
  brats2020/results/checkpoint_manifest.json
"""
import hashlib
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

RESULTS_DIR = Path("./brats2020/results")
CHECKPOINT_ROOT = Path("./brats2020/checkpoints")
META_CSV = Path("./brats2020/metadata.csv")
CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")


def export_fixed_splits():
    df = pd.read_csv(META_CSV)
    labels = df["label"].values
    subject_ids = df["BraTS_2020_subject_ID"].tolist()

    splits = {}
    for seed in [42, 123, 2024, 3407, 9999]:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = []
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(df)), labels), 1):
            folds.append({
                "fold": fold,
                "val_row_indices": val_idx.tolist(),
                "val_subject_ids": [subject_ids[i] for i in val_idx],
            })
        splits[f"seed_{seed}"] = folds

    out = {
        "description": "Exact StratifiedKFold(n_splits=5, shuffle=True, random_state=seed) "
                        "patient-to-fold assignment for every seed used in this paper. "
                        "val_row_indices are 0-indexed rows into metadata.csv "
                        "(and metadata_age_corrected.csv, which shares identical row order/labels).",
        "n_subjects": len(df),
        "splits": splits,
    }
    out_file = RESULTS_DIR / "fixed_splits.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_file}")


def sha256_of_file(path: Path, chunk_size=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def export_checkpoint_manifest():
    manifest = []
    if not CHECKPOINT_ROOT.exists():
        print(f"WARNING: {CHECKPOINT_ROOT} not found, skipping checkpoint manifest")
        return
    for ckpt_path in sorted(CHECKPOINT_ROOT.rglob("*.pt")):
        rel = ckpt_path.relative_to(CHECKPOINT_ROOT)
        manifest.append({
            "path": str(rel).replace("\\", "/"),
            "sha256": sha256_of_file(ckpt_path),
            "size_bytes": ckpt_path.stat().st_size,
        })
    out = {"description": "SHA-256 manifest of every saved checkpoint under brats2020/checkpoints/, "
                          "for verifying a checkpoint's identity independent of its filename.",
           "n_checkpoints": len(manifest), "checkpoints": manifest}
    out_file = RESULTS_DIR / "checkpoint_manifest.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_file}  ({len(manifest)} checkpoints hashed)")


if __name__ == "__main__":
    export_fixed_splits()
    export_checkpoint_manifest()
