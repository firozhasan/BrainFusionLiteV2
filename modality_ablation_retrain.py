"""
modality_ablation_retrain.py — Real, controlled per-modality channel
ablation: retrains BrainFusionLiteV2 from scratch four times, each time
with one of the four MRI channels (FLAIR, T1, T1ce, T2) permanently zeroed
out for every subject in both training and validation, so the model never
receives gradient from that channel at all.

Why this differs from the existing occlusion-attribution analysis (Table
XIII): that analysis zeros one channel at INFERENCE time on an already
fully-converged 4-modality model and measures the resulting probability
drop -- it shows what the trained model happens to rely on, not what the
model is CAPABLE of learning without that modality ever being available.
Section VII-B already flagged this as a needed follow-up ("A controlled
channel-ablation study... would be needed to confirm this rather than
infer it post hoc") -- this script performs it, also directly answering
the peer-review request for "per-modality controlled ablation."

Peer review separately asked whether the surprising T1-over-T1ce occlusion
finding (Table XIII) might reflect an unstable, single-seed attribution
artifact rather than a robust pattern, and recommended replicating modality
attribution before drawing any radiological interpretation from it. This
script now covers all 5 seeds used throughout this paper's other multi-seed
claims (42, 123, 2024, 3407, 9999), not only seed 42, so the controlled
ablation's own T1ce-is-necessary finding is itself replicated rather than
resting on one split.

Uses the corrected-age metadata (build_metadata_age_corrected.py) and the
identical protocol used throughout this paper: StratifiedKFold(5, seed),
10 epochs, batch=8, lr=3e-4, AdamW, CosineAnnealingLR, WeightedRandomSampler
+ class-weighted CrossEntropyLoss, segmentation-free slices.

Results saved to brats2020/results/modality_ablation_results.json (now a
flat list of {seed, modality_zeroed, fold_aucs, mean_auc, std_auc} records,
one per (seed, modality) pair, so existing seed-42 records are preserved and
extended rather than overwritten).
"""
import sys, time, json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2, make_sampler_and_criterion
from baselines import InMemoryDataset

sys.stdout.reconfigure(line_buffering=True)

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
CHECKPOINT_DIR = Path("./brats2020/checkpoints/modality_ablation")
RESULTS_DIR = Path("./brats2020/results")
RESULTS_FILE = RESULTS_DIR / "modality_ablation_results.json"

MODALITY_NAMES = ["FLAIR", "T1", "T1ce", "T2"]
EPOCHS, BATCH_SIZE, LR = 10, 8, 3e-4
SEEDS = [42, 123, 2024, 3407, 9999]


class ChannelZeroedSubset(Dataset):
    """Wraps an InMemoryDataset subset, zeroing one of the 4 image channels."""
    def __init__(self, mem_ds, indices, zero_channel):
        self.ds = mem_ds
        self.idx = list(indices)
        self.zero_channel = zero_channel

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, meta, lbl = self.ds[self.idx[i]]
        img = img.clone()
        img[self.zero_channel] = 0.0
        return img, meta, lbl


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images, metadata), labels)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for images, metadata, labels in loader:
        images, metadata = images.to(device), metadata.to(device)
        probs = torch.softmax(model(images, metadata), dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.numpy())
    all_probs, all_labels = np.array(all_probs), np.array(all_labels)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    f1 = f1_score(all_labels, (all_probs >= 0.5).astype(int), average="macro")
    return auc, f1


def run_variant_channel_zeroed(name, zero_channel, mem_ds, device, seed):
    print(f"\n{'='*60}", flush=True)
    print(f"  MODALITY ABLATION: {name} zeroed (seed={seed})", flush=True)
    print(f"{'='*60}", flush=True)

    labels = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    ckpt_dir = CHECKPOINT_DIR / f"seed{seed}" / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fold_aucs = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels), 1):
        train_ds = ChannelZeroedSubset(mem_ds, train_idx, zero_channel)
        val_ds = ChannelZeroedSubset(mem_ds, val_idx, zero_channel)
        sampler, criterion = make_sampler_and_criterion(labels[train_idx], device)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        torch.manual_seed(seed * 1000 + fold)
        np.random.seed(seed * 1000 + fold)
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_auc, best_path = 0.0, ckpt_dir / f"fold{fold}_best.pt"
        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            auc, f1 = evaluate(model, val_loader, device)
            scheduler.step()
            if auc > best_auc:
                best_auc = auc
                torch.save(model.state_dict(), best_path)
            print(f"  Fold {fold} Ep {epoch:02d}/{EPOCHS} ({time.time()-t0:.0f}s) AUC={auc:.3f} F1={f1:.3f}", flush=True)

        fold_aucs.append(best_auc)
        print(f"  -- Fold {fold} best AUC = {best_auc:.4f}", flush=True)

    mean_auc, std_auc = float(np.mean(fold_aucs)), float(np.std(fold_aucs))
    print(f"\n  >> {name} zeroed (seed={seed}): AUC={mean_auc:.4f}+/-{std_auc:.4f}", flush=True)
    return {"seed": seed, "modality_zeroed": name, "fold_aucs": [float(a) for a in fold_aucs],
            "mean_auc": mean_auc, "std_auc": std_auc}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading full dataset into RAM (corrected age, segmentation-free slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    print(f"Dataset ready: {len(mem_ds)} samples\n", flush=True)

    # Reuse any already-completed (seed, modality) pairs rather than
    # retraining them -- preserves the existing seed-42 records exactly.
    results = []
    existing = {}
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE) as f:
            prior = json.load(f)
        for r in prior:
            r.setdefault("seed", 42)  # older records predate the seed field
            existing[(r["seed"], r["modality_zeroed"])] = r
        results = list(existing.values())
        print(f"Reusing {len(existing)} already-completed (seed, modality) runs", flush=True)

    for seed in args.seeds:
        for ch_idx, modality in enumerate(MODALITY_NAMES):
            if (seed, modality) in existing:
                continue
            res = run_variant_channel_zeroed(modality, ch_idx, mem_ds, device, seed)
            results.append(res)
            existing[(seed, modality)] = res
            with open(RESULTS_FILE, "w") as f:
                json.dump(results, f, indent=2)

    print(f"\n{'='*70}", flush=True)
    print("  PER-MODALITY CONTROLLED ABLATION -- SUMMARY (all seeds)", flush=True)
    print(f"{'='*70}", flush=True)
    for modality in MODALITY_NAMES:
        pooled_folds = [a for r in results if r["modality_zeroed"] == modality for a in r["fold_aucs"]]
        seeds_present = sorted({r["seed"] for r in results if r["modality_zeroed"] == modality})
        print(f"  {modality:<8} zeroed: pooled mean={np.mean(pooled_folds):.4f}+/-{np.std(pooled_folds):.4f} "
              f"(n={len(pooled_folds)} folds, seeds={seeds_present})", flush=True)
    print(f"  (reference: all 4 modalities present, corrected age, 5-seed pooled = 0.8978)", flush=True)
    print(f"\nSaved -> {RESULTS_FILE}", flush=True)


if __name__ == "__main__":
    main()
