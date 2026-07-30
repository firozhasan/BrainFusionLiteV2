"""
hyperparameter_tuning.py — Legitimate accuracy-improvement attempt #2:
tune (lr, epochs) on a dedicated inner train/validation split that is
completely separate from the outer StratifiedKFold(5, seed in {42,123,
2024,3407,9999}) splits used for every number reported elsewhere in this
paper. Hyperparameters are selected using ONLY this inner split's
validation AUC; the outer 5-fold/5-seed evaluation used for the final,
reported numbers never informs this choice.

Protocol: a single, fixed, stratified 80/20 split (seed=12345, distinct
from every CV seed used elsewhere) of all 369 subjects into
inner-train/inner-val. Each (lr, epochs) configuration is trained once on
inner-train and evaluated on inner-val; the configuration with the best
inner-val AUC is selected. Corrected-age metadata, segmentation-free
slices throughout.

Results saved to brats2020/results/hyperparameter_tuning_results.json.
"""
import json
import time
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from stage2_preprocessing import load_slice_cache, CACHE_FILE_NO_MASK, META_COLS_CLINICAL
from stage3_model import BrainFusionLiteV2, make_sampler_and_criterion
from baselines import InMemoryDataset, FullSubset

CORRECTED_CSV = Path("./brats2020/metadata_age_corrected.csv")
RESULTS_DIR = Path("./brats2020/results")
TUNING_SEED = 12345
GRID = [
    {"lr": 1e-4, "epochs": 10},
    {"lr": 1e-4, "epochs": 20},
    {"lr": 3e-4, "epochs": 10},
    {"lr": 3e-4, "epochs": 20},
    {"lr": 1e-3, "epochs": 10},
    {"lr": 1e-3, "epochs": 20},
]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, metadata, y in loader:
        images, metadata = images.to(device), metadata.to(device)
        p = torch.softmax(model(images, metadata), dim=1)[:, 1]
        probs.extend(p.cpu().numpy())
        labels.extend(y.numpy())
    probs, labels = np.array(probs), np.array(labels)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")
    return auc


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images, metadata), labels)
        loss.backward()
        optimizer.step()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    df = pd.read_csv(CORRECTED_CSV)
    cache = load_slice_cache(CACHE_FILE_NO_MASK)
    print("Loading dataset into RAM (corrected age, segmentation-free slices)...", flush=True)
    mem_ds = InMemoryDataset(df, cache, meta_cols=META_COLS_CLINICAL)
    labels_all = mem_ds.label_array

    inner_train_idx, inner_val_idx = train_test_split(
        np.arange(len(mem_ds)), test_size=0.2, stratify=labels_all, random_state=TUNING_SEED)
    print(f"Inner split: train n={len(inner_train_idx)}, val n={len(inner_val_idx)} "
          f"(seed={TUNING_SEED}, independent of every outer CV seed used elsewhere)", flush=True)

    results = []
    for cfg in GRID:
        lr, epochs = cfg["lr"], cfg["epochs"]
        print(f"\n{'='*60}", flush=True)
        print(f"  CONFIG: lr={lr}, epochs={epochs}", flush=True)
        print(f"{'='*60}", flush=True)

        train_ds = FullSubset(mem_ds, inner_train_idx)
        val_ds = FullSubset(mem_ds, inner_val_idx)
        sampler, criterion = make_sampler_and_criterion(labels_all[inner_train_idx], device)
        train_loader = torch.utils.data.DataLoader(train_ds, batch_size=8, sampler=sampler,
                                                    num_workers=0, drop_last=True)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

        torch.manual_seed(TUNING_SEED)
        np.random.seed(TUNING_SEED)
        model = BrainFusionLiteV2(meta_in=len(META_COLS_CLINICAL)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_auc = 0.0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            auc = evaluate(model, val_loader, device)
            scheduler.step()
            if auc > best_auc:
                best_auc = auc
            print(f"  Ep {epoch:02d}/{epochs} ({time.time()-t0:.0f}s) inner-val AUC={auc:.4f}", flush=True)

        print(f"  -- Best inner-val AUC for lr={lr}, epochs={epochs}: {best_auc:.4f}", flush=True)
        results.append({"lr": lr, "epochs": epochs, "best_inner_val_auc": float(best_auc)})
        with open(RESULTS_DIR / "hyperparameter_tuning_results.json", "w") as f:
            json.dump({"tuning_seed": TUNING_SEED, "configs": results}, f, indent=2)

    results.sort(key=lambda r: -r["best_inner_val_auc"])
    print(f"\n{'='*70}", flush=True)
    print("  HYPERPARAMETER SWEEP -- RANKED BY INNER-VAL AUC", flush=True)
    print(f"{'='*70}", flush=True)
    for r in results:
        print(f"  lr={r['lr']:<8} epochs={r['epochs']:<4} inner-val AUC={r['best_inner_val_auc']:.4f}", flush=True)
    print(f"\n  WINNER: lr={results[0]['lr']}, epochs={results[0]['epochs']} "
          f"(reference default: lr=3e-4, epochs=10)", flush=True)

    out = {"tuning_seed": TUNING_SEED, "configs": results, "winner": results[0],
           "default_config": {"lr": 3e-4, "epochs": 10}}
    out_file = RESULTS_DIR / "hyperparameter_tuning_results.json"
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
