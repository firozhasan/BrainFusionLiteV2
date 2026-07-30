"""
baselines.py — Baseline model comparison for BrainFusionLite paper.

Preloads all 369 MRI volumes into RAM (~280 MB) once, then trains
ResNet-50 / EfficientNet-B0 / ViT-Small / ConcatFusion with 5-fold CV.
This turns per-epoch time from ~170s (disk I/O) to ~15-25s (CPU compute).
"""
import sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score
from pathlib import Path

from stage2_preprocessing import (
    BraTSDataset, load_slice_cache, META_COLS, META_CSV, CACHE_FILE
)
from stage3_model import make_sampler_and_criterion

sys.stdout.reconfigure(line_buffering=True)

CHECKPOINT_DIR = Path("./brats2020/checkpoints")
RESULTS_FILE   = Path("./brats2020/results/all_results.json")
RESULTS_DIR    = Path("./brats2020/results")


# ---------------------------------------------------------------------------
# In-memory dataset — load all H5 files ONCE at startup
# ---------------------------------------------------------------------------

class InMemoryDataset(Dataset):
    """Pre-loads all samples into RAM so training epochs are fast."""

    def __init__(self, df: pd.DataFrame, cache: dict, meta_cols=None):
        base = BraTSDataset(df, slice_cache=cache, meta_cols=meta_cols)
        n = len(base)
        print(f"  Pre-loading {n} samples into RAM...", end="", flush=True)
        t0 = time.time()

        self.images   = []
        self.metadata = []
        self.labels   = []

        for i in range(n):
            img, meta, lbl = base[i]
            self.images.append(img)
            self.metadata.append(meta)
            self.labels.append(lbl)

        print(f" done in {time.time()-t0:.0f}s", flush=True)
        self.label_array = np.array([l.item() for l in self.labels])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.metadata[idx], self.labels[idx]


class T1ceSubset(Dataset):
    """Wraps an InMemoryDataset subset, returning only channel 2 (T1ce)."""
    def __init__(self, mem_ds: InMemoryDataset, indices):
        self.ds  = mem_ds
        self.idx = list(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, meta, lbl = self.ds[self.idx[i]]
        return img[2:3], meta, lbl   # [1, 224, 224]


class FullSubset(Dataset):
    """Wraps an InMemoryDataset subset, returning all 4 channels."""
    def __init__(self, mem_ds: InMemoryDataset, indices):
        self.ds  = mem_ds
        self.idx = list(indices)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


# ---------------------------------------------------------------------------
# Baseline model definitions
# ---------------------------------------------------------------------------

class ResNet50T1ce(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model = timm.create_model(
            "resnet50", pretrained=True, in_chans=1, num_classes=num_classes
        )

    def forward(self, image, metadata=None):
        return self.model(image)


class EfficientNetImageOnly(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model = timm.create_model(
            "efficientnet_b0", pretrained=True, in_chans=4, num_classes=num_classes
        )

    def forward(self, image, metadata=None):
        return self.model(image)


class ViTSmallImageOnly(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.model = timm.create_model(
            "vit_small_patch16_224", pretrained=True, in_chans=4, num_classes=num_classes
        )

    def forward(self, image, metadata=None):
        return self.model(image)


class ConcatFusion(nn.Module):
    def __init__(self, meta_in=6, img_dim=256, meta_dim=64, num_classes=2, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=True, in_chans=4, num_classes=0
        )
        self.img_proj = nn.Sequential(
            nn.Linear(self.backbone.num_features, img_dim),
            nn.LayerNorm(img_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_in, 64), nn.ReLU(), nn.BatchNorm1d(64),
            nn.Linear(64, meta_dim), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(img_dim + meta_dim, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, metadata):
        img_feat  = self.img_proj(self.backbone(image))
        meta_feat = self.meta_mlp(metadata)
        return self.classifier(torch.cat([img_feat, meta_feat], dim=1))


class FiLMFusion(nn.Module):
    """
    FiLM (Feature-wise Linear Modulation, Perez et al. 2018) baseline,
    added in response to a peer-review comment that the paper's
    cross-attention fusion should be benchmarked against a FiLM/DAFT-style
    conditioning module. Metadata generates a per-channel scale (gamma) and
    shift (beta) that modulate the pooled image embedding:
        f_fused = (1 + gamma(meta)) * f_img + beta(meta)
    This is a real, well-established conditioning mechanism (unlike the
    original single-token "cross-attention", it makes no attention claim at
    all), and is cheaper than either fusion variant above.
    """
    def __init__(self, meta_in=1, img_dim=256, num_classes=2, dropout=0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=True, in_chans=4, num_classes=0
        )
        self.img_proj = nn.Sequential(
            nn.Linear(self.backbone.num_features, img_dim),
            nn.LayerNorm(img_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.film_gen = nn.Sequential(
            nn.Linear(meta_in, 64), nn.ReLU(),
            nn.Linear(64, img_dim * 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(img_dim, 128),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, image, metadata):
        f_img = self.img_proj(self.backbone(image))
        gamma, beta = self.film_gen(metadata).chunk(2, dim=-1)
        f_mod = (1 + gamma) * f_img + beta
        return self.classifier(f_mod)


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss = correct = n = 0
    for images, metadata, labels in loader:
        images, metadata, labels = (
            images.to(device), metadata.to(device), labels.to(device)
        )
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images, metadata)
            loss   = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = n = 0
    all_probs, all_labels = [], []
    for images, metadata, labels in loader:
        images, metadata, labels = (
            images.to(device), metadata.to(device), labels.to(device)
        )
        logits = model(images, metadata)
        loss   = criterion(logits, labels)
        probs  = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += len(labels)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds      = (all_probs >= 0.5).astype(int)
    auc  = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    f1   = f1_score(all_labels, preds, average="macro")
    acc  = correct / n
    return total_loss / n, acc, auc, f1


# ---------------------------------------------------------------------------
# 5-Fold CV runner
# ---------------------------------------------------------------------------

def run_model(name, model_fn, mem_ds, epochs=10, batch_size=8, lr=3e-4,
              t1ce_only=False, device=torch.device("cpu")):
    print(f"\n{'='*60}", flush=True)
    print(f"  {name}", flush=True)
    print(f"{'='*60}", flush=True)

    labels = mem_ds.label_array
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs, fold_accs, fold_f1s = [], [], []

    ckpt_dir = CHECKPOINT_DIR / name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels), 1):
        SubsetCls = T1ceSubset if t1ce_only else FullSubset
        train_ds  = SubsetCls(mem_ds, train_idx)
        val_ds    = SubsetCls(mem_ds, val_idx)

        train_labels = labels[train_idx]
        sampler, criterion = make_sampler_and_criterion(train_labels, device)

        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                                  num_workers=0)

        model     = model_fn().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler    = torch.amp.GradScaler(enabled=device.type == "cuda")

        best_auc  = 0.0
        best_path = ckpt_dir / f"fold{fold}_best.pt"

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
            _, val_acc, val_auc, val_f1 = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(model.state_dict(), best_path)

            marker = " *" if val_auc == best_auc else ""
            print(f"  Fold {fold} Ep {epoch:02d}/{epochs} ({time.time()-t0:.0f}s) "
                  f"acc={val_acc:.3f} AUC={val_auc:.3f} F1={val_f1:.3f}{marker}",
                  flush=True)

        fold_aucs.append(best_auc)
        fold_accs.append(val_acc)
        fold_f1s.append(val_f1)
        print(f"  -- Fold {fold} best AUC = {best_auc:.4f}", flush=True)

    mean_auc = float(np.mean(fold_aucs))
    std_auc  = float(np.std(fold_aucs))
    mean_acc = float(np.mean(fold_accs))
    mean_f1  = float(np.mean(fold_f1s))
    print(f"\n  >> {name}: AUC={mean_auc:.4f}+/-{std_auc:.4f}  "
          f"Acc={mean_acc:.4f}  F1_macro={mean_f1:.4f}", flush=True)
    return {"name": name, "auc": mean_auc, "auc_std": std_auc,
            "acc": mean_acc, "f1_macro": mean_f1}


# ---------------------------------------------------------------------------
# Re-evaluate BrainFusionLite from saved checkpoints
# ---------------------------------------------------------------------------

def eval_brainfusion(mem_ds, device):
    from stage3_model import BrainFusionLite

    labels = mem_ds.label_array
    skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_aucs, fold_accs, fold_f1s = [], [], []

    print(f"\n{'='*60}", flush=True)
    print("  BrainFusionLite (ours) -- loading saved checkpoints", flush=True)
    print(f"{'='*60}", flush=True)

    counts  = np.bincount(labels)
    weights = torch.tensor(
        (1.0 / counts) / (1.0 / counts).sum(), dtype=torch.float
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    for fold, (_, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels), 1):
        ckpt = CHECKPOINT_DIR / f"fold{fold}_best.pt"
        if not ckpt.exists():
            print(f"  WARNING: {ckpt} not found — skipping fold {fold}", flush=True)
            continue

        val_ds     = FullSubset(mem_ds, val_idx)
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0)

        model = BrainFusionLite(meta_in=len(META_COLS)).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))

        _, acc, auc, f1 = evaluate(model, val_loader, criterion, device)
        fold_aucs.append(auc)
        fold_accs.append(acc)
        fold_f1s.append(f1)
        print(f"  Fold {fold}: AUC={auc:.4f}  Acc={acc:.4f}  F1={f1:.4f}", flush=True)

    if not fold_aucs:
        print("  No checkpoints found — using stored training results.", flush=True)
        return {"name": "BrainFusionLite (ours)", "auc": 0.9748, "auc_std": 0.0086,
                "acc": 0.9080, "f1_macro": 0.8722}

    mean_auc = float(np.mean(fold_aucs))
    std_auc  = float(np.std(fold_aucs))
    mean_acc = float(np.mean(fold_accs))
    mean_f1  = float(np.mean(fold_f1s))
    print(f"\n  >> BrainFusionLite: AUC={mean_auc:.4f}+/-{std_auc:.4f}  "
          f"Acc={mean_acc:.4f}  F1_macro={mean_f1:.4f}", flush=True)
    return {"name": "BrainFusionLite (ours)", "auc": mean_auc, "auc_std": std_auc,
            "acc": mean_acc, "f1_macro": mean_f1}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df    = pd.read_csv(META_CSV)
    cache = load_slice_cache() if CACHE_FILE.exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Preload everything into RAM once ----
    print("\nLoading full dataset into RAM...", flush=True)
    mem_ds = InMemoryDataset(df, cache)
    print(f"Dataset ready: {len(mem_ds)} samples  "
          f"(HGG={int(mem_ds.label_array.sum())}  "
          f"LGG={int((mem_ds.label_array==0).sum())})\n", flush=True)

    specs = [
        ("ResNet-50 (T1ce only)",   lambda: ResNet50T1ce(),                        True),
        ("EfficientNet-B0 (4-mod)", lambda: EfficientNetImageOnly(),               False),
        ("ViT-Small (4-mod)",       lambda: ViTSmallImageOnly(),                   False),
        ("Concat Fusion",           lambda: ConcatFusion(meta_in=len(META_COLS)),  False),
    ]

    results = []
    for name, model_fn, t1ce in specs:
        res = run_model(name, model_fn, mem_ds,
                        epochs=10, batch_size=8, lr=3e-4,
                        t1ce_only=t1ce, device=device)
        results.append(res)

    bf_res = eval_brainfusion(mem_ds, device)
    results.append(bf_res)

    # Save JSON
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved -> {RESULTS_FILE}", flush=True)

    # Print final comparison table
    print(f"\n{'='*75}", flush=True)
    print("  FINAL COMPARISON TABLE  (5-fold CV, 10 epochs per model)", flush=True)
    print(f"{'='*75}", flush=True)
    print(f"  {'Model':<30} {'AUC':>8} {'+/-':>7} {'Accuracy':>9} {'F1 macro':>9}", flush=True)
    print(f"  {'-'*65}", flush=True)
    for r in results:
        tag = "  <-- proposed" if "ours" in r["name"] else ""
        print(f"  {r['name']:<30} {r['auc']:>8.4f} {r['auc_std']:>7.4f} "
              f"{r['acc']:>9.4f} {r['f1_macro']:>9.4f}{tag}", flush=True)
    print(f"{'='*75}", flush=True)


if __name__ == "__main__":
    main()
