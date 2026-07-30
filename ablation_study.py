"""
ablation_study.py — Real 5-fold CV training for the three BrainFusionLite
ablation variants that previously had NO backing experiment:

    1. Metadata-only   (MLP on clinical features, no image branch at all)
    2. Cross-attention, 1 head   (BrainFusionLite with attn_heads=1)
    3. Cross-attention, 4 heads, no feed-forward sublayer (post-attention
       residual only, FF sublayer removed)

Uses the identical protocol as baselines.py: StratifiedKFold(5, seed=42),
10 epochs, batch_size=8, lr=3e-4, AdamW, CosineAnnealingLR,
WeightedRandomSampler + class-weighted CrossEntropyLoss.

Results are written to brats2020/results/ablation_results.json so the
paper can cite real, reproducible numbers instead of invented ones.
"""
import sys, time, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path

from stage2_preprocessing import load_slice_cache, META_COLS, META_CSV, CACHE_FILE
from stage3_model import ImageBranch, MetadataBranch, ClassifierHead, make_sampler_and_criterion
from baselines import InMemoryDataset, FullSubset

sys.stdout.reconfigure(line_buffering=True)

CHECKPOINT_DIR = Path("./brats2020/checkpoints")
RESULTS_DIR    = Path("./brats2020/results")
RESULTS_FILE   = RESULTS_DIR / "ablation_results.json"


# ---------------------------------------------------------------------------
# Variant 1 — Metadata only (no image branch)
# ---------------------------------------------------------------------------
class MetadataOnlyModel(nn.Module):
    def __init__(self, meta_in=6, dim=256, num_classes=2, dropout=0.3):
        super().__init__()
        self.meta_branch = MetadataBranch(in_dim=meta_in, out_dim=dim, dropout=0.2)
        self.classifier  = ClassifierHead(in_dim=dim, num_classes=num_classes, dropout=dropout)

    def forward(self, image, metadata):
        return self.classifier(self.meta_branch(metadata))


# ---------------------------------------------------------------------------
# Variant 3 — Cross-attention, 4 heads, NO feed-forward sublayer
# ---------------------------------------------------------------------------
class CrossAttentionNoFFN(nn.Module):
    """Same as CrossAttentionFusion but drops the FF sublayer + 2nd residual."""
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(embed_dim=dim, num_heads=heads,
                                           dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, img_feat, meta_feat):
        q = img_feat.unsqueeze(1)
        k = meta_feat.unsqueeze(1)
        v = meta_feat.unsqueeze(1)
        attended, _ = self.attn(q, k, v)
        x = self.norm1(img_feat + self.drop(attended.squeeze(1)))
        return x


class BrainFusionNoFFN(nn.Module):
    def __init__(self, meta_in=6, dim=256, attn_heads=4, num_classes=2, dropout=0.3):
        super().__init__()
        self.image_branch = ImageBranch(out_dim=dim, dropout=dropout)
        self.meta_branch  = MetadataBranch(in_dim=meta_in, out_dim=dim, dropout=dropout)
        self.fusion       = CrossAttentionNoFFN(dim=dim, heads=attn_heads)
        self.classifier   = ClassifierHead(in_dim=dim, num_classes=num_classes, dropout=dropout)

    def forward(self, image, metadata):
        img_feat  = self.image_branch(image)
        meta_feat = self.meta_branch(metadata)
        fused     = self.fusion(img_feat, meta_feat)
        return self.classifier(fused)


# ---------------------------------------------------------------------------
# Variant 2 — Cross-attention, 1 head (full FFN) reuses BrainFusionLite as-is
# ---------------------------------------------------------------------------
from stage3_model import BrainFusionLite


# ---------------------------------------------------------------------------
# Train / eval loop (identical protocol to baselines.py::run_model)
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = correct = n = 0
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = n = 0
    all_probs, all_labels = [], []
    for images, metadata, labels in loader:
        images, metadata, labels = images.to(device), metadata.to(device), labels.to(device)
        logits = model(images, metadata)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        n += len(labels)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    preds = (all_probs >= 0.5).astype(int)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    f1 = f1_score(all_labels, preds, average="macro")
    return total_loss / n, correct / n, auc, f1


def run_variant(name, model_fn, mem_ds, epochs=10, batch_size=8, lr=3e-4,
                device=torch.device("cpu"), seed=42):
    print(f"\n{'='*60}", flush=True)
    print(f"  ABLATION VARIANT: {name} (seed={seed})", flush=True)
    print(f"{'='*60}", flush=True)

    labels = mem_ds.label_array
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_aucs, fold_accs, fold_f1s = [], [], []

    ckpt_dir = CHECKPOINT_DIR / f"seed{seed}" / name.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.arange(len(mem_ds)), labels), 1):
        train_ds = FullSubset(mem_ds, train_idx)
        val_ds   = FullSubset(mem_ds, val_idx)

        train_labels = labels[train_idx]
        sampler, criterion = make_sampler_and_criterion(train_labels, device)

        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
        val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

        torch.manual_seed(seed * 1000 + fold)
        np.random.seed(seed * 1000 + fold)
        model = model_fn().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_auc = 0.0
        best_path = ckpt_dir / f"fold{fold}_best.pt"

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            _, val_acc, val_auc, val_f1 = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(model.state_dict(), best_path)

            print(f"  Fold {fold} Ep {epoch:02d}/{epochs} ({time.time()-t0:.0f}s) "
                  f"acc={val_acc:.3f} AUC={val_auc:.3f} F1={val_f1:.3f}", flush=True)

        fold_aucs.append(best_auc)
        fold_accs.append(val_acc)
        fold_f1s.append(val_f1)
        print(f"  -- Fold {fold} best AUC = {best_auc:.4f}", flush=True)

    mean_auc = float(np.mean(fold_aucs))
    std_auc = float(np.std(fold_aucs))
    mean_acc = float(np.mean(fold_accs))
    mean_f1 = float(np.mean(fold_f1s))
    print(f"\n  >> {name}: AUC={mean_auc:.4f}+/-{std_auc:.4f} "
          f"Acc={mean_acc:.4f} F1_macro={mean_f1:.4f}", flush=True)
    return {
        "name": name, "seed": seed, "auc": mean_auc, "auc_std": std_auc,
        "acc": mean_acc, "f1_macro": mean_f1,
        "fold_aucs": [float(a) for a in fold_aucs],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check for bugs")
    args = ap.parse_args()

    df = pd.read_csv(META_CSV)
    cache = load_slice_cache() if CACHE_FILE.exists() else {}
    device = torch.device("cpu")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading full dataset into RAM...", flush=True)
    mem_ds = InMemoryDataset(df, cache)
    print(f"Dataset ready: {len(mem_ds)} samples", flush=True)

    if args.smoke:
        idx = np.arange(40)
        mem_ds.images = [mem_ds.images[i] for i in idx]
        mem_ds.metadata = [mem_ds.metadata[i] for i in idx]
        mem_ds.labels = [mem_ds.labels[i] for i in idx]
        mem_ds.label_array = mem_ds.label_array[idx]
        args.epochs = 1

    meta_in = len(META_COLS)
    specs = [
        ("Metadata only (MLP, no image)", lambda: MetadataOnlyModel(meta_in=meta_in)),
        ("Cross-attention 1 head",        lambda: BrainFusionLite(meta_in=meta_in, attn_heads=1)),
        ("Cross-attention 4 heads no FFN", lambda: BrainFusionNoFFN(meta_in=meta_in, attn_heads=4)),
    ]

    results = []
    for name, model_fn in specs:
        res = run_variant(name, model_fn, mem_ds, epochs=args.epochs, batch_size=8, lr=3e-4, device=device)
        results.append(res)
        out_file = RESULTS_DIR / ("ablation_smoke.json" if args.smoke else "ablation_results.json")
        with open(out_file, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nAblation results saved -> {out_file}", flush=True)
    print(f"\n{'='*70}", flush=True)
    print("  ABLATION SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    for r in results:
        print(f"  {r['name']:<35} AUC={r['auc']:.4f}+/-{r['auc_std']:.4f} "
              f"Acc={r['acc']:.4f} F1={r['f1_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
