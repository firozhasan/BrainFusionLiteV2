import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from pathlib import Path

from stage2_preprocessing import BraTSDataset, load_slice_cache, META_COLS, DATA_DIR, META_CSV


# ---------------------------------------------------------------------------
# 1. Image Branch — EfficientNet-B0, 4-channel input
# ---------------------------------------------------------------------------

class ImageBranch(nn.Module):
    def __init__(self, out_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            in_chans=4,       # timm averages pretrained RGB weights across 4th channel
            num_classes=0,    # remove classifier head, returns feature vector
        )
        in_features = self.backbone.num_features  # 1280 for EfficientNet-B0
        self.proj = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 4, 224, 224]
        features = self.backbone(x)   # [B, 1280]
        return self.proj(features)    # [B, out_dim]


# ---------------------------------------------------------------------------
# 1b. Image Branch (spatial tokens) — for the corrected multi-token
# cross-attention design. See Section IV-D2 of the paper: the original
# CrossAttentionFusion used a single pooled image vector and a single
# metadata vector as Q and K/V respectively, both shape [B, 1, 256]. With
# only one key/value token, softmax over a length-1 sequence is always 1 —
# there is nothing to select among, so it functions as a learned residual
# transform, not attention. This branch instead exposes the EfficientNet-B0
# feature map BEFORE global pooling (49 real spatial tokens for a 224x224
# input at stride 32), so a genuine multi-token softmax has something to
# choose between.
# ---------------------------------------------------------------------------

class ImageBranchSpatial(nn.Module):
    def __init__(self, out_dim: int = 256, dropout: float = 0.3, in_chans: int = 4):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=True,
            in_chans=in_chans,
            num_classes=0,
        )
        in_features = self.backbone.num_features  # 1280
        self.token_proj = nn.Linear(in_features, out_dim)
        self.pool_proj = nn.Sequential(
            nn.Linear(in_features, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        feat_map = self.backbone.forward_features(x)          # [B, 1280, 7, 7]
        B, C, H, W = feat_map.shape
        tokens = feat_map.flatten(2).transpose(1, 2)            # [B, 49, 1280]
        tokens = self.token_proj(tokens)                        # [B, 49, out_dim]
        pooled = self.pool_proj(feat_map.mean(dim=(2, 3)))       # [B, out_dim]
        return pooled, tokens                                    # ([B, out_dim], [B, 49, out_dim])


# ---------------------------------------------------------------------------
# 2. Metadata Branch — 3-layer MLP
# ---------------------------------------------------------------------------

class MetadataBranch(nn.Module):
    def __init__(self, in_dim: int = 6, out_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),

            nn.Linear(64, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),

            nn.Linear(128, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # [B, out_dim]


# ---------------------------------------------------------------------------
# 3. Cross-Attention Fusion  (Q=image, K/V=metadata)
# ---------------------------------------------------------------------------

class CrossAttentionFusion(nn.Module):
    """
    Q=image, K/V=metadata. Both branches share the same dim (256).
    Post-attention feed-forward sublayer with residual adds (Transformer-style).

    NOTE (kept for transparency, see Section IV-D2 of the paper): Q, K, and V
    here are all single-token sequences ([B, 1, dim]). With only one
    key/value token, softmax over a length-1 sequence is identically 1 --
    there is nothing for the attention weight to select among. This module
    is retained for historical/ablation comparison, but it does NOT perform
    genuine multi-token attention despite the name; functionally it is a
    learned residual transformation of the image vector conditioned on
    metadata. SpatialCrossAttentionFusion below is the corrected design
    used by BrainFusionLiteV2, the model this paper now proposes.
    """
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(embed_dim=dim, num_heads=heads,
                                           dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, img_feat: torch.Tensor, meta_feat: torch.Tensor) -> torch.Tensor:
        q = img_feat.unsqueeze(1)    # [B, 1, dim]
        k = meta_feat.unsqueeze(1)   # [B, 1, dim]
        v = meta_feat.unsqueeze(1)   # [B, 1, dim]

        attended, _ = self.attn(q, k, v)            # [B, 1, dim]
        x = self.norm1(img_feat + self.drop(attended.squeeze(1)))   # residual 1
        x = self.norm2(x + self.drop(self.ff(x)))                   # residual 2 (FF)
        return x   # [B, dim]


# ---------------------------------------------------------------------------
# 4. Classifier Head
# ---------------------------------------------------------------------------

class ClassifierHead(nn.Module):
    def __init__(self, in_dim: int = 256, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 5. Full Model — BrainFusionLite
# ---------------------------------------------------------------------------

class BrainFusionLite(nn.Module):
    def __init__(self,
                 meta_in: int = 6,
                 dim: int = 256,
                 attn_heads: int = 4,
                 num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.image_branch  = ImageBranch(out_dim=dim, dropout=dropout)
        self.meta_branch   = MetadataBranch(in_dim=meta_in, out_dim=dim, dropout=dropout)
        self.fusion        = CrossAttentionFusion(dim=dim, heads=attn_heads)
        self.classifier    = ClassifierHead(in_dim=dim, num_classes=num_classes, dropout=dropout)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        img_feat  = self.image_branch(image)              # [B, 256]
        meta_feat = self.meta_branch(metadata)            # [B, 256]
        fused     = self.fusion(img_feat, meta_feat)      # [B, 256]
        return self.classifier(fused)                     # [B, 2]


# ---------------------------------------------------------------------------
# 5b. Corrected fusion: metadata queries real spatial image tokens
# ---------------------------------------------------------------------------

class SpatialCrossAttentionFusion(nn.Module):
    """
    Q=metadata (1 token), K/V=spatial image tokens (49 tokens for a 224x224
    input at EfficientNet-B0's stride-32 output). Because the K/V sequence
    has 49 real, distinct entries, softmax is computed over 49 options, not
    1 -- attention weights are free to vary and can be inspected as a
    genuine 7x7 spatial map, unlike CrossAttentionFusion above.
    """
    def __init__(self, dim: int = 256, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn  = nn.MultiheadAttention(embed_dim=dim, num_heads=heads,
                                           dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop  = nn.Dropout(dropout)

    def forward(self, meta_feat: torch.Tensor, img_tokens: torch.Tensor,
                return_attn: bool = False):
        q = meta_feat.unsqueeze(1)   # [B, 1, dim]
        attended, attn_w = self.attn(
            q, img_tokens, img_tokens,
            need_weights=return_attn, average_attn_weights=False,
        )                             # attended: [B, 1, dim]; attn_w: [B, heads, 1, 49] or None
        x = self.norm1(meta_feat + self.drop(attended.squeeze(1)))   # residual 1
        x = self.norm2(x + self.drop(self.ff(x)))                    # residual 2 (FF)
        return (x, attn_w) if return_attn else x


class BrainFusionLiteV2(nn.Module):
    """
    Corrected proposed model (Section IV-D2): metadata attends over 49 real
    spatial image tokens instead of a single pooled image vector, fixing the
    degenerate single-token softmax in the original BrainFusionLite/
    CrossAttentionFusion design. The age-conditioned attended summary is
    combined (residual add + LayerNorm) with the globally pooled image
    feature before classification, so the model still has direct access to
    whole-image context in addition to the attention-selected summary.

    in_chans (default 4: FLAIR, T1, T1ce, T2) is configurable so this same
    architecture can be trained on a reduced-modality subset -- e.g.
    in_chans=2 for a FLAIR+T1ce-only control, matched against an external
    validation cohort that does not distribute all four modalities
    (Section VI-I).
    """
    def __init__(self,
                 meta_in: int = 1,
                 dim: int = 256,
                 attn_heads: int = 4,
                 num_classes: int = 2,
                 dropout: float = 0.3,
                 in_chans: int = 4):
        super().__init__()
        self.image_branch = ImageBranchSpatial(out_dim=dim, dropout=dropout, in_chans=in_chans)
        self.meta_branch  = MetadataBranch(in_dim=meta_in, out_dim=dim, dropout=dropout)
        self.fusion       = SpatialCrossAttentionFusion(dim=dim, heads=attn_heads)
        self.combine_norm = nn.LayerNorm(dim)
        self.classifier   = ClassifierHead(in_dim=dim, num_classes=num_classes, dropout=dropout)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor,
                return_attn: bool = False):
        pooled_img, img_tokens = self.image_branch(image)   # [B,256], [B,49,256]
        meta_feat = self.meta_branch(metadata)               # [B, 256]
        if return_attn:
            attended, attn_w = self.fusion(meta_feat, img_tokens, return_attn=True)
        else:
            attended = self.fusion(meta_feat, img_tokens)
            attn_w = None
        fused = self.combine_norm(pooled_img + attended)      # [B, 256]
        logits = self.classifier(fused)
        return (logits, attn_w) if return_attn else logits


# ---------------------------------------------------------------------------
# 5c. Multi-slice (2.5D) extension of BrainFusionLiteV2
# ---------------------------------------------------------------------------

class MultiSliceBrainFusionLiteV2(nn.Module):
    """
    Extends BrainFusionLiteV2 to a small slice neighborhood (default: the
    best-selected slice plus its immediate axial neighbors, 3 slices total)
    instead of a single slice. The same shared EfficientNet-B0 encoder
    (ImageBranchSpatial) is applied to every slice in the window; the
    resulting spatial token grids are concatenated along the sequence
    dimension before fusion, so metadata attends over N*49 real spatial
    tokens spanning every slice in the window (147 for N=3) instead of 49
    tokens from one slice. Pooled image features are averaged across the
    window. The metadata branch, fusion module, and classifier head are
    otherwise unchanged from BrainFusionLiteV2, so any accuracy difference
    is attributable to the added slice context, not a different fusion
    mechanism or classifier -- unlike multislice_aggregation_probe.py
    (Section VI-F4), which only averages an already-trained single-slice
    model's output probabilities post-hoc, this model is trained end-to-end
    on the multi-slice input from scratch.
    """
    def __init__(self,
                 meta_in: int = 1,
                 dim: int = 256,
                 attn_heads: int = 4,
                 num_classes: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.image_branch = ImageBranchSpatial(out_dim=dim, dropout=dropout)
        self.meta_branch  = MetadataBranch(in_dim=meta_in, out_dim=dim, dropout=dropout)
        self.fusion       = SpatialCrossAttentionFusion(dim=dim, heads=attn_heads)
        self.combine_norm = nn.LayerNorm(dim)
        self.classifier   = ClassifierHead(in_dim=dim, num_classes=num_classes, dropout=dropout)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor,
                return_attn: bool = False):
        # image: [B, N, 4, 224, 224]
        B, N = image.shape[0], image.shape[1]
        flat = image.reshape(B * N, *image.shape[2:])
        pooled_flat, tokens_flat = self.image_branch(flat)         # [B*N,256], [B*N,49,256]
        pooled_img = pooled_flat.view(B, N, -1).mean(dim=1)        # [B, 256]
        tokens = tokens_flat.view(B, N * tokens_flat.shape[1], -1) # [B, N*49, 256]
        meta_feat = self.meta_branch(metadata)                     # [B, 256]
        if return_attn:
            attended, attn_w = self.fusion(meta_feat, tokens, return_attn=True)
        else:
            attended = self.fusion(meta_feat, tokens)
            attn_w = None
        fused = self.combine_norm(pooled_img + attended)           # [B, 256]
        logits = self.classifier(fused)
        return (logits, attn_w) if return_attn else logits


# ---------------------------------------------------------------------------
# 6. Class-weighted sampler + loss
# ---------------------------------------------------------------------------

def make_sampler_and_criterion(labels: np.ndarray, device: torch.device):
    counts  = np.bincount(labels)                          # [n_LGG, n_HGG]
    weights = 1.0 / counts                                 # inverse frequency
    sample_weights = torch.tensor([weights[l] for l in labels], dtype=torch.float)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    class_weights = torch.tensor(weights / weights.sum(), dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    return sampler, criterion


# ---------------------------------------------------------------------------
# 7. Train / eval loops
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for images, metadata, labels in loader:
        images   = images.to(device)
        metadata = metadata.to(device)
        labels   = labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, enabled=(device.type == "cuda")):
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
    total_loss, correct, n = 0.0, 0, 0
    all_probs, all_labels  = [], []
    for images, metadata, labels in loader:
        images   = images.to(device)
        metadata = metadata.to(device)
        labels   = labels.to(device)
        logits   = model(images, metadata)
        loss     = criterion(logits, labels)
        probs    = torch.softmax(logits, dim=1)[:, 1]
        total_loss += loss.item() * len(labels)
        correct    += (logits.argmax(1) == labels).sum().item()
        n          += len(labels)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    preds = (np.array(all_probs) >= 0.5).astype(int)
    auc   = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    f1    = f1_score(all_labels, preds, pos_label=0)   # LGG is the minority class
    return total_loss / n, correct / n, auc, f1


# ---------------------------------------------------------------------------
# 8. 5-Fold Cross-Validation training
# ---------------------------------------------------------------------------

def train(
    df: pd.DataFrame,
    cache: dict,
    n_folds: int    = 5,
    epochs: int     = 30,
    batch_size: int = 8,
    lr: float       = 3e-4,
    save_dir: str   = "./brats2020/checkpoints",
):
    import sys, time
    sys.stdout.reconfigure(line_buffering=True)

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\n", flush=True)

    labels = df["label"].values
    skf    = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels), 1):
        print(f"{'='*55}")
        print(f"  Fold {fold}/{n_folds}")
        print(f"{'='*55}")

        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        sampler, criterion = make_sampler_and_criterion(
            train_df["label"].values, device
        )

        train_ds = BraTSDataset(train_df, slice_cache=cache)
        val_ds   = BraTSDataset(val_df,   slice_cache=cache)

        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=0, pin_memory=False)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                                  shuffle=False, num_workers=0, pin_memory=False)

        model     = BrainFusionLite(meta_in=len(META_COLS)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler    = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        best_auc, best_path = 0.0, save_dir / f"fold{fold}_best.pt"

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_one_epoch(
                model, train_loader, optimizer, criterion, device, scaler
            )
            val_loss, val_acc, val_auc, val_f1 = evaluate(
                model, val_loader, criterion, device
            )
            scheduler.step()
            elapsed = time.time() - t0

            flag = ""
            if val_auc > best_auc:
                best_auc = val_auc
                torch.save(model.state_dict(), best_path)
                flag = "  *"

            if epoch % 5 == 0 or epoch == 1:
                print(f"  Ep {epoch:02d}/{epochs} ({elapsed:.0f}s) | "
                      f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f} | "
                      f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} "
                      f"AUC={val_auc:.3f} F1(LGG)={val_f1:.3f}{flag}", flush=True)

        print(f"  Fold {fold} best AUC = {best_auc:.4f}  -> {best_path}\n")
        fold_results.append(best_auc)

    print(f"\n{'='*55}")
    print(f"  5-Fold CV AUC: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
    print(f"{'='*55}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if not META_CSV.exists():
        print(f"ERROR: {META_CSV} not found. Run stage2_preprocessing.py first.")
        return

    from stage2_preprocessing import CACHE_FILE, build_slice_cache
    df    = pd.read_csv(META_CSV)
    cache = (load_slice_cache() if CACHE_FILE.exists() else build_slice_cache())

    train(df, cache)


if __name__ == "__main__":
    main()
