"""
multislice_model.py -- In-RAM dataset for MultiSliceBrainFusionLiteV2
(stage3_model.py), a real architectural extension of the deployable
pipeline that trains on a 3-slice window per subject (best_slice-1,
best_slice, best_slice+1, clamped at the volume boundary) instead of a
single slice.

Distinct from multislice_aggregation_probe.py (Section VI-F4), which
reuses an already-trained single-slice model and only averages its
output probabilities across neighboring slices at inference time, with
no retraining: this dataset feeds the full 3-slice window into the
model during training itself, so the network can learn to combine
slices rather than only average post-hoc predictions.
"""
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from stage2_preprocessing import load_image_tensor

N_SLICES_PER_VOLUME = 155
WINDOW = 1   # neighbors on each side; WINDOW=1 -> 3-slice window


class MultiSliceInMemoryDataset(Dataset):
    """Pre-loads a (2*window+1)-slice window per subject into RAM."""

    def __init__(self, df: pd.DataFrame, cache: dict, meta_cols, window: int = WINDOW):
        n = len(df)
        print(f"  Pre-loading {n} samples ({2*window+1} slices each) into RAM...",
              end="", flush=True)
        t0 = time.time()

        self.images = []
        self.metadata = []
        self.labels = []

        for i in range(n):
            row = df.iloc[i]
            volume_id = int(row["volume_id"])
            key = str(volume_id)
            best_slice = cache[key]["best_slice"] if key in cache else 77
            slice_ids = [max(0, min(N_SLICES_PER_VOLUME - 1, best_slice + d))
                         for d in range(-window, window + 1)]
            stack = np.stack([load_image_tensor(volume_id, s) for s in slice_ids])  # [N,4,224,224]
            self.images.append(torch.from_numpy(stack))
            self.metadata.append(torch.tensor(row[meta_cols].values.astype(np.float32)))
            self.labels.append(torch.tensor(int(row["label"]), dtype=torch.long))

        print(f" done in {time.time()-t0:.0f}s", flush=True)
        self.label_array = np.array([l.item() for l in self.labels])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.metadata[idx], self.labels[idx]
