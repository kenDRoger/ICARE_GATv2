import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def make_class_weighted_sampler(labels, seed=42):
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels)
    weights = np.zeros_like(labels, dtype=np.float64)
    for cls in np.unique(labels):
        weights[labels == cls] = 1.0 / max(counts[cls], 1)

    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(labels),
                                 replacement=True,
                                 generator=g)