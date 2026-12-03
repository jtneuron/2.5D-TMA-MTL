from typing import List

import numpy as np
import torch


def augment_layers(layers: List[torch.Tensor], noise: float = 0.3, scale=(0.9, 1.1), drop: float = 0.1,
                   shuffle: bool = True, mixup_alpha: float = 0.2) -> List[torch.Tensor]:
    if noise > 0:
        layers = [x + torch.randn_like(x) * noise for x in layers]
    if scale is not None:
        lo, hi = scale
        layers = [x * (lo + (hi - lo) * torch.rand(1, device=x.device)) for x in layers]
    if drop > 0:
        layers = [x * (torch.rand_like(x) > drop).to(x.dtype) for x in layers]
    if shuffle:
        layers = [x[:, torch.randperm(x.shape[1], device=x.device)] for x in layers]
    if mixup_alpha > 0 and len(layers) > 1:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        mixed = []
        for i, x in enumerate(layers):
            nb = layers[(i + 1) % len(layers)]
            n = min(x.shape[1], nb.shape[1])
            mixed.append(lam * x[:, :n] + (1 - lam) * nb[:, :n])
        layers = mixed
    return layers
