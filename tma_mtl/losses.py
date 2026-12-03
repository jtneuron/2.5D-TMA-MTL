from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

LAUREN_TO_COMPONENTS = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (1.0, 1.0)}


def lauren_targets(y3: torch.Tensor) -> torch.Tensor:
    return torch.tensor([LAUREN_TO_COMPONENTS[int(v)] for v in y3.reshape(-1)], dtype=torch.float32,
                        device=y3.device)


def lauren_loss(logits: torch.Tensor, y3: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, lauren_targets(y3))


def ce_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.reshape(-1).long()
    if (y >= 0).sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits, y, ignore_index=-1)


def survival_bin_edges(train_times: np.ndarray, n_bins: int = 4) -> np.ndarray:
    edges = np.quantile(np.asarray(train_times, dtype=np.float64), np.linspace(0.0, 1.0, n_bins + 1))
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-6
    return edges


def time_to_bin(times: torch.Tensor, edges: np.ndarray) -> torch.Tensor:
    b = np.digitize(np.atleast_1d(times.detach().float().cpu().numpy()), edges[1:-1], right=False)
    return torch.as_tensor(np.clip(b, 0, len(edges) - 2), dtype=torch.long, device=times.device)


def survival_nll(logits: torch.Tensor, times: torch.Tensor, events: torch.Tensor, edges: np.ndarray,
                 eps: float = 1e-7) -> torch.Tensor:
    y = time_to_bin(times.reshape(-1), edges).view(-1, 1)
    c = events.reshape(-1, 1).float()
    hazards = torch.sigmoid(logits)
    s = torch.cumprod(1.0 - hazards, dim=1)
    s_pad = torch.cat([torch.ones_like(c), s], dim=1)
    s_prev = torch.gather(s_pad, 1, y).clamp(min=eps)
    h_this = torch.gather(hazards, 1, y).clamp(min=eps)
    s_this = torch.gather(s_pad, 1, y + 1).clamp(min=eps)
    loss = -c * (torch.log(s_prev) + torch.log(h_this)) - (1.0 - c) * torch.log(s_this)
    return loss.mean()


def survival_risk(logits: torch.Tensor) -> torch.Tensor:
    return -torch.cumprod(1.0 - torch.sigmoid(logits), dim=1).sum(dim=1)


def total_loss(out: Dict[str, object], batch_labels: Dict[str, torch.Tensor], tasks: Sequence[dict],
               edges: np.ndarray, lambda_aux: float = 0.01, lambda_div: float = 0.1) -> Dict[str, torch.Tensor]:
    terms = {}
    logits: List[torch.Tensor] = out["logits"]
    for t, spec in enumerate(tasks):
        kind, key = spec["kind"], spec.get("label")
        if kind == "lauren":
            terms[spec["name"]] = lauren_loss(logits[t], batch_labels[key])
        elif kind == "binary":
            terms[spec["name"]] = ce_loss(logits[t], batch_labels[key])
        elif kind == "survival":
            terms[spec["name"]] = survival_nll(logits[t], batch_labels[spec["time"]], batch_labels[spec["event"]], edges)
        else:
            raise ValueError(kind)
    loss = sum(terms.values()) + lambda_aux * out["aux"] + lambda_div * out["div"]
    terms["aux"], terms["div"], terms["total"] = out["aux"], out["div"], loss
    return terms
