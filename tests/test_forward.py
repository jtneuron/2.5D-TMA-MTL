import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tma_mtl.losses import survival_bin_edges, total_loss
from tma_mtl.models import TMAMultiTaskNet
from tma_mtl.models.framework import TCDRBlock, straight_through_mask

TASKS = [{"name": "PD-L1", "kind": "binary", "label": "pdl1", "out": 2},
         {"name": "Claudin-18.2", "kind": "binary", "label": "claudin", "out": 2},
         {"name": "Lauren", "kind": "lauren", "label": "lauren", "out": 2},
         {"name": "OS", "kind": "survival", "time": "os_time", "event": "os_event", "out": 4}]


def _layers(v=7, d=1024):
    return [torch.randn(1, int(np.random.randint(40, 256)), d) for _ in range(v)]


def test_retention_mask_semantics():
    pi = torch.tensor([0.10, 0.85, 0.86, 0.99], requires_grad=True)
    m = straight_through_mask(pi, 0.85)
    assert m.tolist() == [0.0, 0.0, 1.0, 1.0]
    m.sum().backward()
    assert torch.allclose(pi.grad, torch.ones(4))


def test_tcdr_shapes():
    blk = TCDRBlock(1024, 512, n_tasks=4)
    x_moe, extra = blk(torch.randn(1, 100, 1024), task_id=2)
    assert x_moe.shape == (1, 100, 512)
    assert extra["aux"].ndim == 0 and extra["div"].ndim == 0


def test_framework_train_and_eval():
    torch.manual_seed(0)
    model = TMAMultiTaskNet(feature_dim=1024, task_out_dims=[t["out"] for t in TASKS], mil="attrimil")
    out = model(_layers())
    assert [tuple(l.shape) for l in out["logits"]] == [(1, 2), (1, 2), (1, 2), (1, 4)]
    labels = {"pdl1": torch.tensor([1]), "claudin": torch.tensor([0]), "lauren": torch.tensor([2]),
              "os_time": torch.tensor([30.0]), "os_event": torch.tensor([1])}
    terms = total_loss(out, labels, TASKS, survival_bin_edges(np.array([5.0, 12.0, 24.0, 48.0, 90.0])))
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    opt.zero_grad()
    terms["total"].backward()
    assert model.tcdr.mask_expert.net[0].weight.grad is not None
    assert model.dke.u.grad is not None and model.dke.beta.grad is not None
    opt.step()
    model.eval()
    with torch.no_grad():
        out = model(_layers())
    assert len(out["slide_weights"]) == 4 and out["slide_weights"][0].shape == (1, 7)


def test_xm_three_tasks_abmil():
    model = TMAMultiTaskNet(feature_dim=1024, task_out_dims=[2, 2, 4], mil="abmil")
    out = model(_layers())
    assert [tuple(l.shape) for l in out["logits"]] == [(1, 2), (1, 2), (1, 4)]


if __name__ == "__main__":
    for f in (test_retention_mask_semantics, test_tcdr_shapes, test_framework_train_and_eval, test_xm_three_tasks_abmil):
        f()
        print("ok", f.__name__)
    m = TMAMultiTaskNet(feature_dim=1024, task_out_dims=[2, 2, 2, 4], mil="attrimil")
    n_all = sum(p.numel() for p in m.parameters())
    n_exp = sum(p.numel() for p in m.tcdr.experts[0].parameters())
    print("parameters: total %.2f M, one expert %.2f M, activated per patch (top-1 of 4) %.2f M"
          % (n_all / 1e6, n_exp / 1e6, (n_all - 3 * n_exp) / 1e6))
