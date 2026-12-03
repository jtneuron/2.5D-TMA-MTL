<p align="center">
  <img src="assets/logo.svg" width="160" alt="2.5D-TMA-MTL">
</p>

# Multi-Instance Learning on 2.5D Tissue Microarrays for Gastric Cancer Multi-Task Analysis

PyTorch implementation of the multi-task framework for 2.5D tissue microarrays (seven depth-ordered serial sections of
the same tissue core per patient). The framework is plug-and-play with mainstream MIL networks and jointly predicts
biomarkers (PD-L1 expression and Claudin-18.2 status, or HER2 status), the Lauren subtype and overall survival.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of the 2.5D-TMA-MTL pipeline">
</p>

The patch features of the seven layers pass through the Task Conditional Dynamic Routing block (task-aware masking
expert and task-driven top-1 routing over four experts), the MIL network of each layer, the Slice Sequence Perception
block (depth positional embedding and Transformer encoder), the Task-Aware Fusion block (channel attention and
per-task slide attention) and the Dynamic Knowledge Exchange block (five-stage routing with intra-task and cross-task
Gumbel-Softmax selection and an adaptive gate), followed by the task heads.

## Correspondence with the paper

The whole network is in `tma_mtl/models/framework.py`.

| Paper | Code (`tma_mtl/models/framework.py` unless stated otherwise) |
|---|---|
| Task embedding, X_cond (Sec. III-C-1) | `TCDRBlock.forward` |
| Eq. (1) task-driven gate, Top-K | `TaskDrivenGate` |
| Eq. (2) retention probability π, mask M = 1[π > τ], straight-through estimator | `TaskAwareMaskExpert`, `straight_through_mask` |
| Eq. (3) feature-aware experts + linear residual W_skip | `TCDRBlock.run_experts`, `TCDRBlock.forward` |
| Eqs. (4)–(5) load-balancing loss | `load_balancing_loss` |
| Eq. (6) diversity loss (m = 0.5) | `diversity_loss` |
| z = MIL(LN(X_moe)) | `SlideAggregator`, `ABMILEmbed`, `AttriMILEmbed` |
| Slice Sequence Perception block (Sec. III-C-2) | `SliceSequencePerception` |
| Task-Aware Fusion block (Sec. III-D-1) | `ChannelAttention`, `SlideAttention`, `TaskAwareFusion` |
| Dynamic Knowledge Exchange block, Eqs. (7)–(11) (Sec. III-D-2) | `Adds`, `DynamicKnowledgeExchange` |
| Forward pass (Algorithm S.Alg.1 of the supplementary material) | `TMAMultiTaskNet.forward` |
| Eqs. (12)–(15) losses | `tma_mtl/losses.py` |
| Evaluation protocol, thresholds, metrics (Sec. IV-B) | `train.py`, `tma_mtl/metrics.py` |
| Bootstrap confidence intervals, paired bootstrap test, risk groups / HR / log-rank (Sec. IV-B, V-A) | `tma_mtl/stats.py`, `compare.py` |

Default hyper-parameters (`configs/*.yaml`): E = 4 experts, K = 1, 64-d task embedding, τ = 0.85, 512-d slide vectors,
8 SSP heads, S = 5 DKE stages with 256-d representations, λ_aux = 0.01, λ_div = 0.1, four survival time bins;
Adam, 15 epochs, batch size 1.

## Installation

```bash
pip install -r requirements.txt
```

## Data

Patch features are extracted once with a frozen pathology foundation model (UNI by default; 224 × 224 patches at 20×,
at most 256 patches per layer). The training script reads a `torch.save`d list of patients:

```python
{"patient_id": "P001",
 "layers": [Tensor(N_1, D), ..., Tensor(N_7, D)],        # depth order
 "labels": {"pdl1": 0/1, "claudin": 0/1, "lauren": 0/1/2,  # intestinal / diffuse / mixed
            "her2": 0/1/-1,                                # -1: not available (excluded from that task)
            "os_time": months, "os_event": 1 = death, 0 = censored}}
```

`tests/make_synthetic_data.py` writes a random dataset in this format.

## Training and evaluation

```bash
# FDZS-2.5D (mean and s.d. over the five folds)
python train.py --config configs/fdzs_2p5d.yaml --data data/FDZS-2.5D_UNI.pt --out runs/fdzs_attrimil --mil attrimil
# XM-2.5D (pooled out-of-fold estimates with 95% bootstrap confidence intervals)
python train.py --config configs/xm_2p5d.yaml --data data/XM-2.5D_UNI.pt --out runs/xm_attrimil
# paired patient-level bootstrap test (B = 10,000) between two runs
python compare.py --config configs/fdzs_2p5d.yaml --ours runs/fdzs_attrimil --baseline runs/<baseline_run>
```

Protocol: a single patient-level 5-fold cross-validation (all layers of a patient stay in the same partition); in each
fold the patients are split 7:1:2 into training, validation and test sets. The validation set is used only to select
the epoch (highest mean of the classification AUCs and the C-index). Decision thresholds are chosen on the training
set of each fold by maximising Youden's index and applied unchanged to the held-out fold; for the Lauren subtype the
AUC is the mean of the two component AUCs, and BAcc / macro-F1 use the three decoded classes. Survival time bins are
quantiles of the training-set survival times.

Settings of our experiments that are not part of the method are exposed in the configuration files: feature-level
augmentation of the training patients (Gaussian noise, scaling, feature dropout, patch shuffling, neighbouring-layer
mixing), the cosine learning-rate schedule (1e-5 to 5e-7, weight decay 1e-5), and the DKE routing at inference
(`eval_routing: gumbel_hard`, a hard Gumbel-Softmax sample as in our experiments; `argmax` gives deterministic
routing).

## MIL networks

`abmil`, `attrimil` and `mean` are built in. Other MIL networks (DSMIL, TransMIL, ILRA, S4MIL, HVTSurv, DGRMIL,
ACMIL) are used through their official implementations: register a module that maps `(N, 512)` patch features to a
512-d bag embedding,

```python
from tma_mtl.models import register_mil

@register_mil("transmil")
def build(dim):
    return MyTransMILEmbedding(dim)     # returns the bag embedding, without the classifier
```

and select it with `--mil transmil`.

## Tests

```bash
python tests/test_forward.py
```
checks the tensor shapes of every step, the mask semantics of Eq. (2) and its straight-through gradient, one
optimisation step of Eq. (15), and the three-task (XM-2.5D) configuration with ABMIL.
