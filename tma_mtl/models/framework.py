from typing import Callable, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskAwareMaskExpert(nn.Module):
    def __init__(self, in_dim: int, task_embed_dim: int, hidden_dim: int = None):
        super(TaskAwareMaskExpert, self).__init__()
        input_dim = in_dim + task_embed_dim
        if hidden_dim is None:
            hidden_dim = max(64, input_dim // 4)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_cond: torch.Tensor) -> torch.Tensor:
        logits = self.net(x_cond)
        pi = torch.sigmoid(logits)
        pi = pi.squeeze(-1)
        return pi


def straight_through_mask(pi: torch.Tensor, tau: float) -> torch.Tensor:
    hard_mask = (pi > tau).to(pi.dtype)
    mask = hard_mask - pi.detach() + pi
    return mask


class TaskDrivenGate(nn.Module):
    def __init__(self, in_dim: int, task_embed_dim: int, num_experts: int, top_k: int):
        super(TaskDrivenGate, self).__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.fc = nn.Linear(in_dim + task_embed_dim, num_experts)

    def forward(self, x_hat: torch.Tensor):
        gate_logits = self.fc(x_hat)
        scores = F.softmax(gate_logits, dim=-1)
        topk_weights, topk_index = torch.topk(scores, k=self.top_k, dim=-1)
        return scores, topk_weights, topk_index


def load_balancing_loss(scores: torch.Tensor, topk_index: torch.Tensor, num_experts: int) -> torch.Tensor:
    p_bar = scores.reshape(-1, num_experts).mean(dim=0)
    one_hot = F.one_hot(topk_index.reshape(-1), num_classes=num_experts).to(scores.dtype)
    c = one_hot.mean(dim=0)
    loss = num_experts * torch.sum(p_bar * c)
    return loss


def diversity_loss(x_moe: torch.Tensor, margin: float = 0.5, max_pairs: int = 256) -> torch.Tensor:
    batch_size, num_patches, dim = x_moe.shape
    if num_patches <= 1:
        return x_moe.new_zeros(())

    features = F.normalize(x_moe.reshape(batch_size * num_patches, dim), dim=-1)
    num_pairs = min(2 * num_patches, max_pairs)
    index_a = torch.randint(0, features.shape[0], (num_pairs,), device=features.device)
    index_b = torch.randint(0, features.shape[0], (num_pairs,), device=features.device)

    cosine_similarity = (features[index_a] * features[index_b]).sum(dim=-1)
    loss = F.relu(cosine_similarity - margin).mean()
    return loss


class TCDRBlock(nn.Module):
    def __init__(self,
                 in_dim: int,
                 out_dim: int = 512,
                 n_tasks: int = 4,
                 task_embed_dim: int = 64,
                 num_experts: int = 4,
                 top_k: int = 1,
                 tau: float = 0.85,
                 expert_hidden_dim: int = None,
                 mask_hidden_dim: int = None,
                 div_margin: float = 0.5,
                 expert_dropout: float = 0.1):
        super(TCDRBlock, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.tau = float(tau)
        self.div_margin = div_margin

        self.task_embedding = nn.Embedding(n_tasks, task_embed_dim)

        self.mask_expert = TaskAwareMaskExpert(in_dim, task_embed_dim, mask_hidden_dim)

        self.gate = TaskDrivenGate(in_dim, task_embed_dim, num_experts, top_k)

        if expert_hidden_dim is None:
            expert_hidden_dim = max(out_dim, in_dim // 2)
        expert_list = []
        for _ in range(num_experts):
            expert = nn.Sequential(
                nn.Linear(in_dim, expert_hidden_dim),
                nn.ReLU(),
                nn.Dropout(expert_dropout),
                nn.Linear(expert_hidden_dim, out_dim),
            )
            expert_list.append(expert)
        self.experts = nn.ModuleList(expert_list)

        if in_dim != out_dim:
            self.w_skip = nn.Linear(in_dim, out_dim, bias=False)
        else:
            self.w_skip = nn.Identity()

    def run_experts(self, x_masked: torch.Tensor, topk_weights: torch.Tensor, topk_index: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, dim = x_masked.shape

        flat_x = x_masked.reshape(batch_size * num_patches, dim)
        flat_x = flat_x.repeat_interleave(self.top_k, dim=0)
        flat_index = topk_index.reshape(-1)

        expert_output = flat_x.new_zeros(flat_x.shape[0], self.out_dim)
        for expert_id in range(self.num_experts):
            selected = flat_index == expert_id
            if not selected.any():
                continue
            expert_output[selected] = self.experts[expert_id](flat_x[selected])

        expert_output = expert_output.view(batch_size, num_patches, self.top_k, self.out_dim)
        expert_output = expert_output * topk_weights.unsqueeze(-1)
        expert_output = expert_output.sum(dim=2)
        return expert_output

    def forward(self, x: torch.Tensor, task_id: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size, num_patches, _ = x.shape

        task_index = torch.full((batch_size,), task_id, dtype=torch.long, device=x.device)
        e_task = self.task_embedding(task_index)
        e_task = e_task.unsqueeze(1).expand(batch_size, num_patches, -1)
        x_cond = torch.cat([x, e_task], dim=-1)

        pi = self.mask_expert(x_cond)
        mask = straight_through_mask(pi, self.tau)
        x_masked = mask.unsqueeze(-1) * x

        x_hat = torch.cat([x_masked, e_task], dim=-1)
        scores, topk_weights, topk_index = self.gate(x_hat)

        expert_output = self.run_experts(x_masked, topk_weights, topk_index)
        residual = self.w_skip(x)
        x_moe = expert_output + residual

        info = {
            "pi": pi.detach(),
            "mask": (pi > self.tau).detach(),
        }
        if self.training:
            info["aux"] = load_balancing_loss(scores, topk_index, self.num_experts)
            info["div"] = diversity_loss(x_moe, self.div_margin)
        return x_moe, info


MIL_REGISTRY: Dict[str, Callable[[int], nn.Module]] = {}


def register_mil(name: str):
    def decorator(builder):
        MIL_REGISTRY[name.lower()] = builder
        return builder
    return decorator


def build_mil(name: str, dim: int = 512) -> nn.Module:
    key = name.lower()
    if key not in MIL_REGISTRY:
        raise KeyError("Unknown MIL network '%s'. Available: %s" % (name, sorted(MIL_REGISTRY.keys())))
    return MIL_REGISTRY[key](dim)


class GatedAttention(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, sharp: bool = False, temperature: float = 1.0):
        super(GatedAttention, self).__init__()
        if sharp:
            self.v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        else:
            self.v = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Tanh())
        self.u = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Sigmoid())
        self.w = nn.Linear(hidden_dim, 1)
        self.tau = temperature

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        a_v = self.v(h)
        a_u = self.u(h)
        scores = self.w(a_v * a_u).squeeze(-1)
        weights = F.softmax(scores / self.tau, dim=0)
        return weights


class ABMILEmbed(nn.Module):
    def __init__(self, dim: int = 512):
        super(ABMILEmbed, self).__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.ReLU())
        self.attn = GatedAttention(dim, max(256, dim // 4), sharp=True, temperature=0.5)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = self.proj(h)
        weights = self.attn(h)
        bag = weights @ h
        return bag


class AttriMILEmbed(nn.Module):
    def __init__(self, dim: int = 512):
        super(AttriMILEmbed, self).__init__()
        self.adaptor = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
        )
        self.attn = GatedAttention(dim, dim // 2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.adaptor(h)
        weights = self.attn(h)
        bag = weights @ h
        return bag


class MeanEmbed(nn.Module):
    def __init__(self, dim: int = 512):
        super(MeanEmbed, self).__init__()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h.mean(dim=0)


register_mil("abmil")(ABMILEmbed)
register_mil("attrimil")(AttriMILEmbed)
register_mil("mean")(MeanEmbed)


class SlideAggregator(nn.Module):
    def __init__(self, mil_name: str, dim: int = 512):
        super(SlideAggregator, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.mil = build_mil(mil_name, dim)

    def forward(self, x_moe: torch.Tensor) -> torch.Tensor:
        x = self.norm(x_moe)
        slide_vectors = []
        for b in range(x.shape[0]):
            slide_vectors.append(self.mil(x[b]))
        return torch.stack(slide_vectors, dim=0)


class SliceSequencePerception(nn.Module):
    def __init__(self, dim: int = 512, num_layers_v: int = 7, n_heads: int = 8, ff_mult: int = 2,
                 dropout: float = 0.1):
        super(SliceSequencePerception, self).__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, num_layers_v, dim) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=n_heads,
            dim_feedforward=dim * ff_mult,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        num_layers = h.shape[1]
        h = h + self.pos_embed[:, :num_layers]
        h = self.encoder(h)
        h = self.norm(h)
        return h


class ChannelAttention(nn.Module):
    def __init__(self, dim: int = 512):
        super(ChannelAttention, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.lam = nn.Parameter(torch.tensor(0.5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        max_pooled = h.max(dim=1, keepdim=True).values
        avg_pooled = h.mean(dim=1, keepdim=True)
        pooled = torch.cat([max_pooled, avg_pooled], dim=-1)
        a = torch.sigmoid(self.mlp(pooled))
        lam = torch.sigmoid(self.lam)
        h_hat = lam * h * a + (1.0 - lam) * h
        return h_hat


class SlideAttention(nn.Module):
    def __init__(self, dim: int = 512, attn_dim: int = 128):
        super(SlideAttention, self).__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim, bias=False), nn.ReLU())
        self.semantic = nn.Sequential(nn.Linear(dim, attn_dim), nn.Tanh())
        self.gating = nn.Sequential(nn.Linear(dim, attn_dim), nn.Sigmoid())
        self.score = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor):
        h = self.proj(h)
        semantic = self.semantic(h)
        gating = self.gating(h)
        slide_scores = self.score(semantic * gating).squeeze(-1)
        slide_weights = F.softmax(slide_scores, dim=1)
        h_patient = torch.einsum("bv,bvd->bd", slide_weights, h)
        return h_patient, slide_weights


class TaskAwareFusion(nn.Module):
    def __init__(self, n_tasks: int, dim: int = 512, attn_dim: int = 128):
        super(TaskAwareFusion, self).__init__()
        self.channel_attention = ChannelAttention(dim)
        self.slide_attention = nn.ModuleList([SlideAttention(dim, attn_dim) for _ in range(n_tasks)])

    def forward(self, h_ssp: torch.Tensor, task_id: int):
        h_hat = self.channel_attention(h_ssp)
        h_patient, slide_weights = self.slide_attention[task_id](h_hat)
        return h_patient, slide_weights


class Adds(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, init_weights: Sequence[float] = (1.0, 0.5)):
        super(Adds, self).__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        if init_weights is not None and len(init_weights) > 0 and in_dim % out_dim == 0:
            num_extra_blocks = in_dim // out_dim - 1
            blocks = [torch.eye(out_dim) * init_weights[0]]
            for _ in range(num_extra_blocks):
                blocks.append(torch.eye(out_dim) * init_weights[1] / max(num_extra_blocks, 1))
            self.linear.weight = nn.Parameter(torch.cat(blocks, dim=1))
        else:
            nn.init.kaiming_normal_(self.linear.weight, mode="fan_out", nonlinearity="relu")
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, parts: List[torch.Tensor]) -> torch.Tensor:
        x = torch.cat(parts, dim=-1)
        x = self.linear(x)
        x = self.norm(x)
        x = F.relu(x)
        return x


class DynamicKnowledgeExchange(nn.Module):
    def __init__(self,
                 n_tasks: int,
                 n_stages: int = 5,
                 patient_dim: int = 512,
                 dim: int = 256,
                 ssp_flat_dim: int = 512 * 7,
                 gumbel_tau: float = 1.0,
                 eval_routing: str = "gumbel_hard",
                 init_weights: Sequence[float] = (1.0, 0.5),
                 dropout: float = 0.1):
        super(DynamicKnowledgeExchange, self).__init__()
        if eval_routing not in ("gumbel_hard", "argmax"):
            raise ValueError("eval_routing must be 'gumbel_hard' or 'argmax'")
        self.T = n_tasks
        self.S = n_stages
        self.dim = dim
        self.gumbel_tau = gumbel_tau
        self.eval_routing = eval_routing

        self.w_t = nn.ModuleList([nn.Linear(patient_dim, dim) for _ in range(n_tasks)])

        u_init = torch.full((n_tasks, n_stages, n_stages), -10.0)
        for s in range(n_stages):
            u_init[:, s, :s] = 1.0
        self.u = nn.Parameter(u_init)

        self.beta = nn.Parameter(torch.zeros(n_tasks, n_stages, n_tasks, n_stages))

        adds_list = [nn.Identity()]
        for s in range(1, n_stages):
            adds_list.append(Adds(s * dim + ssp_flat_dim, dim, init_weights))
        self.adds = nn.ModuleList(adds_list)

        mlp_per_task = []
        for _ in range(n_tasks):
            mlp_list = [nn.Identity()]
            for s in range(1, n_stages):
                mlp_list.append(nn.Sequential(
                    nn.Linear(dim, dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim, dim),
                ))
            mlp_per_task.append(nn.ModuleList(mlp_list))
        self.mlp = nn.ModuleList(mlp_per_task)

        proj_list = [nn.Identity()]
        for s in range(1, n_stages):
            proj_list.append(nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU()))
        self.proj = nn.ModuleList(proj_list)

        gate_list = [nn.Identity()]
        for s in range(1, n_stages):
            gate_list.append(nn.Linear(2 * dim, 1))
        self.gate = nn.ModuleList(gate_list)

    def route(self, logits: torch.Tensor) -> torch.Tensor:
        if self.training:
            return F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=False)
        if self.eval_routing == "argmax":
            one_hot = F.one_hot(logits.argmax(), num_classes=logits.numel())
            return one_hot.to(logits.dtype)
        return F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=True)

    def intra_task_fusion(self, h: List[List[torch.Tensor]], h_ssp_flat: torch.Tensor, t: int, s: int) -> torch.Tensor:
        alpha = self.route(self.u[t, s, :s])
        parts = []
        for p in range(s):
            parts.append(alpha[p] * h[p][t])
        parts.append(h_ssp_flat)
        fused = self.adds[s](parts)
        intra = self.mlp[t][s](fused)
        return intra

    def cross_task_aggregation(self, h: List[List[torch.Tensor]], t: int, s: int) -> torch.Tensor:
        sources = []
        for t2 in range(self.T):
            if t2 == t:
                continue
            for s2 in range(s):
                sources.append((t2, s2))
        logits = torch.stack([self.beta[t, s, t2, s2] for (t2, s2) in sources])
        beta = self.route(logits)

        h_bar = 0.0
        for i, (t2, s2) in enumerate(sources):
            h_bar = h_bar + beta[i] * h[s2][t2]
        cross = self.proj[s](h_bar)
        return cross

    def forward(self, h_patient: List[torch.Tensor], h_ssp_flat: List[torch.Tensor]) -> List[torch.Tensor]:
        stage0 = []
        for t in range(self.T):
            stage0.append(self.w_t[t](h_patient[t]))
        h = [stage0]

        for s in range(1, self.S):
            current_stage = []
            for t in range(self.T):
                intra = self.intra_task_fusion(h, h_ssp_flat[t], t, s)
                cross = self.cross_task_aggregation(h, t, s)

                gate_input = torch.cat([intra, cross], dim=-1)
                g = torch.sigmoid(self.gate[s](gate_input))
                h_ts = g * intra + (1.0 - g) * cross
                current_stage.append(h_ts)
            h.append(current_stage)

        return h[-1]


class TMAMultiTaskNet(nn.Module):
    def __init__(self,
                 feature_dim: int,
                 task_out_dims: Sequence[int],
                 mil: str = "attrimil",
                 num_layers_v: int = 7,
                 slide_dim: int = 512,
                 dke_dim: int = 256,
                 n_stages: int = 5,
                 num_experts: int = 4,
                 top_k: int = 1,
                 task_embed_dim: int = 64,
                 tau: float = 0.85,
                 ssp_heads: int = 8,
                 gumbel_tau: float = 1.0,
                 eval_routing: str = "gumbel_hard"):
        super(TMAMultiTaskNet, self).__init__()
        self.T = len(task_out_dims)
        self.V = num_layers_v

        self.tcdr = TCDRBlock(
            in_dim=feature_dim,
            out_dim=slide_dim,
            n_tasks=self.T,
            task_embed_dim=task_embed_dim,
            num_experts=num_experts,
            top_k=top_k,
            tau=tau,
        )
        self.mil = SlideAggregator(mil, slide_dim)
        self.ssp = SliceSequencePerception(slide_dim, num_layers_v, ssp_heads)

        self.taf = TaskAwareFusion(self.T, slide_dim)
        self.dke = DynamicKnowledgeExchange(
            n_tasks=self.T,
            n_stages=n_stages,
            patient_dim=slide_dim,
            dim=dke_dim,
            ssp_flat_dim=slide_dim * num_layers_v,
            gumbel_tau=gumbel_tau,
            eval_routing=eval_routing,
        )

        self.heads = nn.ModuleList([nn.Linear(dke_dim, int(d)) for d in task_out_dims])

    def forward(self, layers: List[torch.Tensor]) -> Dict[str, object]:
        if len(layers) != self.V:
            raise ValueError("expected %d layers, got %d" % (self.V, len(layers)))

        aux_loss = layers[0].new_zeros(())
        div_loss = layers[0].new_zeros(())
        h_patient_list = []
        h_ssp_flat_list = []
        slide_weight_list = []
        retention_masks = []

        for t in range(self.T):
            slide_vectors = []
            for x in layers:
                x_moe, info = self.tcdr(x, t)
                if self.training:
                    aux_loss = aux_loss + info["aux"]
                    div_loss = div_loss + info["div"]
                retention_masks.append(info["mask"])
                z = self.mil(x_moe)
                slide_vectors.append(z)

            h = torch.stack(slide_vectors, dim=1)
            h_ssp = self.ssp(h)

            h_patient, slide_weights = self.taf(h_ssp, t)

            h_patient_list.append(h_patient)
            h_ssp_flat_list.append(h_ssp.flatten(start_dim=1))
            slide_weight_list.append(slide_weights)

        h_final = self.dke(h_patient_list, h_ssp_flat_list)
        logits = []
        for t in range(self.T):
            logits.append(self.heads[t](h_final[t]))

        return {
            "logits": logits,
            "aux": aux_loss,
            "div": div_loss,
            "slide_weights": slide_weight_list,
            "retention_masks": retention_masks,
        }
