#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stance-Conditioned Relation Fusion (SCRF).

Three stance Queries (Favor / Against / Neutral) attend over four multiplex
relation messages as Keys/Values. Softmax is over relations for each stance,
with masking for missing graphs (e.g. no Speaker hypergraph on MT-CSD).

Does not change how those messages are produced.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_STANCES = 3  # favor / against / neutral
NUM_RELATIONS = 4  # speaker / dialogue / temporal / reply
# Frozen target_knowledge rows: [raw, background, favor, against]
STANCE_KNOWLEDGE_ROWS = (2, 3, 1)  # favor, against, background-as-neutral
STANCE_NAMES = ("favor", "against", "neutral")
REL_NAMES = ("speaker", "dialogue", "temporal", "reply")


class StanceConditionedRelationFusion(nn.Module):
    """Q_c = W_Q t_c; K_i^r = W_K [h; m^r; h ⊙ m^r]; V_i^r = W_V m^r.

    Default: z_c = sum_r alpha_{c,r} V^r  (relation values only).
    Query residual: z_c = LN(Q_c + Attn) so the stance prior itself remains
    in the fused vector.
    """

    def __init__(self, hidden_size: int, query_residual: bool = False):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.query_residual = bool(query_residual)
        self.scale = float(hidden_size) ** -0.5
        self.W_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W_k = nn.Linear(hidden_size * 3, hidden_size, bias=False)
        self.W_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.query_res_norm = nn.LayerNorm(hidden_size) if self.query_residual else None

    def forward(
        self,
        h: torch.Tensor,
        messages: List[torch.Tensor],
        stance_q: torch.Tensor,
        rel_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (z [N, 3, D], alpha [N, 3, 4]).

        ``rel_mask`` is True where the relation exists for that node.
        Softmax is over the relation axis. Fully masked nodes get z = 0
        (or LN(Q) when query residual is on) and alpha = 0 (no NaN).
        """
        if len(messages) != NUM_RELATIONS:
            raise ValueError("SCRF expects 4 relation messages, got %d" % len(messages))
        n, d = h.shape
        if stance_q.shape != (n, NUM_STANCES, d):
            raise ValueError(
                "stance_q must be [N, 3, D]=[%d, %d, %d], got %s"
                % (n, NUM_STANCES, d, tuple(stance_q.shape))
            )
        if rel_mask.shape != (n, NUM_RELATIONS):
            raise ValueError(
                "rel_mask must be [N, 4]=[%d, 4], got %s" % (n, tuple(rel_mask.shape))
            )

        m = torch.stack(messages, dim=1)  # [N, 4, D]
        q = self.W_q(stance_q)  # [N, 3, D]
        h_r = h.unsqueeze(1).expand(-1, NUM_RELATIONS, -1)
        k = self.W_k(torch.cat([h_r, m, h_r * m], dim=-1))  # [N, 4, D]
        v = self.W_v(m)  # [N, 4, D]

        scores = torch.einsum("ncd,nrd->ncr", q, k) * self.scale  # [N, 3, 4]
        keep = rel_mask.unsqueeze(1)  # [N, 1, 4]
        scores = scores.masked_fill(~keep, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        alpha = alpha * keep.to(dtype=alpha.dtype)
        attn = torch.einsum("ncr,nrd->ncd", alpha, v)
        if self.query_residual:
            z = self.query_res_norm(q + attn)
        else:
            z = attn
        return z, alpha


def gather_stance_queries(
    target_knowledge: torch.Tensor,
    graph_ptr: torch.Tensor,
    n_nodes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-node Favor/Against/Neutral queries and raw target row.

    ``target_knowledge`` is [G, 4, D] with rows [raw, background, favor, against].
    Returns ``stance_q`` [N, 3, D] in (F, A, N) order and ``t_nodes`` [N, D].
    """
    if target_knowledge.dim() != 3 or target_knowledge.size(1) < 4:
        raise RuntimeError(
            "SCRF needs target_knowledge [G, 4, D]; got %s"
            % (tuple(target_knowledge.shape),)
        )
    g = target_knowledge.size(0)
    if graph_ptr.numel() != g + 1:
        raise RuntimeError(
            "graph_ptr length %d != num_graphs+1 (%d)"
            % (int(graph_ptr.numel()), g + 1)
        )
    counts = (graph_ptr[1:] - graph_ptr[:-1]).clamp_min(0)
    node_graph = torch.repeat_interleave(
        torch.arange(g, device=device), counts
    )
    if int(node_graph.numel()) != int(n_nodes):
        raise RuntimeError(
            "graph_ptr covers %d nodes, x has %d" % (int(node_graph.numel()), n_nodes)
        )
    rows = torch.tensor(STANCE_KNOWLEDGE_ROWS, device=device, dtype=torch.long)
    stance_q = target_knowledge[:, rows, :][node_graph]  # [N, 3, D]
    t_nodes = target_knowledge[:, 0, :][node_graph]
    return stance_q, t_nodes


def relation_availability_mask(
    num_nodes: int,
    device: torch.device,
    active: List[bool],
    speaker_hyperedge_index: torch.Tensor,
    dialogue_hyperedge_index: torch.Tensor,
    temporal_edge_index: torch.Tensor,
    reply_candidate_edge_index: torch.Tensor,
) -> torch.Tensor:
    """[N, 4] bool. Missing graphs (empty index or ablated channel) are False.

    A node is marked available for a channel if it is incident to at least
    one edge/hyperedge of that type. Empty graphs (MT-CSD speaker) stay False.
    """
    mask = torch.zeros(num_nodes, NUM_RELATIONS, dtype=torch.bool, device=device)
    if num_nodes == 0:
        return mask

    def mark(col: int, node_ids: torch.Tensor) -> None:
        if node_ids.numel() == 0:
            return
        idx = node_ids.to(device=device, dtype=torch.long)
        idx = idx[(idx >= 0) & (idx < num_nodes)]
        if idx.numel():
            mask[idx, col] = True

    if active[0] and speaker_hyperedge_index.size(1) > 0:
        mark(0, speaker_hyperedge_index[0])
    if active[1] and dialogue_hyperedge_index.size(1) > 0:
        mark(1, dialogue_hyperedge_index[0])
    if active[2] and temporal_edge_index.size(1) > 0:
        mark(2, torch.cat([temporal_edge_index[0], temporal_edge_index[1]], dim=0))
    if active[3] and reply_candidate_edge_index.size(1) > 0:
        mark(3, reply_candidate_edge_index[1])
    return mask


def query_pairwise_cosine(stance_q: torch.Tensor) -> torch.Tensor:
    """Cosine between the 3 stance queries. ``stance_q`` is [N, 3, D] -> [N, 3, 3]."""
    q = F.normalize(stance_q.float(), dim=-1, eps=1e-8)
    return torch.matmul(q, q.transpose(-1, -2))


def summarize_scrf_attention(
    alpha: torch.Tensor,
    query_cosine: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Collapse diagnostics over last-sentence attention ``alpha`` [N, 3, 4]."""
    if alpha.dim() != 3 or alpha.size(1) != NUM_STANCES or alpha.size(2) != NUM_RELATIONS:
        raise ValueError("alpha must be [N, 3, 4], got %s" % (tuple(alpha.shape),))
    a = alpha.detach().float()
    n = int(a.size(0))
    mean_alpha = a.mean(dim=0)
    std_alpha = a.std(dim=0, unbiased=False)
    log_r = float(NUM_RELATIONS)
    p = a.clamp_min(1e-12)
    entropy = -(p * p.log()).sum(dim=-1) / torch.log(torch.tensor(log_r, dtype=a.dtype))
    mean_ent = entropy.mean(dim=0)
    # pairwise cosine of the 3 attention distributions (collapse proxy)
    a_n = F.normalize(a, dim=-1, eps=1e-8)
    att_cos = torch.matmul(a_n, a_n.transpose(-1, -2))  # [N, 3, 3]
    pairs = ((0, 1), (0, 2), (1, 2))
    pair_names = ("favor-against", "favor-neutral", "against-neutral")
    att_pair = {
        name: float(att_cos[:, i, j].mean()) for name, (i, j) in zip(pair_names, pairs)
    }
    # L1 distance between stance attention rows
    att_l1 = {
        name: float((a[:, i] - a[:, j]).abs().sum(dim=-1).mean())
        for name, (i, j) in zip(pair_names, pairs)
    }
    out: Dict[str, Any] = {
        "n": n,
        "mean_alpha": {
            STANCE_NAMES[c]: {REL_NAMES[r]: float(mean_alpha[c, r]) for r in range(NUM_RELATIONS)}
            for c in range(NUM_STANCES)
        },
        "std_alpha": {
            STANCE_NAMES[c]: {REL_NAMES[r]: float(std_alpha[c, r]) for r in range(NUM_RELATIONS)}
            for c in range(NUM_STANCES)
        },
        "mean_entropy_norm": {STANCE_NAMES[c]: float(mean_ent[c]) for c in range(NUM_STANCES)},
        "attention_cosine": att_pair,
        "attention_l1": att_l1,
        "mean_attention_cosine_offdiag": float(
            (att_cos[:, 0, 1] + att_cos[:, 0, 2] + att_cos[:, 1, 2]).mean() / 3.0
        ),
    }
    if query_cosine is not None and query_cosine.numel():
        qc = query_cosine.detach().float()
        if qc.dim() == 2:
            qc = qc.unsqueeze(0)
        q_pair = {
            name: float(qc[:, i, j].mean()) for name, (i, j) in zip(pair_names, pairs)
        }
        out["query_cosine"] = q_pair
        out["mean_query_cosine_offdiag"] = float(
            (qc[:, 0, 1] + qc[:, 0, 2] + qc[:, 1, 2]).mean() / 3.0
        )
    return out


def collapse_verdict(stats: Dict[str, Any]) -> str:
    """Short read of whether the three stance queries collapsed."""
    att = float(stats.get("mean_attention_cosine_offdiag") or 0.0)
    qcos = stats.get("mean_query_cosine_offdiag")
    bits = []
    if att >= 0.95:
        bits.append("attention nearly identical across stance queries (cosine=%.3f)" % att)
    elif att >= 0.85:
        bits.append("attention highly similar across stance queries (cosine=%.3f)" % att)
    else:
        bits.append("attention differs across stance queries (cosine=%.3f)" % att)
    if qcos is not None:
        qcos = float(qcos)
        if qcos >= 0.90:
            bits.append("queries collapsed (cosine=%.3f)" % qcos)
        elif qcos >= 0.70:
            bits.append("queries moderately aligned (cosine=%.3f)" % qcos)
        else:
            bits.append("queries remain distinct (cosine=%.3f)" % qcos)
    return "; ".join(bits)
