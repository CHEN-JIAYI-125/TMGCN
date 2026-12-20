#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Target-Conditioned Multiplex Graph Construction (TCMGC).

Target knowledge is used only to score connection strength. It does not
replace Relation-Aware Fusion, TSA, or the classifier.

Gates are independent sigmoids (not neighbor-softmax) so a node can
suppress every neighbor when none of them is target-relevant.

When every gate is 1, message passing is intended to match the original
HypergraphConv / unweighted (temporal) / p_reply-weighted (reply) path.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

REL_SPEAKER = 0
REL_DIALOGUE = 1
REL_TEMPORAL = 2
REL_REPLY = 3
NUM_RELATIONS = 4
REL_NAMES = ("speaker", "dialogue", "temporal", "reply")

KNOWLEDGE_VIEWS = {
    "full": (0, 1, 2, 3),  # raw, background, favor, against
    "raw": (0,),
    "background": (1,),
    "favor_against": (2, 3),
    "stance": (2, 3),
}


def expand_graph_tensor(
    graph_values: torch.Tensor,
    graph_ptr: torch.Tensor,
    num_nodes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Repeat per-graph rows to nodes using ``graph_ptr`` [G+1]."""
    g = graph_values.size(0)
    if graph_ptr.numel() != g + 1:
        raise RuntimeError(
            "graph_ptr length %d != num_graphs+1 (%d)"
            % (int(graph_ptr.numel()), g + 1)
        )
    counts = (graph_ptr[1:] - graph_ptr[:-1]).clamp_min(0)
    node_graph = torch.repeat_interleave(
        torch.arange(g, device=graph_values.device), counts
    )
    if int(node_graph.numel()) != int(num_nodes):
        raise RuntimeError(
            "graph_ptr covers %d nodes, x has %d"
            % (int(node_graph.numel()), int(num_nodes))
        )
    return graph_values[node_graph], node_graph


def hyperedge_mean(
    h: torch.Tensor,
    hyperedge_index: torch.Tensor,
    num_edges: Optional[int] = None,
) -> torch.Tensor:
    """Ungated mean of member node states. Empty index -> [0, D]."""
    if hyperedge_index is None or hyperedge_index.numel() == 0:
        return h.new_zeros((0, h.size(-1)))
    if num_edges is None:
        num_edges = int(hyperedge_index[1].max().item()) + 1
    members, e_ids = hyperedge_index[0], hyperedge_index[1]
    deg = h.new_zeros(num_edges)
    deg.index_add_(0, e_ids, torch.ones_like(e_ids, dtype=h.dtype))
    summ = h.new_zeros((num_edges, h.size(1)))
    summ.index_add_(0, e_ids, h[members])
    return summ / deg.clamp_min(1.0).unsqueeze(-1)


def gate_summary(name: str, gate: Optional[torch.Tensor]) -> Dict[str, float]:
    if gate is None or (torch.is_tensor(gate) and gate.numel() == 0):
        return {
            "name": name,
            "n": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "frac_lt_0.2": 0.0,
            "frac_gt_0.8": 0.0,
        }
    g = gate.detach().float().reshape(-1)
    return {
        "name": name,
        "n": int(g.numel()),
        "mean": float(g.mean()),
        "std": float(g.std(unbiased=False) if g.numel() > 1 else 0.0),
        "min": float(g.min()),
        "max": float(g.max()),
        "frac_lt_0.2": float((g < 0.2).float().mean()),
        "frac_gt_0.8": float((g > 0.8).float().mean()),
    }


class TargetKnowledgeEncoder(nn.Module):
    """t = LN(W_t concat(selected knowledge rows)). Bottleneck default 128."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 128,
        knowledge_mode: str = "full",
    ):
        super().__init__()
        mode = str(knowledge_mode or "full").lower().strip()
        if mode not in KNOWLEDGE_VIEWS:
            raise ValueError("unknown target_graph_knowledge=%r" % knowledge_mode)
        self.rows = KNOWLEDGE_VIEWS[mode]
        self.n_views = len(self.rows)
        self.proj = nn.Linear(hidden_size * self.n_views, int(bottleneck), bias=True)
        self.norm = nn.LayerNorm(int(bottleneck))

    def forward(self, knowledge: torch.Tensor) -> torch.Tensor:
        """knowledge [G, 4, H] -> t [G, bottleneck]."""
        if knowledge.dim() != 3 or knowledge.size(1) < 4:
            raise RuntimeError(
                "TCMGC needs target_knowledge [G, 4, H]; got %s"
                % (tuple(knowledge.shape),)
            )
        parts = [knowledge[:, r, :] for r in self.rows]
        return self.norm(self.proj(torch.cat(parts, dim=-1)))


class TargetConditionedScorer(nn.Module):
    """Shared sigmoid gate: Linear(6*128+16) -> GELU -> Dropout -> Linear(1).

    z_a = W_h(a), z_b = W_h(b), z_t = t (already bottleneck-d). Relation
    embedding is 16-d. No neighbor-softmax.
    """

    def __init__(
        self,
        hidden_size: int,
        bottleneck: int = 128,
        relation_dim: int = 16,
        dropout: float = 0.1,
        gate_bias: float = 2.0,
        shared: bool = True,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck = int(bottleneck)
        self.relation_dim = int(relation_dim)
        self.shared = bool(shared)
        self.W_h = nn.Linear(self.hidden_size, self.bottleneck, bias=False)
        self.rel_emb = nn.Embedding(NUM_RELATIONS, self.relation_dim)
        in_dim = self.bottleneck * 6 + self.relation_dim

        def _mlp() -> nn.Sequential:
            mlp = nn.Sequential(
                nn.Linear(in_dim, self.bottleneck),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(self.bottleneck, 1),
            )
            nn.init.zeros_(mlp[-1].weight)
            nn.init.constant_(mlp[-1].bias, float(gate_bias))
            return mlp

        if self.shared:
            self.mlp = _mlp()
            self.mlps = None
        else:
            self.mlp = None
            self.mlps = nn.ModuleList([_mlp() for _ in range(NUM_RELATIONS)])

    def _head(self, rel_id: int) -> nn.Module:
        if self.shared:
            return self.mlp
        return self.mlps[int(rel_id)]

    def forward(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        t: torch.Tensor,
        rel_id: int,
    ) -> torch.Tensor:
        """Returns gate [E] in (0, 1). Empty E -> empty tensor."""
        if h_i.numel() == 0:
            return h_i.new_zeros((0,))
        z_a = self.W_h(h_i)
        z_b = self.W_h(h_j)
        z_t = t
        e_r = self.rel_emb.weight[int(rel_id)].view(1, -1).expand(z_a.size(0), -1)
        feat = torch.cat(
            [z_a, z_b, z_t, z_a * z_t, z_b * z_t, z_a * z_b, e_r], dim=-1
        )
        logits = self._head(rel_id)(feat).squeeze(-1)
        return torch.sigmoid(logits)


def hypergraph_conv_with_incidence(
    conv: nn.Module,
    x: torch.Tensor,
    hyperedge_index: torch.Tensor,
    hyperedge_attr: Optional[torch.Tensor] = None,
    incidence_weight: Optional[torch.Tensor] = None,
    hyper_mode: str = "source",
) -> torch.Tensor:
    """Run an existing HypergraphConv, scaling node-to-hyperedge messages.

    ``hyper_mode``:
      - ``source``: gate only the node→hyperedge hop (first propagate)
      - ``both``: gate both hops (same incidence order after flip)
      - ``none``: ignore incidence_weight

    When ``incidence_weight`` is None or all ones, this is the original conv.
    Degree matrices D and B still use the unweighted incidence counts.
    """
    mode = str(hyper_mode or "source").lower().strip()
    if (
        incidence_weight is None
        or mode in ("none", "off", "")
        or hyperedge_index.numel() == 0
    ):
        kwargs = {}
        if hyperedge_attr is not None:
            kwargs["hyperedge_attr"] = hyperedge_attr
        return conv(x, hyperedge_index, **kwargs)

    weight = incidence_weight.to(device=x.device, dtype=x.dtype).reshape(-1)
    if weight.numel() != hyperedge_index.size(1):
        raise RuntimeError(
            "incidence_weight length (%d) != num incidences (%d)"
            % (int(weight.numel()), int(hyperedge_index.size(1)))
        )
    hop = {"n": 0}
    orig_message = conv.message

    def patched(*args, **kwargs):
        out = orig_message(*args, **kwargs)
        hop_i = hop["n"]
        hop["n"] = hop_i + 1
        apply = False
        if mode == "source":
            apply = hop_i == 0
        elif mode == "target":
            apply = hop_i == 1
        elif mode == "both":
            apply = True
        if apply:
            view = [weight.size(0)] + [1] * (out.dim() - 1)
            out = out * weight.view(*view)
        return out

    conv.message = patched
    try:
        kwargs = {}
        if hyperedge_attr is not None:
            kwargs["hyperedge_attr"] = hyperedge_attr
        return conv(x, hyperedge_index, **kwargs)
    finally:
        conv.message = orig_message


def pairwise_edge_inputs(
    h: torch.Tensor,
    edge_index: torch.Tensor,
    t_nodes: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Receiver i = dst, sender j = src, target of the receiving node."""
    if edge_index is None or edge_index.numel() == 0:
        empty = h.new_zeros((0, h.size(-1)))
        return empty, empty, empty
    src, dst = edge_index[0].long(), edge_index[1].long()
    return h[dst], h[src], t_nodes[dst]


def incidence_inputs(
    h: torch.Tensor,
    hyperedge_index: torch.Tensor,
    t_nodes: torch.Tensor,
    h_e: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if hyperedge_index is None or hyperedge_index.numel() == 0:
        empty = h.new_zeros((0, h.size(-1)))
        return empty, empty, empty
    nodes, e_ids = hyperedge_index[0].long(), hyperedge_index[1].long()
    return h[nodes], h_e[e_ids], t_nodes[nodes]
