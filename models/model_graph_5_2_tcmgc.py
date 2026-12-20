#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""wo_tsa GraphCSD + Target-Conditioned Multiplex Graph Construction.

Inherits HeterogeneousStanceTracerV5RD. ``use_target_graph=false`` restores
the parent (wo_tsa) path. Target knowledge scores connection strength only;
the classifier stays [h, x_sem]. No TSA / SCRF / Query Residual.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set

import torch

from models.model_graph_5_2_rd import (
    HeterogeneousStanceTracerV5RD,
    _weighted_rgcn_mean,
)
from models.target_conditioned_graph import (
    REL_DIALOGUE,
    REL_REPLY,
    REL_SPEAKER,
    REL_TEMPORAL,
    TargetConditionedScorer,
    TargetKnowledgeEncoder,
    expand_graph_tensor,
    gate_summary,
    hyperedge_mean,
    hypergraph_conv_with_incidence,
    incidence_inputs,
    pairwise_edge_inputs,
)

_MODE_RELS = {
    "full": {REL_SPEAKER, REL_DIALOGUE, REL_TEMPORAL, REL_REPLY},
    "all": {REL_SPEAKER, REL_DIALOGUE, REL_TEMPORAL, REL_REPLY},
    "hyper": {REL_SPEAKER, REL_DIALOGUE},
    "edges": {REL_TEMPORAL, REL_REPLY},
    "temporal": {REL_TEMPORAL},
    "reply": {REL_REPLY},
    "speaker": {REL_SPEAKER},
    "dialogue": {REL_DIALOGUE},
}


class HeterogeneousStanceTracerV5TCMGC(HeterogeneousStanceTracerV5RD):
    """V5RD graphs + per-layer target-conditioned connection gates."""

    def __init__(self, config):
        super().__init__(config)
        self.use_target_graph = bool(getattr(config, "use_target_graph", False))
        self.target_graph_mode = str(
            getattr(config, "target_graph_mode", "full") or "full"
        ).lower().strip()
        self.target_graph_hidden = int(getattr(config, "target_graph_hidden", 128) or 128)
        self.target_graph_relation_dim = int(
            getattr(config, "target_graph_relation_dim", 16) or 16
        )
        self.target_graph_dropout = float(getattr(config, "target_graph_dropout", 0.1) or 0.0)
        self.target_graph_gate_bias = float(getattr(config, "target_graph_gate_bias", 2.0))
        self.target_graph_shared_scorer = bool(
            getattr(config, "target_graph_shared_scorer", True)
        )
        self.target_graph_share_layers = bool(
            getattr(config, "target_graph_share_layers", True)
        )
        self.target_graph_hyper_mode = str(
            getattr(config, "target_graph_hyper_mode", "source") or "source"
        ).lower().strip()
        self.target_graph_knowledge = str(
            getattr(config, "target_graph_knowledge", "full") or "full"
        ).lower().strip()
        self.target_graph_force_ones = bool(getattr(config, "target_graph_force_ones", False))
        self.target_graph_force_zeros = bool(getattr(config, "target_graph_force_zeros", False))
        self.dump_target_gates = bool(getattr(config, "dump_target_gates", True))
        rels = set(_MODE_RELS.get(self.target_graph_mode, set()))
        if not bool(getattr(config, "target_graph_speaker", True)):
            rels.discard(REL_SPEAKER)
        if not bool(getattr(config, "target_graph_dialogue", True)):
            rels.discard(REL_DIALOGUE)
        if not bool(getattr(config, "target_graph_temporal", True)):
            rels.discard(REL_TEMPORAL)
        if not bool(getattr(config, "target_graph_reply", True)):
            rels.discard(REL_REPLY)
        self._gated_rels: Set[int] = rels
        if self.target_graph_mode in ("off", "none", "false"):
            self.use_target_graph = False
            self._gated_rels = set()

        self.tg_encoder: Optional[TargetKnowledgeEncoder] = None
        self.tg_scorer: Optional[TargetConditionedScorer] = None
        if self.use_target_graph:
            self.tg_encoder = TargetKnowledgeEncoder(
                hidden_size=self.hidden_size,
                bottleneck=self.target_graph_hidden,
                knowledge_mode=self.target_graph_knowledge,
            )
            self.tg_scorer = TargetConditionedScorer(
                hidden_size=self.hidden_size,
                bottleneck=self.target_graph_hidden,
                relation_dim=self.target_graph_relation_dim,
                dropout=self.target_graph_dropout,
                gate_bias=self.target_graph_gate_bias,
                shared=self.target_graph_shared_scorer,
            )

        self._tg_t_nodes: Optional[torch.Tensor] = None
        self._tg_node_graph: Optional[torch.Tensor] = None
        self._tcmgc_gate_stats: Optional[Dict[str, Any]] = None
        self._tcmgc_last_gates: Dict[str, Optional[torch.Tensor]] = {}

    def _active_gate(self, rel_id: int) -> bool:
        return bool(self.use_target_graph) and rel_id in self._gated_rels

    def _forced_gate(self, n: int, like: torch.Tensor) -> Optional[torch.Tensor]:
        if n <= 0:
            return like.new_zeros((0,))
        if self.target_graph_force_zeros:
            return like.new_zeros((n,))
        if self.target_graph_force_ones:
            return like.new_ones((n,))
        return None

    def _score(
        self,
        h_i: torch.Tensor,
        h_j: torch.Tensor,
        t: torch.Tensor,
        rel_id: int,
    ) -> torch.Tensor:
        forced = self._forced_gate(h_i.size(0), h_i)
        if forced is not None:
            return forced
        if h_i.size(0) == 0:
            return h_i.new_zeros((0,))
        if self.tg_scorer is None:
            return h_i.new_ones((h_i.size(0),))
        return self.tg_scorer(h_i, h_j, t, rel_id)

    def _prepare_target_nodes(
        self,
        n_nodes: int,
        device: torch.device,
        kwargs: Dict[str, Any],
    ) -> Optional[torch.Tensor]:
        if not self.use_target_graph or self.tg_encoder is None:
            self._tg_t_nodes = None
            self._tg_node_graph = None
            return None
        knowledge = kwargs.get("target_knowledge", None)
        graph_ptr = kwargs.get("graph_ptr", None)
        if knowledge is None or graph_ptr is None:
            raise RuntimeError(
                "TCMGC requires target_knowledge [G,4,D] and graph_ptr; "
                "reuse the existing npy, do not regenerate embeddings"
            )
        knowledge = self.input_proj(knowledge.to(device=device))
        t_graph = self.tg_encoder(knowledge)
        t_nodes, node_graph = expand_graph_tensor(t_graph, graph_ptr.to(device), n_nodes)
        self._tg_t_nodes = t_nodes
        self._tg_node_graph = node_graph
        return t_nodes

    def _assert_no_cross_target(self, edge_index: torch.Tensor, name: str) -> None:
        node_graph = self._tg_node_graph
        if node_graph is None or edge_index is None or edge_index.numel() == 0:
            return
        src, dst = edge_index[0].long(), edge_index[1].long()
        if not torch.equal(node_graph[src], node_graph[dst]):
            raise RuntimeError("cross-target %s edges in a TCMGC batch" % name)

    def _temporal_message(
        self,
        i: int,
        h: torch.Tensor,
        temporal_edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.use_temporal or temporal_edge_index.size(1) == 0:
            return torch.zeros_like(h)
        if edge_weight is None:
            return super()._temporal_message(i, h, temporal_edge_index)
        conv = self.graph_convs[i]
        weight = edge_weight.to(device=h.device, dtype=h.dtype).reshape(-1)
        if weight.numel() != temporal_edge_index.size(1):
            raise RuntimeError(
                "temporal edge_weight length (%d) != edges (%d)"
                % (int(weight.numel()), int(temporal_edge_index.size(1)))
            )
        return _weighted_rgcn_mean(conv, h, temporal_edge_index, weight)

    def _encode(
        self,
        x: torch.Tensor,
        speaker_hyperedge_index: torch.Tensor,
        dialogue_hyperedge_index: torch.Tensor,
        temporal_edge_index: torch.Tensor,
        reply_candidate_edge_index: torch.Tensor,
        reply_edge_weight: Optional[torch.Tensor] = None,
    ):
        if not self.use_target_graph or self._tg_t_nodes is None:
            return super()._encode(
                x,
                speaker_hyperedge_index,
                dialogue_hyperedge_index,
                temporal_edge_index,
                reply_candidate_edge_index,
                reply_edge_weight=reply_edge_weight,
            )
        # g=1 must restore the original operators (same weights, eval).
        if self.target_graph_force_ones and not self.target_graph_force_zeros:
            return super()._encode(
                x,
                speaker_hyperedge_index,
                dialogue_hyperedge_index,
                temporal_edge_index,
                reply_candidate_edge_index,
                reply_edge_weight=reply_edge_weight,
            )

        h = x
        t_nodes = self._tg_t_nodes
        self._assert_no_cross_target(temporal_edge_index, "temporal")
        self._assert_no_cross_target(reply_candidate_edge_index, "reply")
        m_spk = m_dlg = m_temp = m_reply = torch.zeros_like(x)
        active = [self.use_speaker, self.use_dialogue, self.use_temporal, self.use_reply]
        last_gate = None
        last_i = self.num_layers - 1
        last_gates: Dict[str, Optional[torch.Tensor]] = {}
        last_reply_p = reply_edge_weight
        last_reply_w = None

        for i in range(self.num_layers):
            g_spk = g_dlg = g_temp = g_reply = None

            if self.use_speaker and speaker_hyperedge_index.size(1) > 0:
                if self._active_gate(REL_SPEAKER):
                    h_e = hyperedge_mean(h, speaker_hyperedge_index)
                    hi, he, tt = incidence_inputs(
                        h, speaker_hyperedge_index, t_nodes, h_e
                    )
                    g_spk = self._score(hi, he, tt, REL_SPEAKER)
                    attr = self._hyperedge_attr(h, speaker_hyperedge_index)
                    m_spk = hypergraph_conv_with_incidence(
                        self.speaker_convs[i],
                        h,
                        speaker_hyperedge_index,
                        hyperedge_attr=attr,
                        incidence_weight=g_spk,
                        hyper_mode=self.target_graph_hyper_mode,
                    )
                else:
                    m_spk = self.speaker_convs[i](
                        h,
                        speaker_hyperedge_index,
                        hyperedge_attr=self._hyperedge_attr(h, speaker_hyperedge_index),
                    )
            else:
                m_spk = torch.zeros_like(h)

            if self.use_dialogue and dialogue_hyperedge_index.size(1) > 0:
                if self._active_gate(REL_DIALOGUE):
                    h_e = hyperedge_mean(h, dialogue_hyperedge_index)
                    hi, he, tt = incidence_inputs(
                        h, dialogue_hyperedge_index, t_nodes, h_e
                    )
                    g_dlg = self._score(hi, he, tt, REL_DIALOGUE)
                    attr = self._hyperedge_attr(h, dialogue_hyperedge_index)
                    m_dlg = hypergraph_conv_with_incidence(
                        self.dialogue_convs[i],
                        h,
                        dialogue_hyperedge_index,
                        hyperedge_attr=attr,
                        incidence_weight=g_dlg,
                        hyper_mode=self.target_graph_hyper_mode,
                    )
                else:
                    m_dlg = self.dialogue_convs[i](
                        h,
                        dialogue_hyperedge_index,
                        hyperedge_attr=self._hyperedge_attr(h, dialogue_hyperedge_index),
                    )
            else:
                m_dlg = torch.zeros_like(h)

            if self._active_gate(REL_TEMPORAL) and temporal_edge_index.size(1) > 0:
                hi, hj, tt = pairwise_edge_inputs(h, temporal_edge_index, t_nodes)
                g_temp = self._score(hi, hj, tt, REL_TEMPORAL)
                m_temp = self._temporal_message(
                    i, h, temporal_edge_index, edge_weight=g_temp
                )
            else:
                m_temp = super()._temporal_message(i, h, temporal_edge_index)

            if self._active_gate(REL_REPLY) and reply_candidate_edge_index.size(1) > 0:
                hi, hj, tt = pairwise_edge_inputs(
                    h, reply_candidate_edge_index, t_nodes
                )
                g_reply = self._score(hi, hj, tt, REL_REPLY)
                if reply_edge_weight is None:
                    w_reply = g_reply
                else:
                    w_reply = (
                        reply_edge_weight.to(device=h.device, dtype=g_reply.dtype).reshape(-1)
                        * g_reply
                    )
                last_reply_w = w_reply
                m_reply = _weighted_rgcn_mean(
                    self.reply_convs[i], h, reply_candidate_edge_index, w_reply
                )
            else:
                m_reply = self._reply_message(
                    i,
                    h,
                    reply_candidate_edge_index,
                    reply_edge_weight=reply_edge_weight,
                )
                last_reply_w = reply_edge_weight

            fused, gate = self._fuse_messages(
                i, h, [m_spk, m_dlg, m_temp, m_reply], active
            )
            h = self.layer_norms[i](h + fused)
            last_gate = gate
            if i == last_i:
                last_gates = {
                    "speaker": g_spk,
                    "dialogue": g_dlg,
                    "temporal": g_temp,
                    "reply": g_reply,
                    "reply_p": last_reply_p,
                    "reply_w": last_reply_w,
                }

        self._tcmgc_last_gates = last_gates
        stats = {k: gate_summary(k, last_gates.get(k)) for k in ("speaker", "dialogue", "temporal", "reply")}
        stats["reply_p"] = gate_summary("reply_p", last_reply_p)
        stats["reply_w"] = gate_summary("reply_w", last_reply_w)
        self._tcmgc_gate_stats = stats
        return h, m_spk, m_dlg, m_temp, m_reply, last_gate

    def forward(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        speaker_hyperedge_index: Optional[torch.Tensor] = None,
        dialogue_hyperedge_index: Optional[torch.Tensor] = None,
        temporal_edge_index: Optional[torch.Tensor] = None,
        reply_candidate_edge_index: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        self._tcmgc_gate_stats = None
        self._tcmgc_last_gates = {}
        if self.use_target_graph:
            n = int(x.size(0))
            self._prepare_target_nodes(n, x.device, kwargs)
        else:
            self._tg_t_nodes = None
            self._tg_node_graph = None

        output = super().forward(
            x=x,
            y=y,
            speaker_hyperedge_index=speaker_hyperedge_index,
            dialogue_hyperedge_index=dialogue_hyperedge_index,
            temporal_edge_index=temporal_edge_index,
            reply_candidate_edge_index=reply_candidate_edge_index,
            return_dict=True,
            **kwargs,
        )
        if not isinstance(output, dict):
            return output
        stats = self._tcmgc_gate_stats
        output["tcmgc_gate_stats"] = stats
        gates = {}
        for name, g in self._tcmgc_last_gates.items():
            gates[name] = g.detach() if torch.is_tensor(g) else g
        output["tcmgc_gates"] = gates
        if not return_dict:
            return output["logits"]
        return output
