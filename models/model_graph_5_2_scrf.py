#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GraphCSD + Stance-Conditioned Relation Fusion (last layer only).

Layers 0 .. L-2 keep the original multiplex propagation and gated fusion.
The last layer still runs Speaker/Dialogue/Temporal/Reply message passing.
Default SCRF replaces last-layer Relation-Aware Fusion. Independent
TargetGrounding is not used; Favor/Against/Neutral priors become SCRF queries.

Variants (config flags, default off so the published SCRF run is unchanged):

  scrf_query_residual     Z = LN(Q + Attn(Q,K,V))
  scrf_keep_orig_fusion   last-layer gated fusion + residual LN, then SCRF
  scrf_learnable_queries  three shared trainable queries instead of t_c

Selected by ``fusion_mode: scrf``. ``fusion_mode: original`` is the parent
``HeterogeneousStanceTracerV5RD`` path (this class is not instantiated).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from models.model_graph_5_2_rd import HeterogeneousStanceTracerV5RD
from models.scrf import (
    NUM_RELATIONS,
    NUM_STANCES,
    StanceConditionedRelationFusion,
    gather_stance_queries,
    query_pairwise_cosine,
    relation_availability_mask,
)


class HeterogeneousStanceTracerV5SCRF(HeterogeneousStanceTracerV5RD):
    """V5RD graphs + last-layer SCRF. Original TSA unused unless a variant says so."""

    def __init__(self, config):
        super().__init__(config)
        self.use_scrf = True
        self.scrf_query_residual = bool(getattr(config, "scrf_query_residual", False))
        self.scrf_keep_orig_fusion = bool(getattr(config, "scrf_keep_orig_fusion", False))
        self.scrf_learnable_queries = bool(getattr(config, "scrf_learnable_queries", False))
        self.scrf = StanceConditionedRelationFusion(
            self.hidden_size, query_residual=self.scrf_query_residual
        )
        self.scrf_norms = nn.ModuleList(
            [nn.LayerNorm(self.hidden_size) for _ in range(NUM_STANCES)]
        )
        self.scrf_queries: Optional[nn.Parameter] = None
        if self.scrf_learnable_queries:
            self.scrf_queries = nn.Parameter(torch.empty(NUM_STANCES, self.hidden_size))
            nn.init.normal_(self.scrf_queries, mean=0.0, std=0.02)
        # [z_F, z_A, z_N, (x_sem), t] and optional fused h
        self.n_scrf_cat = 4 + (1 if self.use_qwen_skip else 0)
        if self.scrf_keep_orig_fusion:
            self.n_scrf_cat += 1
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size * self.n_scrf_cat, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, self.num_classes),
        )
        if self.use_type_heads:
            self.classifier_claim = copy.deepcopy(self.classifier)
        self.scrf_cl_in = nn.Linear(self.hidden_size * self.n_scrf_cat, self.hidden_size)
        self._scrf_alpha: Optional[torch.Tensor] = None
        self._scrf_q: Optional[torch.Tensor] = None

    def _encode(
        self,
        x: torch.Tensor,
        speaker_hyperedge_index: torch.Tensor,
        dialogue_hyperedge_index: torch.Tensor,
        temporal_edge_index: torch.Tensor,
        reply_candidate_edge_index: torch.Tensor,
        reply_edge_weight: Optional[torch.Tensor] = None,
    ):
        h = x
        self._scrf_alpha = None
        self._scrf_q = None
        m_spk = m_dlg = m_temp = m_reply = torch.zeros_like(x)
        active = [self.use_speaker, self.use_dialogue, self.use_temporal, self.use_reply]
        last_gate = None
        last_i = self.num_layers - 1
        for i in range(self.num_layers):
            if self.use_speaker and speaker_hyperedge_index.size(1) > 0:
                m_spk = self.speaker_convs[i](
                    h,
                    speaker_hyperedge_index,
                    hyperedge_attr=self._hyperedge_attr(h, speaker_hyperedge_index),
                )
            else:
                m_spk = torch.zeros_like(h)
            if self.use_dialogue and dialogue_hyperedge_index.size(1) > 0:
                m_dlg = self.dialogue_convs[i](
                    h,
                    dialogue_hyperedge_index,
                    hyperedge_attr=self._hyperedge_attr(h, dialogue_hyperedge_index),
                )
            else:
                m_dlg = torch.zeros_like(h)
            m_temp = self._temporal_message(i, h, temporal_edge_index)
            m_reply = self._reply_message(
                i, h, reply_candidate_edge_index, reply_edge_weight=reply_edge_weight
            )
            if i == last_i:
                self._scrf_messages = [m_spk, m_dlg, m_temp, m_reply]
                self._scrf_h = h
                self._scrf_rel_mask = relation_availability_mask(
                    h.size(0),
                    h.device,
                    active,
                    speaker_hyperedge_index,
                    dialogue_hyperedge_index,
                    temporal_edge_index,
                    reply_candidate_edge_index,
                )
                if self.scrf_keep_orig_fusion:
                    fused, gate = self._fuse_messages(
                        i, h, [m_spk, m_dlg, m_temp, m_reply], active
                    )
                    h = self.layer_norms[i](h + fused)
                    last_gate = gate
                break
            fused, gate = self._fuse_messages(
                i, h, [m_spk, m_dlg, m_temp, m_reply], active
            )
            h = self.layer_norms[i](h + fused)
            last_gate = gate
        return h, m_spk, m_dlg, m_temp, m_reply, last_gate

    def _apply_scrf_residual(self, z: torch.Tensor, x_sem: torch.Tensor) -> torch.Tensor:
        """Gated Qwen residual + LayerNorm on each stance-conditioned vector."""
        parts = []
        for c in range(NUM_STANCES):
            zc = z[:, c, :]
            if self.use_sem_residual:
                zc = self._apply_semantic_residual(zc, x_sem)
            zc = self.scrf_norms[c](zc)
            parts.append(zc)
        return torch.stack(parts, dim=1)

    def _stance_queries(
        self,
        target_knowledge: torch.Tensor,
        graph_ptr: torch.Tensor,
        n_nodes: int,
        device: torch.device,
    ):
        """Favor/Against/Neutral queries plus raw target row for the skip."""
        stance_q, t_nodes = gather_stance_queries(
            target_knowledge, graph_ptr, n_nodes, device
        )
        if self.scrf_learnable_queries and self.scrf_queries is not None:
            stance_q = self.scrf_queries.unsqueeze(0).expand(n_nodes, -1, -1)
        return stance_q, t_nodes

    def _decode_stance(
        self,
        h: torch.Tensor,
        x_sem: torch.Tensor,
        kwargs: Dict[str, Any],
    ):
        target_knowledge = kwargs.get("target_knowledge", None)
        graph_ptr = kwargs.get("graph_ptr", None)
        if target_knowledge is None or graph_ptr is None:
            raise RuntimeError(
                "SCRF requires target_knowledge [G,4,D] and graph_ptr; "
                "do not regenerate embeddings — pass the existing npy"
            )
        target_knowledge = self.input_proj(target_knowledge)
        stance_q, t_nodes = self._stance_queries(
            target_knowledge, graph_ptr, h.size(0), h.device
        )
        messages: List[torch.Tensor] = getattr(self, "_scrf_messages", None)
        rel_mask = getattr(self, "_scrf_rel_mask", None)
        h_key = getattr(self, "_scrf_h", h)
        if messages is None or rel_mask is None:
            messages = [torch.zeros_like(h) for _ in range(NUM_RELATIONS)]
            rel_mask = torch.zeros(
                h.size(0), NUM_RELATIONS, dtype=torch.bool, device=h.device
            )
            h_key = h
        z, alpha = self.scrf(h_key, messages, stance_q, rel_mask)
        z = self._apply_scrf_residual(z, x_sem)
        self._scrf_alpha = alpha
        self._scrf_q = stance_q

        if self.scrf_keep_orig_fusion:
            h = self._apply_semantic_residual(h, x_sem)
        parts = []
        if self.scrf_keep_orig_fusion:
            parts.append(h)
        parts.extend([z[:, 0], z[:, 1], z[:, 2]])
        if self.use_qwen_skip:
            parts.append(x_sem)
        parts.append(t_nodes)
        feat = torch.cat(parts, dim=-1)
        logits = self._predict_logits(feat, kwargs.get("target_type_ids"))
        logits = self._add_target_class_bias(logits, kwargs)
        h_cl = self.scrf_cl_in(feat)
        return logits, h_cl, z.mean(dim=1), alpha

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
        alpha = self._scrf_alpha
        q = self._scrf_q
        output["scrf_alpha"] = alpha.detach() if torch.is_tensor(alpha) else alpha
        output["scrf_q"] = q.detach() if torch.is_tensor(q) else q
        output["scrf_q_cosine"] = (
            query_pairwise_cosine(q).detach() if torch.is_tensor(q) else None
        )
        if not return_dict:
            return output["logits"]
        return output
