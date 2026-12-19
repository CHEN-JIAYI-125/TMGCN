#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""SCRF shape / mask / softmax / backward checks. No real embeddings."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("scrf_mod", _ROOT / "models" / "scrf.py")
_scrf_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scrf_mod)
StanceConditionedRelationFusion = _scrf_mod.StanceConditionedRelationFusion
relation_availability_mask = _scrf_mod.relation_availability_mask


def _cfg(**kwargs):
    base = dict(
        input_size=16,
        hidden_size=8,
        num_layers=2,
        num_classes=3,
        hypergraph_attention=False,
        use_grounding=False,
        fusion_mode="scrf",
        reply_distillation=True,
        use_speaker=True,
        use_dialogue=True,
        use_temporal=True,
        use_reply=True,
        use_sem_struct_fusion=True,
        use_sem_residual=True,
        use_qwen_skip=True,
        use_gated_fusion=True,
        use_type_heads=True,
        cl_lambda=1.0,
        cl_mode="augment",
        dropout=0.0,
        input_dropout=0.0,
        opp_lambda=0.0,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_scrf_module_mask():
    d = 8
    n = 4
    scrf = StanceConditionedRelationFusion(d)
    h = torch.randn(n, d, requires_grad=True)
    messages = [torch.randn(n, d) for _ in range(4)]
    stance_q = torch.randn(n, 3, d)
    rel_mask = torch.zeros(n, 4, dtype=torch.bool)
    rel_mask[:, 1:] = True
    rel_mask[0, :] = False
    z, alpha = scrf(h, messages, stance_q, rel_mask)
    assert z.shape == (n, 3, d), z.shape
    assert alpha.shape == (n, 3, 4), alpha.shape
    assert torch.isfinite(z).all()
    assert (alpha[0] == 0).all()
    row_sum = alpha[1:].sum(dim=-1)
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5)
    assert (alpha[:, :, 0] == 0).all()
    z.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert scrf.W_q.weight.grad is not None
    print("SCRF module mask/softmax/grad ok")


def test_scrf_query_residual():
    torch.manual_seed(0)
    d = 8
    n = 3
    base = StanceConditionedRelationFusion(d, query_residual=False)
    res = StanceConditionedRelationFusion(d, query_residual=True)
    res.load_state_dict(base.state_dict(), strict=False)
    h = torch.randn(n, d)
    messages = [torch.randn(n, d) for _ in range(4)]
    stance_q = torch.randn(n, 3, d)
    rel_mask = torch.ones(n, 4, dtype=torch.bool)
    z0, a0 = base(h, messages, stance_q, rel_mask)
    z1, a1 = res(h, messages, stance_q, rel_mask)
    assert torch.allclose(a0, a1)
    assert not torch.allclose(z0, z1)
    q = res.W_q(stance_q)
    expect = res.query_res_norm(q + z0)
    assert torch.allclose(z1, expect, atol=1e-5)
    z1.sum().backward()
    assert res.W_q.weight.grad is not None
    print("SCRF query residual LN(Q+Attn) ok")


def test_model_forward_backward():
    try:
        from models.model_graph_5_2_scrf import HeterogeneousStanceTracerV5SCRF
    except ImportError as e:
        print("skip full-model smoke (missing dep): %s" % e)
        return
    torch.manual_seed(0)
    model = HeterogeneousStanceTracerV5SCRF(_cfg())
    n0, n1 = 3, 2
    n = n0 + n1
    speaker = torch.tensor([[0, 1, 2], [0, 0, 0]], dtype=torch.long)
    dialogue = torch.tensor(
        [[0, 1, 2, 3, 4], [0, 0, 0, 1, 1]], dtype=torch.long
    )
    temporal = torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long)
    reply = torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long)
    batch = dict(
        x=torch.randn(n, 16),
        y=torch.tensor([0, 1, 2, 0, 1]),
        speaker_hyperedge_index=speaker,
        dialogue_hyperedge_index=dialogue,
        temporal_edge_index=temporal,
        reply_candidate_edge_index=reply,
        target_knowledge=torch.randn(2, 4, 16),
        graph_ptr=torch.tensor([0, n0, n]),
        doc_final_node_index=torch.tensor([2, 4]),
        target_ids=torch.tensor([0, 0, 0, 1, 1]),
        target_type_ids=torch.tensor([0, 0, 0, 1, 1]),
    )
    model.train()
    out = model(**batch)
    assert out["logits"].shape == (n, 3)
    assert out["scrf_alpha"].shape == (n, 3, 4)
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["scrf_alpha"]).all()
    alpha = out["scrf_alpha"]
    g1 = alpha[n0:]
    assert (g1[:, :, 0] == 0).all(), "graph 1 has no speaker hyperedges"
    out["loss"].backward()
    assert model.scrf.W_k.weight.grad is not None
    assert model.classifier[0].weight.grad is not None
    assert model.scrf_cl_in.weight.grad is not None
    n_nan = sum(
        1
        for p in model.parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    )
    assert n_nan == 0
    assert model.classifier[0].in_features == 8 * 5
    assert out["scrf_q"].shape == (n, 3, 8)
    assert out["scrf_q_cosine"].shape == (n, 3, 3)
    print(
        "SCRF model forward/backward ok | params=%.4fM | loss=%.4f"
        % (sum(p.numel() for p in model.parameters()) / 1e6, float(out["loss"]))
    )


def test_scrf_variants():
    try:
        from models.model_graph_5_2_scrf import HeterogeneousStanceTracerV5SCRF
    except ImportError as e:
        print("skip variant smoke (missing dep): %s" % e)
        return
    torch.manual_seed(0)
    n0, n1 = 3, 2
    n = n0 + n1
    batch = dict(
        x=torch.randn(n, 16),
        y=torch.tensor([0, 1, 2, 0, 1]),
        speaker_hyperedge_index=torch.tensor([[0, 1, 2], [0, 0, 0]], dtype=torch.long),
        dialogue_hyperedge_index=torch.tensor(
            [[0, 1, 2, 3, 4], [0, 0, 0, 1, 1]], dtype=torch.long
        ),
        temporal_edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long),
        reply_candidate_edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long),
        target_knowledge=torch.randn(2, 4, 16),
        graph_ptr=torch.tensor([0, n0, n]),
        doc_final_node_index=torch.tensor([2, 4]),
        target_ids=torch.tensor([0, 0, 0, 1, 1]),
        target_type_ids=torch.tensor([0, 0, 0, 1, 1]),
    )
    qres = HeterogeneousStanceTracerV5SCRF(_cfg(scrf_query_residual=True))
    assert qres.scrf.query_residual and qres.classifier[0].in_features == 8 * 5
    out = qres(**batch)
    out["loss"].backward()
    assert qres.scrf.query_res_norm.weight.grad is not None

    origf = HeterogeneousStanceTracerV5SCRF(_cfg(scrf_keep_orig_fusion=True))
    assert origf.scrf_keep_orig_fusion
    assert origf.classifier[0].in_features == 8 * 6
    out = origf(**batch)
    assert out["fusion_gate"] is not None and out["fusion_gate"].shape[-1] == 4
    out["loss"].backward()

    learnq = HeterogeneousStanceTracerV5SCRF(_cfg(scrf_learnable_queries=True))
    assert learnq.scrf_queries is not None
    out = learnq(**batch)
    # shared queries: all nodes have the same 3 query vectors
    assert torch.allclose(out["scrf_q"][0], out["scrf_q"][-1])
    out["loss"].backward()
    assert learnq.scrf_queries.grad is not None
    print("SCRF qres / origfusion / learnq variant smokes ok")


def test_relation_mask_empty_speaker():
    mask = relation_availability_mask(
        5,
        torch.device("cpu"),
        [True, True, True, True],
        torch.zeros(2, 0, dtype=torch.long),
        torch.tensor([[0, 1], [0, 0]]),
        torch.tensor([[0], [1]]),
        torch.tensor([[0], [1]]),
    )
    assert mask.shape == (5, 4)
    assert not mask[:, 0].any()
    assert mask[0, 1] and mask[1, 1]
    print("empty-speaker mask ok")


def main():
    test_scrf_module_mask()
    test_scrf_query_residual()
    test_relation_mask_empty_speaker()
    test_model_forward_backward()
    test_scrf_variants()
    print("all SCRF smokes passed")


if __name__ == "__main__":
    main()
