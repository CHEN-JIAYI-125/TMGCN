#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""TCMGC correctness checks. Not a training experiment."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.target_conditioned_graph import (
    REL_TEMPORAL,
    TargetConditionedScorer,
    TargetKnowledgeEncoder,
    expand_graph_tensor,
    hyperedge_mean,
    hypergraph_conv_with_incidence,
)


def _cfg(**kwargs):
    base = dict(
        input_size=16,
        hidden_size=8,
        num_layers=2,
        num_classes=3,
        hypergraph_attention=True,
        use_grounding=False,
        fusion_mode="original",
        use_target_graph=True,
        target_graph_mode="full",
        target_graph_speaker=True,
        target_graph_dialogue=True,
        target_graph_temporal=True,
        target_graph_reply=True,
        target_graph_hidden=4,
        target_graph_relation_dim=16,
        target_graph_dropout=0.0,
        target_graph_gate_bias=2.0,
        target_graph_shared_scorer=True,
        target_graph_share_layers=True,
        target_graph_hyper_mode="source",
        target_graph_knowledge="full",
        target_graph_force_ones=False,
        target_graph_force_zeros=False,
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
        opp_lambda=0.3,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


def _batch():
    n0, n1 = 3, 2
    n = n0 + n1
    return dict(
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
        opp_y=torch.full((n,), -100, dtype=torch.long),
    ), n0, n1, n


def test_encoder_and_scorer_init():
    enc = TargetKnowledgeEncoder(8, bottleneck=4, knowledge_mode="full")
    k = torch.randn(3, 4, 8)
    t = enc(k)
    assert t.shape == (3, 4)
    assert torch.isfinite(t).all()
    scorer = TargetConditionedScorer(
        8, bottleneck=4, relation_dim=16, dropout=0.0, gate_bias=2.0
    )
    assert scorer.mlp[0].in_features == 4 * 6 + 16
    h_i = torch.randn(5, 8)
    h_j = torch.randn(5, 8)
    tt = t[:1].expand(5, -1)
    g = scorer(h_i, h_j, tt, REL_TEMPORAL)
    assert g.shape == (5,)
    assert torch.isfinite(g).all()
    assert ((g > 0) & (g < 1)).all()
    expect = float(torch.sigmoid(torch.tensor(2.0)))
    assert torch.allclose(g, torch.full_like(g, expect), atol=1e-5)
    print("1-4 encoder/scorer | init gate=%.4f (expect ~0.8808) | MLP in=%d" % (
        float(g.mean()), scorer.mlp[0].in_features
    ))


def test_expand_ptr_and_isolation():
    t = torch.tensor([[1.0], [2.0], [3.0]])
    ptr = torch.tensor([0, 2, 2, 5])
    out, node_graph = expand_graph_tensor(t, ptr, 5)
    assert out.tolist() == [[1.0], [1.0], [3.0], [3.0], [3.0]]
    assert node_graph.tolist() == [0, 0, 2, 2, 2]
    print("8-9 graph_ptr / empty-graph skip ok")


def test_empty_and_single():
    scorer = TargetConditionedScorer(8, 4, relation_dim=16, dropout=0.0, gate_bias=2.0)
    empty = torch.zeros(0, 8)
    g = scorer(empty, empty, empty, REL_TEMPORAL)
    assert g.numel() == 0
    h = torch.randn(1, 8)
    assert hyperedge_mean(h, torch.zeros(2, 0, dtype=torch.long)).shape == (0, 8)
    mean = hyperedge_mean(h, torch.tensor([[0], [0]]))
    assert torch.allclose(mean, h)
    print("9 empty edges / single-member hyperedge ok")


def test_hypergraph_ones_and_zeros():
    try:
        from torch_geometric.nn import HypergraphConv
    except ImportError as e:
        print("skip 11/13 hypergraph (no PyG): %s" % e)
        return
    torch.manual_seed(0)
    conv = HypergraphConv(8, 8, use_attention=True, heads=1, concat=False, dropout=0.0)
    conv.eval()
    x = torch.randn(4, 8)
    he = torch.tensor([[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]], dtype=torch.long)
    members, e_ids = he[0], he[1]
    deg = torch.zeros(2)
    deg.index_add_(0, e_ids, torch.ones_like(e_ids, dtype=torch.float))
    summ = torch.zeros(2, 8)
    summ.index_add_(0, e_ids, x[members])
    attr = summ / deg.clamp_min(1).unsqueeze(-1)
    y0 = conv(x, he, hyperedge_attr=attr)
    ones = torch.ones(he.size(1))
    y1 = hypergraph_conv_with_incidence(conv, x, he, attr, ones, "source")
    assert torch.allclose(y0, y1, atol=1e-5, rtol=1e-5), float((y0 - y1).abs().max())
    zeros = torch.zeros(he.size(1))
    yz = hypergraph_conv_with_incidence(conv, x, he, attr, zeros, "source")
    assert not torch.allclose(y0, yz, atol=1e-4)
    print("11/13 HypergraphConv gate=1 matches original; gate=0 changes messages")


def test_weighted_rgcn_zeros_keep_root():
    try:
        from torch_geometric.nn import RGCNConv
    except ImportError as e:
        print("skip 13 weighted RGCN (no PyG): %s" % e)
        return
    from models.model_graph_5_2_rd import _rel0_linear, _root_linear, _weighted_rgcn_mean

    conv = RGCNConv(8, 8, num_relations=1, num_bases=None, root_weight=True, bias=True)
    h = torch.randn(3, 8)
    edge = torch.tensor([[0, 1], [2, 2]], dtype=torch.long)
    zeros = torch.zeros(2)
    out0 = _weighted_rgcn_mean(conv, h, edge, zeros)
    root = _root_linear(conv, h)
    bias = conv.bias if conv.bias is not None else 0
    expect = root + bias
    assert torch.allclose(out0, expect, atol=1e-5)
    ones = torch.ones(2)
    out1 = _weighted_rgcn_mean(conv, h, edge, ones)
    assert not torch.allclose(out0[2], out1[2], atol=1e-4)
    print("13 g=0 keeps RGCN root+bias; neighbor messages suppressed")


def _copy_shared(src, dst):
    sd_s, sd_d = src.state_dict(), dst.state_dict()
    mapped = {k: v for k, v in sd_s.items() if k in sd_d and sd_d[k].shape == v.shape}
    sd_d.update(mapped)
    dst.load_state_dict(sd_d)
    return len(mapped)


def test_model_forward_backward_force_ones_zeros():
    try:
        from models.model_graph_5_2_rd import HeterogeneousStanceTracerV5RD
        from models.model_graph_5_2_tcmgc import HeterogeneousStanceTracerV5TCMGC
    except ImportError as e:
        print("skip 1-7/10-11/14 full-model (missing dep): %s" % e)
        return
    torch.manual_seed(0)
    batch, n0, n1, n = _batch()
    base = HeterogeneousStanceTracerV5RD(_cfg(use_target_graph=False))
    tcm1 = HeterogeneousStanceTracerV5TCMGC(_cfg(target_graph_force_ones=True))
    n_shared = _copy_shared(base, tcm1)
    base.eval()
    tcm1.eval()
    with torch.no_grad():
        out_b = base(**batch)
        out_1 = tcm1(**batch)
    assert torch.allclose(out_b["logits"], out_1["logits"], atol=1e-5, rtol=1e-5), float(
        (out_b["logits"] - out_1["logits"]).abs().max()
    )
    print("10-11 force_ones eval logits match wo_tsa | shared=%d" % n_shared)

    live = HeterogeneousStanceTracerV5TCMGC(_cfg())
    _copy_shared(base, live)
    live.train()
    out = live(**batch)
    assert out["logits"].shape == (n, 3)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["logits"]).all()
    used = []
    for name in ("speaker", "dialogue", "temporal", "reply"):
        g = out["tcmgc_gates"].get(name)
        assert torch.is_tensor(g) and g.numel() > 0, name
        assert ((g >= 0) & (g <= 1)).all()
        used.append("%s n=%d mean=%.3f" % (name, int(g.numel()), float(g.mean())))
    print("5-7 four relation gates | %s" % " | ".join(used))
    out["loss"].backward()
    assert live.tg_encoder.proj.weight.grad is not None
    assert live.tg_scorer.mlp[-1].weight.grad is not None
    assert torch.isfinite(live.tg_encoder.proj.weight.grad).all()
    assert torch.isfinite(live.tg_scorer.mlp[-1].weight.grad).all()
    n_nan = sum(
        1
        for p in live.parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    )
    assert n_nan == 0
    n_tcm = sum(p.numel() for p in live.parameters())
    n_base = sum(p.numel() for p in base.parameters())
    print(
        "1-4/14 forward-backward ok | TCMGC=%.4fM wo_tsa=%.4fM extra=%.4fM | loss=%.4f"
        % (n_tcm / 1e6, n_base / 1e6, (n_tcm - n_base) / 1e6, float(out["loss"]))
    )

    zed = HeterogeneousStanceTracerV5TCMGC(_cfg(target_graph_force_zeros=True))
    _copy_shared(base, zed)
    zed.eval()
    with torch.no_grad():
        out_z = zed(**batch)
    assert torch.isfinite(out_z["logits"]).all()
    assert not torch.allclose(out_b["logits"], out_z["logits"], atol=1e-4)
    print("13 force_zeros logits finite and differ from wo_tsa")


def test_knowledge_swap_changes_gates():
    try:
        from models.model_graph_5_2_tcmgc import HeterogeneousStanceTracerV5TCMGC
    except ImportError as e:
        print("skip 12 knowledge-swap (missing dep): %s" % e)
        return
    torch.manual_seed(1)
    model = HeterogeneousStanceTracerV5TCMGC(_cfg())
    torch.nn.init.normal_(model.tg_scorer.mlp[-1].weight, mean=0.0, std=0.05)
    model.eval()
    batch, n0, n1, n = _batch()
    with torch.no_grad():
        out0 = model(**batch)
        batch2 = dict(batch)
        k = batch["target_knowledge"].clone()
        k[1] = torch.randn_like(k[1])
        batch2["target_knowledge"] = k
        out1 = model(**batch2)
    changed = 0
    stable = 0
    for name in ("speaker", "dialogue", "temporal", "reply"):
        g0 = out0["tcmgc_gates"].get(name)
        g1 = out1["tcmgc_gates"].get(name)
        if not torch.is_tensor(g0) or g0.numel() == 0:
            continue
        # temporal/reply last edge is graph 1
        if name in ("temporal", "reply") and g0.numel() >= 3:
            assert torch.allclose(g0[:2], g1[:2], atol=1e-5), name
            if not torch.allclose(g0[2:], g1[2:], atol=1e-4):
                changed += 1
            stable += 1
        elif name == "speaker":
            assert torch.allclose(g0, g1, atol=1e-5), "speaker is only graph 0"
        elif name == "dialogue" and g0.numel() >= 5:
            assert torch.allclose(g0[:3], g1[:3], atol=1e-5)
            if not torch.allclose(g0[3:], g1[3:], atol=1e-4):
                changed += 1
    print("12 knowledge swap | graph-0 stable, graph-1 changed on %d relation(s)" % changed)


def test_build_model_off_is_wo_tsa():
    try:
        from main_graph import GraphConfig, build_model
        from models.model_graph_5_2_rd import HeterogeneousStanceTracerV5RD
        from models.model_graph_5_2_tcmgc import HeterogeneousStanceTracerV5TCMGC
    except ImportError as e:
        print("skip 10 build_model routing (missing dep): %s" % e)
        return
    off = build_model(GraphConfig(use_target_graph=False, fusion_mode="original", use_grounding=False))
    on = build_model(GraphConfig(use_target_graph=True, fusion_mode="original", use_grounding=False))
    assert type(off) is HeterogeneousStanceTracerV5RD, type(off)
    assert type(on) is HeterogeneousStanceTracerV5TCMGC, type(on)
    print("10 use_target_graph=false -> V5RD; true -> TCMGC")


def test_opp_lambda_status():
    from datasets.claim_noun import summarize_opp_labels

    print(
        "opp_lambda=0.3 stays on; use_claim_noun_polarity=false. "
        "opp_y only on negated claims whose utterance has gold on the related noun graph. "
        "related_noun = longest noun string contained in the claim (not the claim matching itself unless names equal)."
    )
    train = Path("/home/chenjiayi/data/csd/raw_with_all_labels_v3/raw_with_global_ids/train_data.json")
    npy = Path("/mnt/data/chenjiayi/csd/qwen_stance/embeddings.npy")
    know = Path("/mnt/data/chenjiayi/csd/qwen_stance/target_knowledge.npy")
    if not (train.is_file() and npy.is_file()):
        print("opp_y live count skipped (no train data on this machine)")
        return
    from datasets.dataset_graph_4 import TargetGraphDataset

    ds = TargetGraphDataset(
        raw_dir=str(train),
        embedding_npy=str(npy),
        target_knowledge_npy=str(know) if know.is_file() else None,
    )
    stats = summarize_opp_labels(ds.graphs)
    print("opp_y live %s" % stats)


def main():
    test_encoder_and_scorer_init()
    test_expand_ptr_and_isolation()
    test_empty_and_single()
    test_hypergraph_ones_and_zeros()
    test_weighted_rgcn_zeros_keep_root()
    test_build_model_off_is_wo_tsa()
    test_model_forward_backward_force_ones_zeros()
    test_knowledge_swap_changes_gates()
    test_opp_lambda_status()
    print("all TCMGC checks finished")


if __name__ == "__main__":
    main()
