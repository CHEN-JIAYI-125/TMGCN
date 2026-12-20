#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""TCMGC unit checks. Full-model tests skip if PyG is missing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch

_ROOT = Path(__file__).resolve().parents[1]
import sys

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
        target_graph_hidden=4,
        target_graph_dropout=0.0,
        target_graph_gate_bias=2.0,
        target_graph_shared_scorer=True,
        target_graph_hyper_mode="source",
        target_graph_knowledge="full",
        target_graph_force_ones=False,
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
    scorer = TargetConditionedScorer(8, bottleneck=4, dropout=0.0, gate_bias=2.0)
    h_i = torch.randn(5, 8)
    h_j = torch.randn(5, 8)
    tt = t[:1].expand(5, -1)
    g = scorer(h_i, h_j, tt, REL_TEMPORAL)
    assert g.shape == (5,)
    assert torch.isfinite(g).all()
    assert (g > 0).all() and (g < 1).all()
    # zero last-layer weight + bias 2 => sigmoid(2) ≈ 0.8808
    assert torch.allclose(g, torch.full_like(g, torch.sigmoid(torch.tensor(2.0))), atol=1e-5)
    print("encoder/scorer init gate≈0.88 ok | mean=%.4f" % float(g.mean()))


def test_expand_ptr_and_isolation():
    t = torch.tensor([[1.0], [2.0], [3.0]])
    ptr = torch.tensor([0, 2, 2, 5])  # graph1 empty
    out, node_graph = expand_graph_tensor(t, ptr, 5)
    assert out.tolist() == [[1.0], [1.0], [3.0], [3.0], [3.0]]
    assert node_graph.tolist() == [0, 0, 2, 2, 2]
    print("graph_ptr expand / empty-graph skip ok")


def test_empty_and_single():
    scorer = TargetConditionedScorer(8, 4, dropout=0.0, gate_bias=2.0)
    empty = torch.zeros(0, 8)
    g = scorer(empty, empty, empty, REL_TEMPORAL)
    assert g.numel() == 0
    h = torch.randn(1, 8)
    he = torch.zeros(2, 0, dtype=torch.long)
    mean = hyperedge_mean(h, he)
    assert mean.shape == (0, 8)
    single = torch.tensor([[0], [0]])
    mean = hyperedge_mean(h, single)
    assert mean.shape == (1, 8)
    assert torch.allclose(mean, h)
    print("empty edges / single-member hyperedge ok")


def test_hypergraph_ones_matches_original():
    try:
        from torch_geometric.nn import HypergraphConv
    except ImportError as e:
        print("skip hypergraph ones test (no PyG): %s" % e)
        return
    torch.manual_seed(0)
    conv = HypergraphConv(8, 8, use_attention=True, heads=1, concat=False, dropout=0.0)
    conv.eval()
    x = torch.randn(4, 8)
    he = torch.tensor([[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]], dtype=torch.long)
    members, e_ids = he[0], he[1]
    num_e = 2
    deg = torch.zeros(num_e)
    deg.index_add_(0, e_ids, torch.ones_like(e_ids, dtype=torch.float))
    summ = torch.zeros(num_e, 8)
    summ.index_add_(0, e_ids, x[members])
    attr = summ / deg.clamp_min(1).unsqueeze(-1)
    y0 = conv(x, he, hyperedge_attr=attr)
    ones = torch.ones(he.size(1))
    y1 = hypergraph_conv_with_incidence(conv, x, he, attr, ones, "source")
    assert torch.allclose(y0, y1, atol=1e-5, rtol=1e-5), (y0 - y1).abs().max()
    zeros = torch.zeros(he.size(1))
    yz = hypergraph_conv_with_incidence(conv, x, he, attr, zeros, "source")
    assert not torch.allclose(y0, yz, atol=1e-4)
    print("HypergraphConv gate=1 matches original; gate=0 changes output")


def test_weighted_rgcn_structure_denom():
    try:
        from torch_geometric.nn import RGCNConv
    except ImportError as e:
        print("skip weighted RGCN test (no PyG): %s" % e)
        return
    from models.model_graph_5_2_rd import _weighted_rgcn_mean

    conv = RGCNConv(8, 8, num_relations=1, num_bases=None, root_weight=True, bias=True)
    h = torch.randn(3, 8)
    edge = torch.tensor([[0, 1], [2, 2]], dtype=torch.long)
    w = torch.tensor([0.0, 1.0])
    out = _weighted_rgcn_mean(conv, h, edge, w)
    assert torch.isfinite(out).all()
    # node 2 has two in-edges; denom is 2 even if one gate is 0
    w2 = torch.tensor([0.5, 0.5])
    out2 = _weighted_rgcn_mean(conv, h, edge, w2)
    # sum of messages for w=[0,1] vs [0.5,0.5] differ; both / 2
    assert not torch.allclose(out[2], out2[2], atol=1e-5)
    print("weighted RGCN keeps original in-degree denominator")


def _copy_shared(src, dst):
    sd_s, sd_d = src.state_dict(), dst.state_dict()
    mapped = {k: v for k, v in sd_s.items() if k in sd_d and sd_d[k].shape == v.shape}
    sd_d.update(mapped)
    dst.load_state_dict(sd_d)
    return len(mapped)


def test_model_forward_backward_and_force_ones():
    try:
        from models.model_graph_5_2_rd import HeterogeneousStanceTracerV5RD
        from models.model_graph_5_2_tcmgc import HeterogeneousStanceTracerV5TCMGC
    except ImportError as e:
        print("skip full-model tests (missing dep): %s" % e)
        return
    torch.manual_seed(0)
    batch, n0, n1, n = _batch()
    base = HeterogeneousStanceTracerV5RD(_cfg(use_target_graph=False))
    tcm = HeterogeneousStanceTracerV5TCMGC(_cfg(target_graph_force_ones=True))
    n_shared = _copy_shared(base, tcm)
    base.eval()
    tcm.eval()
    with torch.no_grad():
        out_b = base(**batch)
        out_t = tcm(**batch)
    assert torch.allclose(out_b["logits"], out_t["logits"], atol=1e-5, rtol=1e-5), (
        (out_b["logits"] - out_t["logits"]).abs().max()
    )
    print("force_ones eval logits match wo_tsa | shared_tensors=%d" % n_shared)

    live = HeterogeneousStanceTracerV5TCMGC(_cfg(target_graph_force_ones=False))
    _copy_shared(base, live)
    live.train()
    out = live(**batch)
    assert out["logits"].shape == (n, 3)
    assert torch.isfinite(out["loss"])
    gtemp = out["tcmgc_gates"].get("temporal")
    if torch.is_tensor(gtemp) and gtemp.numel():
        assert ((gtemp >= 0) & (gtemp <= 1)).all()
    out["loss"].backward()
    assert live.tg_scorer.mlp[-1].weight.grad is not None
    assert live.tg_encoder.proj.weight.grad is not None
    assert torch.isfinite(live.tg_scorer.mlp[-1].weight.grad).all()
    n_nan = sum(
        1
        for p in live.parameters()
        if p.grad is not None and not torch.isfinite(p.grad).all()
    )
    assert n_nan == 0
    # live gates (~0.88) should move logits vs force_ones / baseline
    live.eval()
    with torch.no_grad():
        out_live = live(**batch)
    assert not torch.allclose(out_b["logits"], out_live["logits"], atol=1e-4)
    print(
        "TCMGC forward/backward ok | params=%.4fM | baseline=%.4fM | loss=%.4f"
        % (
            sum(p.numel() for p in live.parameters()) / 1e6,
            sum(p.numel() for p in base.parameters()) / 1e6,
            float(out["loss"]),
        )
    )


def test_knowledge_swap_changes_gates():
    try:
        from models.model_graph_5_2_tcmgc import HeterogeneousStanceTracerV5TCMGC
    except ImportError as e:
        print("skip knowledge-swap test (missing dep): %s" % e)
        return
    torch.manual_seed(1)
    model = HeterogeneousStanceTracerV5TCMGC(_cfg())
    nn_init = torch.nn.init.normal_
    nn_init(model.tg_scorer.mlp[-1].weight, mean=0.0, std=0.05)
    model.eval()
    batch, n0, n1, n = _batch()
    with torch.no_grad():
        out0 = model(**batch)
        batch2 = dict(batch)
        k = batch["target_knowledge"].clone()
        k[1] = torch.randn_like(k[1])
        batch2["target_knowledge"] = k
        out1 = model(**batch2)
    g0 = out0["tcmgc_gates"]["temporal"]
    g1 = out1["tcmgc_gates"]["temporal"]
    # first two temporal edges are inside graph 0 (nodes 0-2); last is graph 1
    if g0 is None or g0.numel() < 3:
        print("skip knowledge-swap (no temporal gates)")
        return
    assert torch.allclose(g0[:2], g1[:2], atol=1e-5), "graph-0 gates must not mix knowledge"
    assert not torch.allclose(g0[2:], g1[2:], atol=1e-4), "graph-1 gates must follow its knowledge"
    print("knowledge swap: graph-0 gates stable, graph-1 gates change")


def test_build_model_off_is_wo_tsa():
    try:
        from main_graph import GraphConfig, build_model
        from models.model_graph_5_2_rd import HeterogeneousStanceTracerV5RD
    except ImportError as e:
        print("skip build_model routing (missing dep): %s" % e)
        return
    cfg = GraphConfig(use_target_graph=False, fusion_mode="original", use_grounding=False)
    model = build_model(cfg)
    assert type(model) is HeterogeneousStanceTracerV5RD, type(model)
    print("use_target_graph=false builds V5RD (wo_tsa path)")


def test_opp_lambda_status():
    """Report opp_y coverage. Do not change the mechanism."""
    from datasets.claim_noun import attach_opp_labels

    print(
        "opp_lambda: wo_tsa/TCMGC keep opp_lambda=0.3 and use_claim_noun_polarity=false. "
        "attach_opp_labels writes extra CE targets only on negated claim nodes whose "
        "utterance has a gold label on the related noun graph (Favor<->Against, Neutral stays). "
        "Other nodes stay ignore_index=-100."
    )
    train = Path("/home/chenjiayi/data/csd/raw_with_all_labels_v3/raw_with_global_ids/train_data.json")
    npy = Path("/mnt/data/chenjiayi/csd/qwen_stance/embeddings.npy")
    know = Path("/mnt/data/chenjiayi/csd/qwen_stance/target_knowledge.npy")
    if not (train.is_file() and npy.is_file()):
        print("opp_y counts: train data not on this machine; skipped live count")
        return
    from datasets.dataset_graph_4 import TargetGraphDataset

    ds = TargetGraphDataset(
        raw_dir=str(train),
        embedding_npy=str(npy),
        target_knowledge_npy=str(know) if know.is_file() else None,
    )
    n_nodes = n_opp = n_claim = n_neg = 0
    for g in ds.graphs:
        n_nodes += g.num_nodes
        if str(getattr(g, "target_type", "")) == "c":
            n_claim += g.num_nodes
            if int(getattr(g, "claim_negated", 0)) == 1:
                n_neg += g.num_nodes
        if g.opp_y.numel() == g.num_nodes:
            n_opp += int((g.opp_y != -100).sum())
    print(
        "opp_y live | train_graphs=%d nodes=%d claim_nodes=%d negated_claim_nodes=%d valid_opp_y=%d (%.2f%% of nodes)"
        % (
            len(ds.graphs),
            n_nodes,
            n_claim,
            n_neg,
            n_opp,
            100.0 * n_opp / max(1, n_nodes),
        )
    )


def main():
    test_encoder_and_scorer_init()
    test_expand_ptr_and_isolation()
    test_empty_and_single()
    test_hypergraph_ones_matches_original()
    test_weighted_rgcn_structure_denom()
    test_build_model_off_is_wo_tsa()
    test_model_forward_backward_and_force_ones()
    test_knowledge_swap_changes_gates()
    test_opp_lambda_status()
    print("all TCMGC checks finished")


if __name__ == "__main__":
    main()
