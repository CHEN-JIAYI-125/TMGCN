#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize dumped last-sentence SCRF 3x4 attention (and query cosine).

    python3.9 scripts/analyze_scrf_attention.py result/SCRFexp_scrf/*/pred/final_test_scrf_alpha.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from models.scrf import collapse_verdict, summarize_scrf_attention


def load_rows(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "rows" in data:
        return data["rows"]
    if not isinstance(data, list):
        raise ValueError("%s is not a list of last-sentence rows" % path)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="SCRF attention collapse diagnostics")
    parser.add_argument("paths", nargs="+", help="*_scrf_alpha.json from eval")
    args = parser.parse_args()
    for raw in args.paths:
        path = Path(raw)
        rows = load_rows(path)
        alphas = [r["alpha"] for r in rows if r.get("alpha")]
        if not alphas:
            print("%s: no alpha rows" % path)
            continue
        alpha_t = torch.tensor(alphas, dtype=torch.float32)
        qcos = [r["q_cosine"] for r in rows if r.get("q_cosine")]
        qcos_t = torch.tensor(qcos, dtype=torch.float32) if qcos else None
        stats = summarize_scrf_attention(alpha_t, qcos_t)
        stats["verdict"] = collapse_verdict(stats)
        stats["file"] = str(path)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        out = path.with_name(path.stem + "_stats.json")
        out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main()
