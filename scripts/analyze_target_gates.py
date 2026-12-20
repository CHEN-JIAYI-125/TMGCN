#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize dumped TCMGC per-graph gate stats.

    python3.9 scripts/analyze_target_gates.py result/TCMGCexp_full/*/pred/final_test_tcmgc_gate_stats.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


REL = ("speaker", "dialogue", "temporal", "reply")


def _load(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "graphs" in data:
        return data["graphs"]
    if not isinstance(data, list):
        raise ValueError("%s is not a list of graph gate stats" % path)
    return data


def _merge(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    acc: Dict[str, Dict[str, float]] = {}
    for rel in REL:
        wsum = nsum = 0.0
        mins, maxs = [], []
        lt = gt = 0.0
        for row in rows:
            block = row.get(rel) or {}
            n = float(block.get("n") or 0)
            if n <= 0:
                continue
            wsum += float(block.get("mean") or 0.0) * n
            nsum += n
            mins.append(float(block.get("min") or 0.0))
            maxs.append(float(block.get("max") or 0.0))
            lt += float(block.get("frac_lt_0.1") or 0.0) * n
            gt += float(block.get("frac_gt_0.9") or 0.0) * n
        acc[rel] = {
            "n": int(nsum),
            "mean": (wsum / nsum) if nsum else 0.0,
            "min": min(mins) if mins else 0.0,
            "max": max(maxs) if maxs else 0.0,
            "frac_lt_0.1": (lt / nsum) if nsum else 0.0,
            "frac_gt_0.9": (gt / nsum) if nsum else 0.0,
        }
    return {"n_graphs": len(rows), "relations": acc}


def main() -> None:
    parser = argparse.ArgumentParser(description="TCMGC gate dump summary")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    for raw in args.paths:
        path = Path(raw)
        rows = _load(path)
        stats = _merge(rows)
        stats["file"] = str(path)
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        out = path.with_name(path.stem + "_summary.json")
        out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", out)


if __name__ == "__main__":
    main()
