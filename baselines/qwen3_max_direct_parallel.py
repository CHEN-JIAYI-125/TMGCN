#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Background-friendly parallel runner for qwen3_max_direct.py.

    nohup python3.9 baselines/qwen3_max_direct_parallel.py \
      --model qwen3.8-max \
      --base-url https://ws-XXXX.cn-beijing.maas.aliyuncs.com/compatible-mode/v1 \
      --workers 8 --resume --redo-invalid \
      > results/qwen3_max_direct/run.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.qwen3_max_direct import (
    LABEL_NAMES,
    build_user_prompt,
    call_qwen,
    last_sentence_label,
    load_test,
    parse_stance,
)
from baselines.llm_embedding.metrics import scoped_metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--test",
        default="/home/chenjiayi/data/csd/raw_with_all_labels_v3/raw_with_global_ids/test_data.json",
    )
    p.add_argument("--out", default="results/qwen3_max_direct")
    p.add_argument("--model", default="qwen3.8-max")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--redo-invalid", action="store_true")
    args = p.parse_args()

    key = os.environ.get(args.api_key_env, "").strip().strip("'").strip('"')
    if not key or not key.isascii() or not key.startswith("sk-"):
        raise SystemExit("set ASCII %s" % args.api_key_env)

    recs = load_test(Path(args.test))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    kept = []
    done = set()
    if args.resume and pred_path.is_file():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if args.redo_invalid and int(row.get("pred", -1)) < 0:
                continue
            kept.append(row)
            done.add(int(row["doc_id"]))
        pred_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
            encoding="utf-8",
        )

    pending = [r for r in recs if int(r.get("id", r.get("doc_id", -1))) not in done]
    print(
        "model=%s workers=%d skip=%d pending=%d"
        % (args.model, args.workers, len(done), len(pending)),
        flush=True,
    )

    def predict_one(rec):
        doc_id = int(rec.get("id", rec.get("doc_id", -1)))
        gold = last_sentence_label(rec)
        user = build_user_prompt(rec)
        text, pred, err = "", None, ""
        for attempt in range(max(1, args.retries)):
            try:
                text = call_qwen(key, args.base_url, args.model, user, args.temperature)
                pred = parse_stance(text)
                if pred is not None:
                    break
                err = "unparsed"
            except Exception as e:
                err = str(e)
                time.sleep(min((2.0 if ("429" in err or "Throttling" in err) else 1.0) * (attempt + 1), 12.0))
        if pred is None:
            pred = -1
        return {
            "doc_id": doc_id,
            "target": rec.get("target"),
            "target_type": rec.get("target_type", ""),
            "gold": gold,
            "gold_name": LABEL_NAMES.get(gold, str(gold)),
            "pred": pred,
            "pred_name": LABEL_NAMES.get(pred, "invalid"),
            "raw": (text or "")[:800],
            "error": err if pred < 0 else "",
        }

    lock = threading.Lock()
    n_done = 0
    n_total = len(pending)
    t0 = time.time()
    with pred_path.open("a", encoding="utf-8") as fout:
        def handle(row):
            nonlocal n_done
            with lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                if n_done % 20 == 0 or n_done == n_total or row["pred"] < 0:
                    elapsed = max(time.time() - t0, 1e-6)
                    eta = (n_total - n_done) / max(n_done / elapsed, 1e-6) / 60.0
                    print(
                        "done %d/%d doc=%s pred=%s rate=%.2f/s eta=%.1fmin%s"
                        % (
                            n_done,
                            n_total,
                            row["doc_id"],
                            row["pred_name"],
                            n_done / elapsed,
                            eta,
                            (" ERR=" + row["error"][:160] if row["pred"] < 0 else ""),
                        ),
                        flush=True,
                    )

        workers = max(1, int(args.workers))
        if workers == 1:
            for rec in pending:
                handle(predict_one(rec))
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(predict_one, rec) for rec in pending]
                for fut in as_completed(futs):
                    handle(fut.result())

    latest = {}
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[int(row["doc_id"])] = row
    scored = list(latest.values())
    y_true = [int(r["gold"]) for r in scored]
    y_pred = [
        int(r["pred"]) if int(r["pred"]) >= 0 else (int(r["gold"]) + 1) % 3 for r in scored
    ]
    types = [str(r.get("target_type") or "") for r in scored]
    n_invalid = sum(1 for r in scored if int(r["pred"]) < 0)
    metrics = scoped_metrics(y_true, y_pred, types, num_classes=3)
    metrics["n_invalid"] = n_invalid
    metrics["n"] = len(scored)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "DONE mixed Macro F1=%.2f n=%d invalid=%d"
        % (100.0 * float(metrics["mixed_f1_macro"]), len(scored), n_invalid),
        flush=True,
    )


if __name__ == "__main__":
    main()
