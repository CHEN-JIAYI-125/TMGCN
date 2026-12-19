#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3-Max zero-shot last-sentence stance on the same ZS-CSD test JSON.

Official CSD unit: one test conversation → predict the LAST utterance's
stance toward `target`. Gold is `label` if >=0 else `all_labels[-1]`.
Gold Favor/Against/Neutral never appear in the prompt.

    export DASHSCOPE_API_KEY=...
    python3.9 baselines/qwen3_max_direct.py --dry-run
    python3.9 baselines/qwen3_max_direct.py \\
        --test /home/chenjiayi/data/csd/raw_with_all_labels_v3/raw_with_global_ids/test_data.json \\
        --out results/qwen3_max_direct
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
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.llm_embedding.conversation_text import last_sentence_label, speaker_name
from baselines.llm_embedding.metrics import scoped_metrics

LABEL_NAMES = {0: "favor", 1: "against", 2: "neutral"}
NAME_TO_ID = {
    "favor": 0,
    "against": 1,
    "neutral": 2,
    "support": 0,
    "oppose": 1,
    "none": 2,
    "支持": 0,
    "赞成": 0,
    "反对": 1,
    "中立": 2,
    "无关": 2,
    "0": 0,
    "1": 1,
    "2": 2,
}

SYSTEM_PROMPT = """你是零样本对话立场检测器。任务：根据整段对话，判断【当前发言】的说话人对【立场对象】持什么态度。

标签（三选一）：
- favor：支持、赞成、认同该立场对象
- against：反对、否定、批评该立场对象
- neutral：中立、无明确态度、询问、跑题、或无法判断

规则：
1. 只判断【当前发言】这一句，不要给整段对话打一个总标签。
2. 必须结合上文、说话人身份和发言顺序；当前句没点名对象时，根据语境推断该说话人此刻的态度。
3. 不要使用任何未在对话中出现的外部新闻或立场。
4. 不要解释，不要输出分析过程。
5. 只输出一行 JSON：{"stance":"favor"} 或 {"stance":"against"} 或 {"stance":"neutral"}"""

USER_TEMPLATE = """立场对象：
{target}

对话（按时间顺序；标了 [当前发言] 的那一句是要预测的句子）：
{conversation}

当前发言：
{final}

请判断【当前发言】对【立场对象】的立场。只输出 JSON。"""


def format_turns(record: Dict[str, Any]) -> str:
    sentences = [str(s).strip() for s in (record.get("sentences") or [])]
    speakers = list(record.get("speakers") or [])
    n = len(sentences)
    lines = []
    for i, sent in enumerate(sentences):
        spk = speaker_name(speakers[i] if i < len(speakers) else None)
        mark = " [当前发言]" if i == n - 1 else ""
        lines.append("[%d] %s%s: %s" % (i + 1, spk, mark, sent))
    return "\n".join(lines)


def build_user_prompt(record: Dict[str, Any]) -> str:
    sentences = [str(s).strip() for s in (record.get("sentences") or [])]
    target = str(record.get("target") or "").strip() or "(none)"
    return USER_TEMPLATE.format(
        target=target,
        conversation=format_turns(record),
        final=sentences[-1] if sentences else "",
    )


def parse_stance(text: str) -> Optional[int]:
    raw = (text or "").strip()
    if not raw:
        return None
    blob = raw
    if "<think>" in blob.lower() or "<think>" in blob:
        close = blob.find("</think>")
        if close >= 0:
            blob = blob[close + len("</think>") :]
        else:
            blob = blob.split(">", 1)[-1]
        blob = blob.strip()
        raw = blob or raw
    if "```" in blob:
        blob = blob.replace("```json", "```")
        parts = blob.split("```")
        if len(parts) >= 2:
            blob = parts[1]
    start, end = blob.find("{"), blob.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(blob[start : end + 1])
            key = str(obj.get("stance") or obj.get("label") or obj.get("预测") or "").strip().lower()
            if key in NAME_TO_ID:
                return NAME_TO_ID[key]
        except json.JSONDecodeError:
            pass
    compact = raw.strip().strip('"').strip("'").lower()
    if compact in NAME_TO_ID:
        return NAME_TO_ID[compact]
    lowered = raw.lower()
    for name, idx in NAME_TO_ID.items():
        if not name or name.isdigit():
            continue
        if name in lowered:
            return idx
    return None


def _http_json(url: str, api_key: str, payload: Dict[str, Any], timeout: int = 120) -> Dict[str, Any]:
    import http.client
    import ssl
    from urllib.parse import urlparse

    parsed = urlparse(url)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    headers = {
        "Authorization": "Bearer %s" % api_key,
        "Content-Type": "application/json; charset=utf-8",
        "Content-Length": str(len(body)),
        "Host": parsed.netloc,
        "Accept": "application/json",
    }
    for k, v in headers.items():
        k.encode("ascii")
        v.encode("ascii")
    ctx = ssl.create_default_context()
    conn = http.client.HTTPSConnection(parsed.netloc, timeout=timeout, context=ctx)
    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        status = int(resp.status)
    finally:
        conn.close()
    if status >= 400:
        raise RuntimeError("HTTP %s %s: %s" % (status, url, raw[:800]))
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError("non-json from %s: %s" % (url, raw[:500]))
    err = body.get("error")
    if err:
        raise RuntimeError("api error: %s" % json.dumps(err, ensure_ascii=False)[:800])
    code = body.get("code")
    if code and str(code) not in ("", "200", "Success", "None"):
        raise RuntimeError("dashscope code=%s message=%s" % (code, body.get("message")))
    return body


def extract_text(body: Dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        for key in ("content", "reasoning_content"):
            val = msg.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, list):
                bits = []
                for part in val:
                    if isinstance(part, dict) and part.get("text"):
                        bits.append(str(part["text"]))
                    elif isinstance(part, str):
                        bits.append(part)
                if bits:
                    return "\n".join(bits).strip()
    output = body.get("output") or {}
    if str(output.get("text") or "").strip():
        return str(output["text"]).strip()
    nchoices = output.get("choices") or []
    if nchoices:
        msg = nchoices[0].get("message") or {}
        for key in ("content", "reasoning_content"):
            if str(msg.get(key) or "").strip():
                return str(msg[key]).strip()
    return ""


def call_qwen(api_key: str, base_url: str, model: str, user: str, temperature: float) -> str:
    """One compatible-mode call. Thinking off. Stdlib only."""
    body = _http_json(
        base_url.rstrip("/") + "/chat/completions",
        api_key,
        {
            "model": model,
            "temperature": float(temperature),
            "max_tokens": 64,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "enable_thinking": False,
        },
    )
    text = extract_text(body)
    if not text:
        raise RuntimeError("empty content: %s" % json.dumps(body, ensure_ascii=False)[:800])
    return text


def load_test(path: Path) -> List[Dict[str, Any]]:
    recs = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for rec in recs:
        sents = rec.get("sentences") or []
        if not sents:
            continue
        gold = last_sentence_label(rec)
        if gold < 0:
            continue
        out.append(rec)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--test",
        default="/home/chenjiayi/data/csd/raw_with_all_labels_v3/raw_with_global_ids/test_data.json",
    )
    p.add_argument("--out", default="results/qwen3_max_direct")
    p.add_argument("--model", default="qwen3.8-max")
    p.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    p.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--workers", type=int, default=8, help="parallel HTTP calls")
    p.add_argument("--limit", type=int, default=0, help="0 = all test docs")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--redo-invalid", action="store_true")
    args = p.parse_args()

    recs = load_test(Path(args.test))
    if args.limit > 0:
        recs = recs[: int(args.limit)]
    print(
        "test docs=%d model=%s workers=%d"
        % (len(recs), args.model, max(1, int(args.workers))),
        flush=True,
    )
    if not recs:
        raise SystemExit("no scored test conversations")

    if args.dry_run:
        rec = recs[0]
        print("----- SYSTEM -----", flush=True)
        print(SYSTEM_PROMPT, flush=True)
        print("----- USER -----", flush=True)
        print(build_user_prompt(rec), flush=True)
        print("----- GOLD (not in prompt) -----", flush=True)
        print(LABEL_NAMES[last_sentence_label(rec)], flush=True)
        return

    key = os.environ.get(args.api_key_env, "").strip().strip("'").strip('"')
    try:
        key.encode("ascii")
    except UnicodeEncodeError:
        raise SystemExit(
            "%s contains non-ASCII (Chinese placeholder). "
            "Copy the real sk- key from https://bailian.console.aliyun.com/"
            % args.api_key_env
        )
    if (not key) or (not key.startswith("sk-")) or ("把这里" in key) or (key in ("你的key", "your_key", "YOUR_KEY")):
        raise SystemExit(
            "set a real DashScope key: export %s='sk-....'" % args.api_key_env
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = set()
    kept_rows: List[Dict[str, Any]] = []
    if args.resume and pred_path.is_file():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pred = int(row.get("pred", -1))
                if args.redo_invalid and pred < 0:
                    continue
                kept_rows.append(row)
                done.add(int(row["doc_id"]))
        pred_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows),
            encoding="utf-8",
        )
        print("resume skip=%d redo_invalid=%s" % (len(done), args.redo_invalid), flush=True)

    pending = []
    for rec in recs:
        doc_id = int(rec.get("id", rec.get("doc_id", -1)))
        if doc_id in done:
            continue
        pending.append(rec)
    print("pending=%d" % len(pending), flush=True)

    def predict_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        doc_id = int(rec.get("id", rec.get("doc_id", -1)))
        gold = last_sentence_label(rec)
        user = build_user_prompt(rec)
        text = ""
        pred = None
        err = ""
        for attempt in range(max(1, args.retries)):
            try:
                text = call_qwen(key, args.base_url, args.model, user, args.temperature)
                pred = parse_stance(text)
                if pred is not None:
                    break
                err = "unparsed"
            except Exception as e:
                err = str(e)
                if "429" in err or "Throttling" in err:
                    time.sleep(min(2.0 * (attempt + 1), 12.0))
                else:
                    time.sleep(min(1.0 * (attempt + 1), 6.0))
            if args.sleep > 0:
                time.sleep(args.sleep)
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
            "raw": text[:800],
            "error": err if pred < 0 else "",
        }

    lock = threading.Lock()
    n_done = 0
    n_total = len(pending)
    t0 = time.time()
    workers = max(1, int(args.workers))
    with pred_path.open("a", encoding="utf-8") as fout:
        def handle(row: Dict[str, Any]) -> None:
            nonlocal n_done
            with lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                n_done += 1
                if row["pred"] < 0:
                    print(
                        "INVALID doc=%s err=%s raw=%r"
                        % (row["doc_id"], (row["error"] or "unparsed")[:400], (row["raw"] or "")[:200]),
                        flush=True,
                    )
                if n_done % 50 == 0 or n_done == n_total:
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = n_done / elapsed
                    eta_min = (n_total - n_done) / max(rate, 1e-6) / 60.0
                    print(
                        "done %d/%d last_doc=%s pred=%s rate=%.2f/s eta=%.1fmin"
                        % (n_done, n_total, row["doc_id"], row["pred_name"], rate, eta_min),
                        flush=True,
                    )

        if workers == 1 or n_total <= 1:
            for rec in pending:
                handle(predict_one(rec))
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(predict_one, rec) for rec in pending]
                for fut in as_completed(futs):
                    handle(fut.result())

    rows = []
    latest: Dict[int, Dict[str, Any]] = {}
    if pred_path.is_file():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                latest[int(row["doc_id"])] = row
        rows = list(latest.values())

    scored = [r for r in rows if int(r["gold"]) >= 0]
    y_true = [int(r["gold"]) for r in scored]
    # Unparsed output is always wrong (do not dump into Neutral).
    y_pred = []
    for r in scored:
        pred = int(r["pred"])
        gold = int(r["gold"])
        y_pred.append(pred if pred >= 0 else (gold + 1) % 3)
    types = [str(r.get("target_type") or "") for r in scored]
    n_invalid = sum(1 for r in scored if int(r["pred"]) < 0)
    metrics = scoped_metrics(y_true, y_pred, types, num_classes=3)
    metrics["n_invalid"] = n_invalid
    metrics["n"] = len(scored)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    proto = {
        "model": args.model,
        "sample": "each test JSON conversation; predict last utterance only",
        "gold": "record.label if >=0 else all_labels[-1]; never in prompt",
        "temperature": args.temperature,
        "enable_thinking": False,
        "system_prompt": SYSTEM_PROMPT,
        "user_template": USER_TEMPLATE,
    }
    (out_dir / "protocol.json").write_text(
        json.dumps(proto, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def pct(x: float) -> str:
        return "%.2f" % (100.0 * float(x))

    print("", flush=True)
    print(
        "Qwen3-Max direct | mixed Macro F1: %s | Favor: %s | Against: %s | Neutral: %s | n=%d invalid=%d"
        % (
            pct(metrics["mixed_f1_macro"]),
            pct(metrics["mixed_f1_favor"]),
            pct(metrics["mixed_f1_against"]),
            pct(metrics["mixed_f1_neutral"]),
            int(metrics["mixed_num"]),
            n_invalid,
        ),
        flush=True,
    )
    print(
        "claim(c) Macro F1: %s | noun(n) Macro F1: %s"
        % (pct(metrics["c_f1_macro"]), pct(metrics["n_f1_macro"])),
        flush=True,
    )


if __name__ == "__main__":
    main()
