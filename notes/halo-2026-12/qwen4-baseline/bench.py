#!/usr/bin/env python3
"""Plain baseline: send each prompt to SquatchServe /api/chat (streaming,
thinking off, greedy, num_predict 300) and time it from the client side,
while sysmon.py's CSV records memory / GPU busy / temperature / power.

Usage: bench.py MODEL TOKENIZER_JSON SYSMON_CSV OUT_JSON

Output tokens are counted by re-tokenizing the reply with the model's
tokenizer.json (the `tokenizers` library: data only, no model code).
"""
import csv
import json
import sys
import time
from pathlib import Path

import httpx
from tokenizers import Tokenizer

URL = "http://127.0.0.1:8111/api/chat"
HERE = Path(__file__).resolve().parent


def run_one(model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "stream": True, "think": False,
            "options": {"num_predict": max_tokens, "temperature": 0}}
    chunks = []  # (time, text)
    t0 = time.time()
    with httpx.stream("POST", URL, json=body, timeout=None) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            if "error" in msg:
                raise RuntimeError(msg["error"])
            text = msg.get("message", {}).get("content", "")
            if text:
                chunks.append((time.time(), text))
            if msg.get("done"):
                break
    t_end = time.time()
    return t0, t_end, chunks


def window(rows, t0, t1):
    sel = [r for r in rows if t0 <= float(r["t"]) <= t1]
    def col(name):
        return [float(r[name]) for r in sel if r[name] not in ("", None)]
    def stats(vals):
        return {"avg": round(sum(vals) / len(vals), 1), "max": round(max(vals), 1)} if vals else None
    return {
        "samples": len(sel),
        "mem_used_gib": stats(col("mem_used_gib")),
        "mem_available_gib_min": round(min(col("mem_available_gib")), 1) if sel else None,
        "gtt_used_gib": stats(col("gtt_used_gib")),
        "gpu_busy_pct": stats(col("gpu_busy_pct")),
        "temp_c": stats(col("temp_c")),
        "power_w": stats(col("power_w")),
    }


def main():
    model, tok_path, csv_path, out_path = sys.argv[1:5]
    tok = Tokenizer.from_file(tok_path)
    prompts = json.loads((HERE / "prompts.json").read_text())
    results = {}
    # Warm-up (not counted): first call pays one-off GPU kernel set-up
    w0, w1, _ = run_one(model, prompts["warmup"], 16)
    results["_warmup_seconds"] = round(w1 - w0, 2)
    for name in ("maths", "code", "prose"):
        time.sleep(3)
        t0, t1, chunks = run_one(model, prompts[name], 300)
        text = "".join(c[1] for c in chunks)
        n_tok = len(tok.encode(text, add_special_tokens=False).ids)
        first, last = chunks[0][0], chunks[-1][0]
        time.sleep(1.5)  # let the sampler catch the tail
        with open(csv_path) as f:
            rows = list(csv.DictReader(f))
        results[name] = {
            "output_tokens": n_tok,
            "ttft_s": round(first - t0, 3),
            "decode_tok_per_s": round((n_tok - 1) / (last - first), 2) if last > first else None,
            "total_s": round(t1 - t0, 2),
            "overall_tok_per_s": round(n_tok / (t1 - t0), 2),
            "system": window(rows, t0, t1),
            "text": text,
        }
        print(name, {k: v for k, v in results[name].items() if k not in ("text", "system")}, flush=True)
    Path(out_path).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
