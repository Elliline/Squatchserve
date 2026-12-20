#!/usr/bin/env python3
"""The quality test's 5 facts (quality.rs FACTS) sent to a SquatchServe server, greedy (Halo, 2026-12-20).

usage: facts.py <port> <model folder name> <out file>
Prompts from rust/tests/reference/reference.json, each with its reasoning effort, greedy,
max_tokens = max(64, 2 x the reference's output length). Pass = every needed string in the
reply (thinking text included). Never overwrites a file. Only talks to 127.0.0.1:<port>.
"""
import json, os, sys, urllib.request

FACTS = [("capital", ["Paris"]), ("maths", ["391"]), ("thinking-low", ["7", "13"]), ("long-context", ["4,217"]), ("code", ["def "])]
port, model, outf = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if os.path.exists(outf):
    sys.exit(f"{outf} exists")
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
ref = json.load(open(os.path.join(os.path.expanduser("~"), "projects/Squatchserve/rust/tests/reference/reference.json")))
by_id = {p["id"]: p for p in ref["prompts"]}
res = []
for fid, needles in FACTS:
    p = by_id[fid]
    b = {"model": model, "messages": p["messages"], "max_tokens": max(64, 2 * len(p["output_ids"])), "temperature": 0,
         "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1.0, "reasoning_effort": p["reasoning_effort"]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        m = json.loads(r.read())["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + (m.get("content") or "")
    res.append({"id": fid, "ok": all(n in text for n in needles), "text": text})
    print(fid, "ok" if res[-1]["ok"] else "FAIL", flush=True)
fd = os.open(outf, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(res, f, indent=1)
print(f"{sum(r['ok'] for r in res)}/{len(res)}")
