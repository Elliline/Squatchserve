#!/usr/bin/env python3
"""Speed table and word-for-word checks for the drafter-pick job (Halo, 2026-12-20). Read-only.

usage: table.py <logs dir> <pick label...>
Rows: each kind of chat (speed.py) and long context (longctx.py) at ~8K and ~16K.
Columns: MTP forced, DFlash2 forced, the old pick (8111's build), each pick label; the faster
forced one; each pick against it. Also: every reply the same as MTP forced's (and long-context
replies as the prompt-switch report's).
"""
import json, os, sys

logs, picks = sys.argv[1], sys.argv[2:]
modes = ["mtp", "dflash2", "oldpick"] + picks
NAMES = {"chat": "Plain chat (short reply)", "prose": "Chat, long reply (400-word story)", "mention": "Chat that mentions code (1)",
         "mention2": "Chat that mentions code (2)", "mixed": "Explanation with a small code example", "code": "Writing real code"}
SW = os.path.expanduser("~/reports/halo-8111-prompt-switch-2026-12-20-logs")


def speed(m):
    p = os.path.join(logs, f"speed-{m}.json")
    return json.load(open(p))["kinds"] if os.path.exists(p) else {}


def longctx(m, k):
    p = os.path.join(logs, f"longctx-{k}-{m}.json")
    return {e["target"]: e for e in json.load(open(p))["lengths"]} if os.path.exists(p) else {}


rows = []
S = {m: speed(m) for m in modes}
for k in NAMES:
    rows.append((NAMES[k], {m: (S[m][k]["median_tok_s"], S[m][k]["text"]) for m in modes if k in S[m]}))
for k, nm in (("chat", "Long chat"), ("code", "Long code")):
    Ls = {m: longctx(m, k) for m in modes}
    sw = {e["target"]: e for e in json.load(open(os.path.join(SW, f"longctx-{k}-live-prompt.json")))["lengths"]}
    for t in (8000, 16000):
        r = {m: (max(Ls[m][t]["tok_s"]), Ls[m][t]["text"], min(Ls[m][t]["ttft_s"])) for m in modes if t in Ls[m]}
        rows.append((f"{nm}, ~{t // 1000}K tokens ({sw[t]['prompt_tokens']:,})", r, sw[t]["text"]))
hdr = ["Kind of chat", "MTP forced", "DFlash2 forced", "Old pick (8111)"] + [f"New pick ({p})" for p in picks] + [f"{p} vs faster forced" for p in picks]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
bad = 0
for row in rows:
    name, r = row[0], row[1]
    cells = [name]
    for m in modes:
        cells.append(f"{r[m][0]:.1f}" if m in r else "—")
    best = max(r[m][0] for m in ("mtp", "dflash2") if m in r) if all(m in r for m in ("mtp", "dflash2")) else None
    for p in picks:
        cells.append(f"{100 * (r[p][0] / best - 1):+.1f}%" if best and p in r else "—")
    print("| " + " | ".join(cells) + " |")
    ref = r.get("mtp", (None, None))[1]
    for m in modes:
        if m in r and ref is not None and r[m][1] != ref:
            print(f"  DIFFERENT TEXT: {name} {m}")
            bad += 1
    if len(row) > 2:
        for m in modes:
            if m in r and r[m][1] != row[2]:
                print(f"  DIFFERENT FROM SWITCH REPORT: {name} {m}")
                bad += 1
print("\nFirst word (s), long context:")
for row in rows:
    if len(row) > 2:
        print(row[0], {m: round(row[1][m][2], 1) for m in modes if m in row[1]})
print(f"\ndifferences: {bad}")
