#!/usr/bin/env python3
"""Tables and word-for-word checks from longctx.py results (Halo, 2026-12-20). Read-only.

usage: compare.py <logs dir> <before label> <after label>
  labels as given to longctx-phase.sh (e.g. base, new); modes off, mtp3c, dflash2.
Prints, per test (plain chat, plain code, MTP chat, DFlash2 code) and length: prompt tokens,
time to first word and decode speed (best of the runs) before and after, and whether the
replies are identical: after vs before, and each drafted reply vs the same build's plain reply.
"""
import json, os, sys

logs, before, after = sys.argv[1], sys.argv[2], sys.argv[3]
TESTS = [("Plain chat", "off", "chat"), ("Plain code", "off", "code"), ("Chat, MTP 3 drafts (conf 0.8)", "mtp3c", "chat"), ("Code, DFlash2", "dflash2", "code")]


def load(label, mode, kind):
    p = os.path.join(logs, f"longctx-{kind}-{label}-{mode}.json")
    if not os.path.exists(p):
        return None
    return {e["target"]: e for e in json.load(open(p))["lengths"]}


bad = 0
for name, mode, kind in TESTS:
    b, a = load(before, mode, kind), load(after, mode, kind)
    pb, pa = load(before, "off", kind), load(after, "off", kind)
    if b is None or a is None:
        print(f"\n{name}: missing results")
        continue
    print(f"\n### {name}\n")
    print("| Context (prompt tokens) | First word before | First word after | tok/s before | tok/s after | Change | Same words as before? | Same as plain? |")
    print("|---|---|---|---|---|---|---|---|")
    for t in sorted(b):
        if t not in a:
            continue
        eb, ea = b[t], a[t]
        if eb["prompt_sha256"] != ea["prompt_sha256"]:
            print(f"| {t}: prompts differ! |")
            bad += 1
            continue
        same = eb["text"] == ea["text"] and eb["same_text_every_run"] and ea["same_text_every_run"]
        plain = "—"
        if mode != "off" and pb and pa and t in pb and t in pa:
            plain = "yes" if (pb[t]["text"] == eb["text"] and pa[t]["text"] == ea["text"]) else "NO"
            bad += plain == "NO"
        bad += not same
        sb, sa = max(eb["tok_s"]), max(ea["tok_s"])
        print(f"| {eb['prompt_tokens']:,} | {min(eb['ttft_s']):.1f} s | {min(ea['ttft_s']):.1f} s | {sb:.1f} | {sa:.1f} | {100 * (sa / sb - 1):+.1f}% | {'yes' if same else 'NO'} | {plain} |")
print(f"\ndifferences: {bad}")
