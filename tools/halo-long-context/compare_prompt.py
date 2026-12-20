#!/usr/bin/env python3
"""Prompt reading before and after, from longctx.py results (Halo, 2026-12-20). Read-only.

usage: compare_prompt.py <before dir> <before label> <after dir> <after label>
  dirs: results folders of longctx-phase.sh; labels as given to it; modes off, mtp3c, dflash2.
Prints, per test (plain chat, plain code, MTP chat, DFlash2 code) and length: prompt
tokens, time to the first word and prompt reading speed (prompt tokens / time to the
first word, best run) before and after, writing speed, and whether the replies are
word-for-word the same: after vs before, and each drafted reply vs the same build's
plain reply. Exits 1 if any reply or prompt differs.
"""
import json, os, sys

bdir, before, adir, after = sys.argv[1:5]
TESTS = [("Plain chat", "off", "chat"), ("Plain code", "off", "code"), ("Chat, MTP 3 drafts (conf 0.8)", "mtp3c", "chat"), ("Code, DFlash2", "dflash2", "code")]


def load(d, label, mode, kind):
    p = os.path.join(d, f"longctx-{kind}-{label}-{mode}.json")
    if not os.path.exists(p):
        return None
    return {e["target"]: e for e in json.load(open(p))["lengths"]}


bad = 0
for name, mode, kind in TESTS:
    b, a = load(bdir, before, mode, kind), load(adir, after, mode, kind)
    pb, pa = load(bdir, before, "off", kind), load(adir, after, "off", kind)
    if b is None or a is None:
        print(f"\n{name}: missing results")
        continue
    print(f"\n### {name}\n")
    print("| Prompt tokens | First word before | First word after | Sooner by | Reading before | Reading after | Writing before | Writing after | Same words? | Same as plain? |")
    print("|---|---|---|---|---|---|---|---|---|---|")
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
        tb, ta = min(eb["ttft_s"]), min(ea["ttft_s"])
        n = eb["prompt_tokens"]
        print(
            f"| {n:,} | {tb:.1f} s | {ta:.1f} s | {tb - ta:.1f} s ({100 * (1 - ta / tb):.0f}%) | {n / tb:.0f} tok/s | {n / ta:.0f} tok/s"
            f" | {max(eb['tok_s']):.1f} | {max(ea['tok_s']):.1f} | {'yes' if same else 'NO'} | {plain} |"
        )
print(f"\ndifferences: {bad}")
sys.exit(1 if bad else 0)
