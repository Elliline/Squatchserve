#!/usr/bin/env python3
"""Per-request summary of a pick server log with SQUATCHSERVE_PICK_LOG=2: tokens per step and ms
per step for each drafter, and the order of drafters (runs). Read-only.
usage: trace.py <server log>"""
import re, sys
steps = []
for line in open(sys.argv[1]):
    m = re.search(r"pick step (\d+) ([MD]) (\d+) tokens ([\d.]+) ms", line)
    if m:
        steps.append((m.group(2), int(m.group(3)), float(m.group(4))))
        continue
    m = re.search(r"pick: prompt (\d+) tokens (\d+)", line)
    if m and steps:
        out = [f"prompt {m.group(1)} tokens {m.group(2)}:"]
        for d in "MD":
            s = [x for x in steps if x[0] == d]
            if s:
                out.append(f"{d} {len(s)} steps {sum(x[1] for x in s) / len(s):.2f} tok/step {sum(x[2] for x in s) / len(s):.1f} ms/step {1000 * sum(x[1] for x in s) / sum(x[2] for x in s):.0f} tok/s")
        runs, cur, n = [], None, 0
        for x in steps:
            if x[0] != cur:
                if cur:
                    runs.append(f"{cur}{n}")
                cur, n = x[0], 0
            n += 1
        runs.append(f"{cur}{n}")
        out.append("runs " + " ".join(runs))
        print(" | ".join(out))
        steps = []
