#!/usr/bin/env python3
"""Compare two activation dumps (dump_layers.py vs SQUATCHSERVE_DUMP_DIR).
Usage: compare_dumps.py <reference_dump_dir> <our_dump_dir>
Prints, per tensor, the largest difference and the relative size of the
difference (|ours - ref| / |ref|), first for all rows, then the last row."""
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    d = Path(d)
    idx = json.loads((d / "dump.json").read_text())
    raw = (d / "dump.bin").read_bytes()
    out = {}
    for name, e in idx.items():
        n = e["rows"] * e["cols"]
        out[name] = np.frombuffer(raw, dtype="<f4", count=n, offset=e["offset"]).reshape(e["rows"], e["cols"])
    return out


def main():
    ref, ours = load(sys.argv[1]), load(sys.argv[2])
    print(f"{'tensor':<24} {'shape':<14} {'max|d|':>10} {'rel':>10} {'last-row rel':>13}")
    for name, r in ref.items():
        if name not in ours:
            continue
        o = ours[name]
        if o.shape != r.shape and o.size == r.size:
            r = r.reshape(o.shape)
        if o.shape != r.shape:
            if o.shape[1] == r.shape[1] and o.shape[0] < r.shape[0]:
                r = r[-o.shape[0]:]
            else:
                print(f"{name:<24} shape {r.shape} vs {o.shape}")
                continue
        d = np.abs(o.astype(np.float64) - r)
        rel = np.linalg.norm(d) / max(np.linalg.norm(r), 1e-30)
        rl = np.linalg.norm(d[-1]) / max(np.linalg.norm(r[-1]), 1e-30)
        print(f"{name:<24} {str(r.shape):<14} {d.max():>10.4g} {rel:>10.3g} {rl:>13.3g}")


if __name__ == "__main__":
    main()
