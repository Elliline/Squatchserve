#!/usr/bin/env python3
"""Is the difference between a backend and the reference just rounding noise?

Compares logits at the same steps (the reference's own tokens are fed back
in, so every run sees the same prefix) from:
  - the reference (PyTorch, bf16)            reference_logits.bin
  - a second reference with other PyTorch    (optional) <file> made by
    kernels (eager attention and experts)     make_reference.py with
                                              SQUATCHSERVE_REF_ATTN/EXPERTS=eager
  - SquatchServe backends (bf16)             <name>-logits.bin from the suite
  - SquatchServe's float64 CPU run           cpu-f64-logits.bin: no rounding at all

If a backend is as close to the reference as the reference is to itself
with other kernels, and as close to the float64 answer as the reference is,
the differences are rounding noise, not a bug.

Usage:
  noise_report.py --ref reference_logits.bin [--ref2 other_reference_logits.bin --ref2-json reference2.json]
                  --f64 cpu-f64-logits.bin  name=path [name=path ...]
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_ref(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"SQRL", f"{path}: not a reference logits file"
    p, s, v = struct.unpack("<III", raw[4:16])
    return np.frombuffer(raw, dtype="<f4", offset=16).reshape(p, s, v)


def load_ours(path, p, s, v, lengths=None):
    raw = np.frombuffer(Path(path).read_bytes(), dtype="<f4")
    if raw.size == p * s * v:
        return raw.reshape(p, s, v)
    # older suite runs saved every step: max(steps, s) rows per prompt
    out = np.zeros((p, s, v), dtype="<f4")
    rows = raw.reshape(-1, v)
    at = 0
    for i, n in enumerate(lengths):
        out[i] = rows[at:at + s]
        at += max(n, s)
    assert at == rows.shape[0], "unexpected logits file layout"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref2")
    ap.add_argument("--ref2-json")
    ap.add_argument("--f64", required=True)
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()

    meta = json.loads((HERE / "reference.json").read_text())
    ref = load_ref(a.ref)
    P, S, V = ref.shape
    runs = {"reference": ref}
    valid2 = None
    if a.ref2:
        runs["reference, other kernels"] = load_ref(a.ref2)
        # the second reference runs freely: only steps before its first different token are comparable
        r2 = json.loads(Path(a.ref2_json).read_text())
        valid2 = []
        for p1, p2 in zip(meta["prompts"], r2["prompts"]):
            k = next((i for i, (x, y) in enumerate(zip(p1["output_ids"], p2["output_ids"])) if x != y), min(len(p1["output_ids"]), len(p2["output_ids"])))
            valid2.append(k)
    for spec in a.runs:
        name, path = spec.split("=", 1)
        lens = [len(p["output_ids"]) for p in meta["prompts"]]
        runs[name] = load_ours(path, P, S, V, lens)
    f64 = load_ours(a.f64, P, S, V)

    def steps(pi):
        n = min(S, len(meta["prompts"][pi]["output_ids"]))
        return range(n)

    def measure(x, y, name_x):
        """per prompt: max |x - y| over the reference's top-64 ids, and RMS over the whole vocabulary"""
        top, rms = [], []
        for pi in range(min(x.shape[0], y.shape[0])):
            for si in steps(pi):
                if name_x == "reference, other kernels" and valid2 is not None and si >= valid2[pi]:
                    continue
                ids = meta["prompts"][pi]["steps"][si]["top_ids"]
                top.append(float(np.max(np.abs(x[pi, si, ids].astype(np.float64) - y[pi, si, ids]))))
                rms.append(float(np.sqrt(np.mean((x[pi, si].astype(np.float64) - y[pi, si]) ** 2))))
        return np.median(top), np.max(top), np.median(rms), len(top)

    print("Logit differences, first 20 steps of every prompt (teacher-forced: same prefix for every run)")
    print()
    print("| compared | steps | median of max diff (top-64) | largest max diff (top-64) | median RMS diff (all 248,320) |")
    print("|---|---|---|---|---|")
    for name, x in runs.items():
        if name != "reference":
            m = measure(x, ref, name)
            print(f"| {name} vs reference | {m[3]} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.4f} |")
    for name, x in runs.items():
        m = measure(x, f64, name)
        print(f"| {name} vs float64 | {m[3]} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:.4f} |")


if __name__ == "__main__":
    main()
