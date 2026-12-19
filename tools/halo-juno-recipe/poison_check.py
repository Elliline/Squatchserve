#!/usr/bin/env python3
"""Structural poison check of a downloaded safetensors checkpoint (stdlib only, read-only).

usage: poison_check.py <bf16 folder> <FP8 folder of the same model>
- only weights and plain text/JSON files: no pickle (.bin/.pt/.pth/.pkl), no code (.py, .so, ...)
- config.json and tokenizer configs carry no auto_map (nothing asks to run remote code)
- every safetensors header parses, its offsets tile the data exactly, the file has no trailing bytes
- every tensor is in the index, BF16/F32 as expected, with no duplicate names across shards
- every tensor matches the FP8 release: same names (FP8 scale tensors aside) and same shapes
- each tensor's bytes are exactly its shape times its dtype size; shard names are plain file names
- every JSON file's auto_map (remote code) is flagged unless the FP8 release has the same file
Values: fp8_match.py (16-bit vs FP8 release) and SquatchServe's ggufcheck (built GGUF vs FP8 release).
"""
import json, math, os, re, struct, sys

src, fp8 = sys.argv[1], sys.argv[2]
bad = []
ALLOWED = {".safetensors", ".json", ".md", ".txt", ".model", ".jinja"}
for root, dirs, files in os.walk(src):
    for d in dirs:
        if os.path.islink(os.path.join(root, d)):
            bad.append(f"linked folder: {os.path.relpath(os.path.join(root, d), src)}")
    for f in files:
        p = os.path.join(root, f)
        rel = os.path.relpath(p, src)
        if os.path.islink(p) or not os.path.isfile(p):
            bad.append(f"not a regular file: {rel}")
        ext = os.path.splitext(f)[1]
        if f == "LICENSE" or f == "PULLED.json":
            continue
        if ext not in ALLOWED:
            bad.append(f"unexpected file type: {rel}")
# Qwen's own tokenizer and processor configs name Qwen's code (auto_map); it was not downloaded and
# nothing here runs it. Flag auto_map in config.json always, elsewhere where the FP8 release differs.
for root, _, files in os.walk(src):
    for f in files:
        if not f.endswith(".json"):
            continue
        p = os.path.join(root, f)
        rel = os.path.relpath(p, src)
        if "auto_map" in open(p, errors="replace").read():
            q = os.path.join(fp8, rel)
            same = os.path.isfile(q) and open(p, "rb").read() == open(q, "rb").read()
            if rel == "config.json" or not same:
                bad.append(f"{rel} has auto_map (remote code)")

SIZES = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "F8_E4M3": 1, "I32": 4, "U8": 1}
SHARD = re.compile(r"^model-\d+-of-\d+\.safetensors$")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 << 20:
            raise ValueError("header too large")
        h = json.loads(f.read(n))
    size = os.path.getsize(path)
    h.pop("__metadata__", None)
    spans = sorted((v["data_offsets"][0], v["data_offsets"][1], k) for k, v in h.items())
    pos = 0
    for a, b, k in spans:
        if a != pos or b < a:
            raise ValueError(f"offsets do not tile at {k}")
        dt, shape = h[k]["dtype"], h[k]["shape"]
        if dt not in SIZES or b - a != math.prod(shape) * SIZES[dt]:
            raise ValueError(f"{k}: {b - a} bytes for {dt} {shape}")
        pos = b
    if 8 + n + pos != size:
        raise ValueError(f"data ends at {8 + n + pos}, file is {size} bytes")
    return h


def tensors(folder):
    idx = json.load(open(os.path.join(folder, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for shard in sorted(set(idx.values())):
        if not SHARD.match(shard) or not os.path.isfile(os.path.join(folder, shard)):
            raise ValueError(f"bad shard name in the index: {shard!r}")
        for k, v in header(os.path.join(folder, shard)).items():
            if k in out:
                bad.append(f"{os.path.basename(folder)}: duplicate tensor {k}")
            if idx.get(k) != shard:
                bad.append(f"{os.path.basename(folder)}: {k} is in {shard} but the index says {idx.get(k)}")
            out[k] = (v["dtype"], v["shape"])
    if set(idx) != set(out):
        bad.append(f"{os.path.basename(folder)}: index and shards disagree on {len(set(idx) ^ set(out))} names")
    return out


b = tensors(src)
f = tensors(fp8)
dtypes = {}
for k, (dt, _) in b.items():
    dtypes[dt] = dtypes.get(dt, 0) + 1
f_main = {k: v for k, v in f.items() if not (k.endswith("_scale") or k.endswith("_scale_inv") or k.endswith(".weight_scale"))}
# the 16-bit release stores each layer's routed experts fused: experts.gate_up_proj [E, 2I, H]
# (gate rows, then up rows) and experts.down_proj [E, H, I]; the FP8 release has one matrix each
fused = {}
for k in list(f_main):
    m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$", k)
    if m:
        pre, e, part = m.group(1), int(m.group(2)), m.group(3)
        r, c = f_main.pop(k)[1]
        g = fused.setdefault(pre, {"n": 0, "gate": set(), "up": set(), "down": set()})
        g["n"] = max(g["n"], e + 1)
        g[part].add((r, c))
        g.setdefault("ids_" + part, set()).add(e)
for pre, g in fused.items():
    if any(g.get("ids_" + part) != set(range(g["n"])) for part in ("gate", "up", "down")):
        bad.append(f"{pre}: the FP8 release is missing experts")
        continue
    if len(g["gate"]) != 1 or g["gate"] != g["up"] or len(g["down"]) != 1:
        bad.append(f"{pre}: experts differ in shape in the FP8 release")
        continue
    (r, c), = g["gate"]
    (dr, dc), = g["down"]
    f_main[pre + ".gate_up_proj"] = ("BF16", [g["n"], 2 * r, c])
    f_main[pre + ".down_proj"] = ("BF16", [g["n"], dr, dc])
only_b = sorted(set(b) - set(f_main))
only_f = sorted(set(f_main) - set(b))
for k in only_b[:20]:
    bad.append(f"only in 16-bit: {k}")
for k in only_f[:20]:
    bad.append(f"only in FP8: {k}")
for k in sorted(set(b) & set(f_main)):
    if b[k][1] != f_main[k][1]:
        bad.append(f"shape differs: {k} {b[k][1]} vs {f_main[k][1]}")
for dt in dtypes:
    if dt not in ("BF16", "F32", "I64"):
        bad.append(f"unexpected dtype {dt} ({dtypes[dt]} tensors)")
print(json.dumps({"tensors": len(b), "dtypes": dtypes, "fp8_tensors_without_scales": len(f_main),
                  "only_in_16bit": len(only_b), "only_in_fp8": len(only_f), "problems": bad}, indent=1))
sys.exit(1 if bad else 0)
