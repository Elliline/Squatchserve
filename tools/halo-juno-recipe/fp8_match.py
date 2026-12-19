#!/usr/bin/env python3
"""Value poison check: does Qwen's FP8 release equal these 16-bit weights rounded to FP8?

usage: fp8_match.py <bf16 folder> <FP8 folder> <out json>
For every FP8 tensor of the FP8 release, the 16-bit tensor of the same name is divided by the
release's own scales (128x128 blocks, or the n-gram table's one scale), rounded to FP8 E4M3 and
compared byte for byte with the release. Matching bytes or the neighbouring FP8 value (a rounding
tie, or the FP8 being made from higher-precision master weights) count as agreeing; anything
further off is counted per tensor. BF16 tensors kept in the FP8 release are compared exactly.
Limits: E4M3 has 3 mantissa bits, so allowing the neighbouring value means a change to a 16-bit
weight of up to about 2 FP8 steps (about 12-25% of its size, more near zero), or any change that
still rounds to the same FP8 value, cannot be seen; the check catches larger edits, not small targeted ones. The exact-byte share
is reported too: a clean pair of releases gives ~97% exact here.
Exit status 1 if anything is further off, missing, different or not finite.
Read-only: opens the checkpoints with safetensors, writes only <out json>.
"""
import json, os, sys, time
import torch
from safetensors import safe_open

src, fp8, out = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.exists(out):
    sys.exit(f"{out} exists")
torch.set_num_threads(16)
bidx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
fidx = json.load(open(os.path.join(fp8, "model.safetensors.index.json")))["weight_map"]
handles = {}
import re
EXPERT = re.compile(r"(.*\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight$")


def get16(name):
    """The 16-bit tensor for an FP8 name; routed experts come out of the fused tensors
    (experts.gate_up_proj [E, 2I, H]: gate rows then up rows; experts.down_proj [E, H, I])."""
    m = EXPERT.match(name)
    if not m:
        return get(src, bidx, name)
    pre, e, part = m.group(1), int(m.group(2)), m.group(3)
    fused = pre + (".down_proj" if part == "down" else ".gate_up_proj")
    if not SHARD.match(bidx[fused]):
        sys.exit(f"unexpected shard name in the index: {bidx[fused]!r}")
    shard = os.path.join(src, bidx[fused])
    if shard not in handles:
        handles[shard] = safe_open(shard, framework="pt")
    t = handles[shard].get_slice(fused)[e]
    if part == "down":
        return t
    half = t.shape[0] // 2
    return t[:half] if part == "gate" else t[half:]


SHARD = re.compile(r"^model-\d+-of-\d+\.safetensors$")


def get(folder, idx, name):
    if not SHARD.match(idx[name]):
        sys.exit(f"unexpected shard name in the index: {idx[name]!r}")
    shard = os.path.join(folder, idx[name])
    if shard not in handles:
        handles[shard] = safe_open(shard, framework="pt")
    return handles[shard].get_tensor(name)


def codes_far(a, b):
    """Elements whose E4M3 codes are neither equal nor neighbours. Code = sign bit 0x80 + 7-bit
    magnitude; +0 and -0 are equal; 0 neighbours both +-min subnormal (magnitude 1); magnitude
    0x7F is NaN, which is never anyone's neighbour (448 = 0x7E is not near NaN)."""
    a = a.to(torch.int16)
    b = b.to(torch.int16)
    sa, sb = a >> 7, b >> 7
    ma, mb = a & 0x7F, b & 0x7F
    nan = (ma == 0x7F) | (mb == 0x7F)
    zero_a, zero_b = ma == 0, mb == 0
    equal = (a == b) | (zero_a & zero_b)
    step = (sa == sb) & ((ma - mb).abs() == 1)
    via_zero = (zero_a & (mb == 1)) | (zero_b & (ma == 1))
    near = (equal | step | via_zero) & ~(nan & (a != b))
    return int((~near).sum())


res = {"fp8_tensors": 0, "elements": 0, "exact": 0, "far": 0, "not_finite": 0, "bf16_tensors": 0, "bf16_differ": 0,
       "missing_in_16bit": [], "worst": []}
t0 = time.time()
names = sorted(fidx)
for i, name in enumerate(names):
    if name.endswith("_scale_inv") or name.endswith(".weight_scale"):
        continue
    m = EXPERT.match(name)
    if (m.group(1) + (".down_proj" if m.group(3) == "down" else ".gate_up_proj") if m else name) not in bidx:
        res["missing_in_16bit"].append(name)
        continue
    with torch.no_grad():
        theirs = get(fp8, fidx, name)
        if theirs.dtype == torch.float8_e4m3fn:
            w = get16(name).float()
            res["not_finite"] += int((~torch.isfinite(w)).sum())
            if ".ngram_embedding.shard_" in name:
                parent = name.split(".shard_")[0] + ".weight_scale"
                q = w / get(fp8, fidx, parent).float().flatten()[0]
            else:
                s = get(fp8, fidx, name + "_scale_inv").float()
                r, c = w.shape
                s = s.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]
                q = w / s
            ours = q.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
            tb = theirs.view(torch.uint8)
            n = tb.numel()
            ex = int((ours == tb).sum())
            far = codes_far(ours, tb) if ex != n else 0
            res["fp8_tensors"] += 1
            res["elements"] += n
            res["exact"] += ex
            res["far"] += far
            if far:
                res["worst"].append((far / n, far, name))
                res["worst"] = sorted(res["worst"], reverse=True)[:20]
        else:
            w = get16(name)
            res["bf16_tensors"] += 1
            if w.shape != theirs.shape or not torch.equal(w.to(theirs.dtype), theirs):
                res["bf16_differ"] += 1
                res["worst"].append((1.0, -1, "bf16 differs: " + name))
    if i % 2000 == 0:
        print(f"{i}/{len(names)} {time.time() - t0:.0f} s exact {res['exact'] / max(1, res['elements']):.6f} far {res['far']}", flush=True)
res["exact_share"] = res["exact"] / max(1, res["elements"])
res["far_share"] = res["far"] / max(1, res["elements"])
res["seconds"] = time.time() - t0
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "worst"}, indent=1))
print("worst:", res["worst"][:10])
sys.exit(1 if res["far"] or res["missing_in_16bit"] or res["bf16_differ"] or res["not_finite"] else 0)
