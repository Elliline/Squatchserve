#!/usr/bin/env python3
"""Where does decode time go? Load Qwen4 the same way SquatchServe's worker
does, generate a few tokens under torch.profiler, and add up GPU time per
part of the model (attention, MoE experts, PLE n-gram table, ...).

Each model part is wrapped in a torch.profiler.record_function label via
forward hooks; GPU kernels are attributed to the innermost label that was
open on the CPU when they were launched (kineto correlation ids).

Usage: profile_decode.py MODEL_DIR OUT_DIR [--new-tokens 8]
Must run with SquatchServe's model unloaded (memory).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import worker  # noqa: E402  (sets USE_HUB_KERNELS=NO, TIKTOKEN_CACHE_DIR="")

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402


def classify(name: str, module) -> str | None:
    """Label for the model parts we report on (None = not a boundary)."""
    last = name.rsplit(".", 1)[-1]
    if name.endswith("lm_head"):
        return "lm_head"
    if last == "embed_tokens":
        return "token embedding"
    if ".layers." not in name:
        return None
    parts = name.split(".")
    i = parts.index("layers")
    depth = len(parts) - (i + 2)  # 1 = direct child of a decoder layer
    if depth != 1:
        return None
    if last == "self_attn":
        return "attention (full, every 4th layer)"
    if last == "linear_attn":
        return "attention (linear / gated delta)"
    if last == "mlp":
        return "MoE experts (router + experts + shared expert)"
    if last == "ple":
        return "PLE n-gram lookup"
    if "hyper_connection" in last:
        return "hyper-connections (mixing)"
    if "norm" in last:
        return "norms"
    return f"other layer part: {last}"


FP8_TABLES = []  # where each FP8 n-gram table lives (CPU or GPU) and whether it was hooked


def install_labels(model):
    labels, handles = {}, []
    for name, module in model.named_modules():
        label = classify(name, module)
        if label is None:
            continue
        labels[name] = label

        def pre(mod, args, _label=label):
            ctx = record_function(f"PART::{_label}")
            ctx.__enter__()
            mod._prof_ctx = getattr(mod, "_prof_ctx", []) + [ctx]

        def post(mod, args, out):
            mod._prof_ctx.pop().__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))
    # The FP8 n-gram table is the only part still converted on the fly: each
    # lookup gathers FP8 rows, then converts them to bf16 and rescales
    # (transformers' FP8Embedding.forward). Split those two steps out, as
    # SUB:: labels inside the PLE part (not added to the part totals).
    for name, module in model.named_modules():
        if type(module).__name__ != "FP8Embedding":
            continue

        def fwd(input, _m=module):
            with record_function("SUB::PLE: gather FP8 n-gram rows"):
                rows = torch.nn.functional.embedding(
                    input, _m.weight, _m.padding_idx, _m.max_norm, _m.norm_type,
                    _m.scale_grad_by_freq, _m.sparse)
            with record_function("SUB::PLE: convert gathered rows FP8 -> bf16"):
                return rows.to(_m.weight_scale.dtype) * _m.weight_scale

        # Keep an accelerate hook (device_map="auto") if there is one: it
        # calls _old_forward, so replace that instead of the wrapper
        if hasattr(module, "_hf_hook") and hasattr(module, "_old_forward"):
            module._old_forward = fwd
        else:
            module.forward = fwd
        labels[name] = "FP8Embedding (split)"
        FP8_TABLES.append({"module": name, "weight_device": str(module.weight.device),
                           "accelerate_hook": hasattr(module, "_hf_hook")})
    return labels, handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--new-tokens", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    w = worker.ModelWorker(a.model_dir, trust_remote_code=True)
    w._load_transformers()
    model, tok = w.model, w.tokenizer
    load_s = time.time() - t0
    print(f"loaded in {load_s/60:.1f} min", file=sys.stderr, flush=True)

    # Which FP8 modules survived loading (dequantize=True should leave only the n-gram table)
    module_types_fp8 = {}
    for _, m in model.named_modules():
        if "FP8" in type(m).__name__:
            module_types_fp8[type(m).__name__] = module_types_fp8.get(type(m).__name__, 0) + 1
    module_types_fp8["fp8_params"] = sum(1 for p in model.parameters() if p.dtype == torch.float8_e4m3fn)
    print(f"FP8 modules after load: {module_types_fp8}", file=sys.stderr, flush=True)

    # Layer-0 children, so the report can say what each layer contains
    layer_children = {}
    for name, module in model.named_modules():
        if name.endswith(".layers.0") or name.endswith(".layers.3"):
            layer_children[name] = [f"{n}: {type(m).__name__}" for n, m in module.named_children()]

    prompts = json.loads((Path(__file__).parent / "prompts.json").read_text())
    inputs = tok.apply_chat_template([{"role": "user", "content": prompts["maths"]}],
                                     tokenize=True, add_generation_prompt=True, return_dict=True,
                                     return_tensors="pt", enable_thinking=False)
    inputs = {k: v.to(model.device) for k, v in dict(inputs).items() if hasattr(v, "to")}
    n_prompt = inputs["input_ids"].shape[1]
    gen = dict(do_sample=False, pad_token_id=tok.pad_token_id)

    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=4, **gen)  # warm-up
        torch.cuda.synchronize()

        # Same generation without the profiler, to show its overhead
        unprofiled = {}
        for tag, n_new in (("prefill", 1), ("prefill_plus_decode", 1 + a.new_tokens)):
            t = time.time()
            model.generate(**inputs, max_new_tokens=n_new, min_new_tokens=n_new, **gen)
            torch.cuda.synchronize()
            unprofiled[tag + "_wall_s"] = round(time.time() - t, 3)
        unprofiled["decode_tok_per_s"] = round(
            a.new_tokens / (unprofiled["prefill_plus_decode_wall_s"] - unprofiled["prefill_wall_s"]), 2)

        labels, handles = install_labels(model)
        # Prefill alone (1 new token), then prefill + N decode tokens: the
        # difference is the decode steps.
        results = {}
        for tag, n_new in (("prefill", 1), ("prefill_plus_decode", 1 + a.new_tokens)):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                t = time.time()
                model.generate(**inputs, max_new_tokens=n_new, min_new_tokens=n_new, **gen)
                torch.cuda.synchronize()
                wall = time.time() - t
            results[tag] = {"wall_s": wall, "events": summarize(prof)}
        for h in handles:
            h.remove()

    pre, both = results["prefill"], results["prefill_plus_decode"]
    decode = {k: both["events"]["by_part_ms"].get(k, 0) - pre["events"]["by_part_ms"].get(k, 0)
              for k in set(both["events"]["by_part_ms"]) | set(pre["events"]["by_part_ms"])}
    decode_cpu = {k: both["events"]["by_part_cpu_ms"].get(k, 0) - pre["events"]["by_part_cpu_ms"].get(k, 0)
                  for k in set(both["events"]["by_part_cpu_ms"]) | set(pre["events"]["by_part_cpu_ms"])}
    report = {
        "load_minutes": round(load_s / 60, 2),
        "prompt_tokens": n_prompt,
        "decode_tokens_profiled": a.new_tokens,
        "wall_s": {k: round(v["wall_s"], 3) for k, v in results.items()},
        "decode_wall_s": round(both["wall_s"] - pre["wall_s"], 3),
        "decode_gpu_ms_by_part": dict(sorted(((k, round(v, 1)) for k, v in decode.items()),
                                             key=lambda kv: -kv[1])),
        "decode_gpu_ms_total": round(both["events"]["gpu_ms_total"] - pre["events"]["gpu_ms_total"], 1),
        "decode_cpu_ms_by_part": dict(sorted(((k, round(v, 1)) for k, v in decode_cpu.items()),
                                             key=lambda kv: -kv[1])),
        "decode_gpu_ms_inside_ple": {k: round(both["events"]["by_sub_ms"].get(k, 0) - pre["events"]["by_sub_ms"].get(k, 0), 1)
                                     for k in both["events"]["by_sub_ms"]},
        "decode_cpu_ms_inside_ple": {k: round(both["events"]["by_sub_cpu_ms"].get(k, 0) - pre["events"]["by_sub_cpu_ms"].get(k, 0), 1)
                                     for k in both["events"]["by_sub_cpu_ms"]},
        "module_types_fp8": module_types_fp8,
        "fp8_tables": FP8_TABLES[:3] + ([f"... {len(FP8_TABLES)} in all"] if len(FP8_TABLES) > 3 else []),
        "fp8_table_devices": sorted({t["weight_device"] for t in FP8_TABLES}),
        "decode_cpu_ms_total": round(both["events"]["cpu_ms_total"] - pre["events"]["cpu_ms_total"], 1),
        "unprofiled": unprofiled,
        "top_kernels_prefill_plus_decode": both["events"]["top_kernels"],
        "top_ops_cpu_prefill_plus_decode": both["events"]["top_cpu_ops"],
        "layer_children": layer_children,
        "mem_gib_allocated": round(torch.cuda.memory_allocated() / 2**30, 1),
        "mem_gib_reserved": round(torch.cuda.memory_reserved() / 2**30, 1),
    }
    (out / "profile_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("layer_children",)}, indent=2))


def summarize(prof):
    """Per-part totals from the profiler's own aggregation.

    This torch build (Fedora's ROCm torch 2.9.1) has no Kineto, so the
    profiler uses its legacy mode: each op's GPU time comes from GPU events
    around it ("CUDA total"). Our PART:: labels are direct children of a
    decoder layer (plus embedding / lm_head), so they don't nest and their
    totals add up; the rest is "outside labelled parts" (generate loop,
    sampling, cache bookkeeping)."""
    rows = prof.key_averages()
    by_part_gpu, by_part_cpu = {}, {}
    by_sub_gpu, by_sub_cpu = {}, {}
    total_gpu = total_cpu = 0.0
    for r in rows:
        dev_total = getattr(r, "device_time_total", 0.0) / 1000.0
        dev_self = getattr(r, "self_device_time_total", 0.0) / 1000.0
        cpu_self = r.self_cpu_time_total / 1000.0
        total_gpu += dev_self
        total_cpu += cpu_self
        if r.key.startswith("SUB::"):
            by_sub_gpu[r.key[len("SUB::"):]] = dev_total
            by_sub_cpu[r.key[len("SUB::"):]] = r.cpu_time_total / 1000.0
        if r.key.startswith("PART::"):
            label = r.key[len("PART::"):]
            by_part_gpu[label] = dev_total
            by_part_cpu[label] = r.cpu_time_total / 1000.0
    by_part_gpu["outside labelled parts"] = max(0.0, total_gpu - sum(by_part_gpu.values()))
    by_part_cpu["outside labelled parts"] = max(0.0, total_cpu - sum(by_part_cpu.values()))
    top_ops = sorted((r for r in rows if not r.key.startswith(("PART::", "SUB::"))),
                     key=lambda r: -getattr(r, "self_device_time_total", 0.0))[:15]
    return {
        "by_part_ms": by_part_gpu,
        "by_part_cpu_ms": by_part_cpu,
        "by_sub_ms": by_sub_gpu,
        "by_sub_cpu_ms": by_sub_cpu,
        "gpu_ms_total": total_gpu,
        "cpu_ms_total": total_cpu,
        "top_kernels": [{"op": r.key[:80], "gpu_ms_self": round(r.self_device_time_total / 1000, 1),
                         "cpu_ms_self": round(r.self_cpu_time_total / 1000, 1), "calls": r.count}
                        for r in top_ops],
        "top_cpu_ops": rows.table(sort_by="self_cpu_time_total", row_limit=15),
    }


if __name__ == "__main__":
    main()
