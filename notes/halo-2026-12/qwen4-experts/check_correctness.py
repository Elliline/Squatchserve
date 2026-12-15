#!/usr/bin/env python3
"""Do the expert implementations give the same answers? Loads Qwen4 the way
SquatchServe's worker does, then runs 5 fixed prompts (thinking off, greedy)
through each implementation on the same loaded model and compares:

  * logits for the first 20 generated tokens: largest absolute difference
    against the reference implementation (the first one listed);
  * the generated text (N tokens, greedy): identical word for word?

Usage: check_correctness.py MODEL_DIR OUT_JSON [--impls eager,batched]
       [--new-tokens 100]
Implementations: eager (transformers' plain loop), batched (qwen4_experts),
hip (qwen4_experts_hip, if built).
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import worker  # noqa: E402
import qwen4_experts  # noqa: E402

import torch  # noqa: E402

PROMPTS = [
    "What is 17 multiplied by 23? Show your working briefly.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Describe a thunderstorm over the sea in three sentences.",
    "List three differences between TCP and UDP.",
    "Translate into French: The library opens at nine and closes at six.",
]
LOGIT_STEPS = 20


CALLS = {"batched_experts": 0, "hip_kernel": 0, "plain_loop_experts": 0}
_ORIG_SUM = qwen4_experts._weighted_sum


def _reversed_sum(contrib, weights, out_dtype):
    return _ORIG_SUM(contrib.flip(1), weights.flip(1), out_dtype)


def _count(fn, key):
    def wrapped(*a, **k):
        CALLS[key] += 1
        return fn(*a, **k)
    return wrapped


def set_impl(model, name):
    """Switch implementation and wrap it with call counters, so the report
    can show each implementation really ran."""
    import qwen4_experts_hip
    qwen4_experts_hip.uninstall(model)  # also removes batched swaps
    qwen4_experts._weighted_sum = _ORIG_SUM  # undo the reversed-order control
    for m in model.modules():
        if type(m).__name__ == "Qwen4MoeTextExperts" and "forward" in m.__dict__:
            del m.forward  # earlier counting wrappers
    if name == "eager":
        for m in model.modules():
            if type(m).__name__ == "Qwen4MoeTextExperts":
                m.forward = _count(type(m).forward.__get__(m), "plain_loop_experts")
        return
    if name in ("batched", "batched_reversed"):
        # batched_reversed: a control that only changes summation order (the
        # 8 experts added in descending instead of ascending order), to show
        # how much a harmless reordering moves the answers
        qwen4_experts._weighted_sum = (_reversed_sum if name == "batched_reversed" else _ORIG_SUM)
        n = qwen4_experts.install(model, mode="batched")
    elif name == "hip":
        n = qwen4_experts_hip.install(model)
        ext = qwen4_experts_hip._ext
        if not getattr(ext, "_counted", False):
            class Counted:
                _counted = True
                moe_decode = staticmethod(_count(ext.moe_decode, "hip_kernel"))
            qwen4_experts_hip._ext = Counted
    else:
        raise ValueError(name)
    if not n:
        raise RuntimeError(f"{name}: no expert layers swapped")
    for m in model.modules():
        if getattr(m, "_squatch_experts", None) == "batched":
            m.forward = _count(m.forward, "batched_experts")
            m._squatch_experts = "batched"


def prefill_scan(model, tok, lengths, impls):
    """Time reading a prompt of N tokens (one forward pass, no generation)."""
    text = " ".join(PROMPTS) + " "
    base = tok(text, add_special_tokens=False)["input_ids"]
    out = {}
    for name in impls:
        set_impl(model, name)
        out[name] = {}
        for n in lengths:
            ids = torch.tensor([(base * (n // len(base) + 1))[:n]], device=model.device)
            with torch.no_grad():
                model(input_ids=ids[:, :64], use_cache=False)  # warm-up
                torch.cuda.synchronize()
                t = time.time()
                model(input_ids=ids, use_cache=False)
                torch.cuda.synchronize()
            out[name][n] = round(time.time() - t, 3)
            print(f"prefill {name} {n} tokens: {out[name][n]} s", file=sys.stderr, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_json")
    ap.add_argument("--impls", default="eager,batched")
    ap.add_argument("--new-tokens", type=int, default=100)
    ap.add_argument("--prefill-lengths", default="", help="e.g. 128,512,2048,8192")
    ap.add_argument("--prefill-impls", default="eager,batched")
    a = ap.parse_args()
    impls = a.impls.split(",")

    t0 = time.time()
    w = worker.ModelWorker(a.model_dir, trust_remote_code=True)
    w._load_transformers()
    model, tok = w.model, w.tokenizer
    print(f"loaded in {(time.time() - t0) / 60:.1f} min", file=sys.stderr, flush=True)

    runs = {name: [] for name in impls}
    calls = {}
    for name in impls:
        set_impl(model, name)
        before = dict(CALLS)
        for i, prompt in enumerate(PROMPTS):
            inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                             add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", enable_thinking=False)
            inputs = {k: v.to(model.device) for k, v in dict(inputs).items() if hasattr(v, "to")}
            n_prompt = inputs["input_ids"].shape[1]
            t = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=a.new_tokens, do_sample=False,
                                     output_logits=True, return_dict_in_generate=True,
                                     pad_token_id=tok.pad_token_id)
            torch.cuda.synchronize()
            ids = out.sequences[0, n_prompt:].tolist()
            runs[name].append({
                "ids": ids,
                "text": tok.decode(ids, skip_special_tokens=True),
                "logits": torch.stack([l[0].float() for l in out.logits[:LOGIT_STEPS]]).cpu(),
                "seconds": round(time.time() - t, 2),
            })
            print(f"{name} prompt {i}: {len(ids)} tokens in {runs[name][-1]['seconds']} s",
                  file=sys.stderr, flush=True)
        calls[name] = {k: CALLS[k] - before[k] for k in CALLS}
        print(f"{name} calls: {calls[name]}", file=sys.stderr, flush=True)
    prefill = (prefill_scan(model, tok, [int(n) for n in a.prefill_lengths.split(",")],
                            a.prefill_impls.split(",")) if a.prefill_lengths else {})
    import qwen4_experts_hip
    qwen4_experts_hip.uninstall(model)

    ref = impls[0]
    report = {"reference": ref, "prompts": PROMPTS, "new_tokens": a.new_tokens,
              "logit_steps": LOGIT_STEPS, "calls": calls, "prefill_seconds": prefill, "compare": {}}
    for name in impls[1:]:
        per_prompt = []
        for i in range(len(PROMPTS)):
            r, o = runs[ref][i], runs[name][i]
            steps = min(len(r["logits"]), len(o["logits"]))
            # Only compare logits while both generated the same tokens so far
            same_prefix = 0
            while same_prefix < steps and r["ids"][same_prefix] == o["ids"][same_prefix]:
                same_prefix += 1
            comparable = min(steps, same_prefix + 1)
            diff = (r["logits"][:comparable] - o["logits"][:comparable]).abs()
            first_diff = next((j for j, (x, y) in enumerate(zip(r["ids"], o["ids"])) if x != y), None)
            per_prompt.append({
                "max_abs_logit_diff": round(diff.max().item(), 4),
                "mean_abs_logit_diff": round(diff.mean().item(), 5),
                "logit_steps_compared": comparable,
                "top1_same_all_steps": bool((r["logits"][:comparable].argmax(-1) == o["logits"][:comparable].argmax(-1)).all()),
                "tokens_identical": r["ids"] == o["ids"],
                "text_identical": r["text"] == o["text"],
                "first_different_token": first_diff,
                "ref_seconds": r["seconds"], "seconds": o["seconds"],
                "ref_text": r["text"], "text": o["text"],
            })
        report["compare"][name] = {
            "all_text_identical": all(p["text_identical"] for p in per_prompt),
            "largest_logit_diff": max(p["max_abs_logit_diff"] for p in per_prompt),
            "per_prompt": per_prompt,
        }
        print(json.dumps({name: {k: v for k, v in report["compare"][name].items() if k != "per_prompt"}}),
              flush=True)
    Path(a.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
