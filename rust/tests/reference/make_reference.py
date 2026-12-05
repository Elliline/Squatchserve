#!/usr/bin/env python3
"""Make the shared reference for the SquatchServe Rust test suite.

Runs the Python SquatchServe worker's own CUDA load path (worker.py:
ModelWorker._load_transformers, i.e. Hugging Face transformers with the FP8
experts dequantized to bfloat16 while loading) and records, for each prompt in
prompts.json:

  - the prompt token ids (Qwen's own tokenizer, the remote-code one),
  - greedy output token ids and text (max_new_tokens),
  - for every generated token: the top-64 logits (in the committed JSON);
    for the first `logit_steps`: the full logit vectors (in a separate
    binary file that is not committed; it is ~100 MB).

It also tokenizes every string in tokenizer_cases.json, with and without
control tokens allowed, so the Rust tokenizer can be checked id for id.

Usage (inside a container that has torch with CUDA and transformers 5.26+):
    python3 make_reference.py <model_dir> <squatchserve_python_dir> <out_dir>
"""
import json
import os
import platform
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    model_dir, squatch_dir, out_dir = map(Path, sys.argv[1:4])
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(squatch_dir))
    import worker as squatch_worker  # sets USE_HUB_KERNELS=NO and TIKTOKEN_CACHE_DIR=""
    import torch
    import transformers

    spec = json.loads((HERE / "prompts.json").read_text())
    cases = json.loads((HERE / "tokenizer_cases.json").read_text())["cases"]
    max_new = int(spec["max_new_tokens"])
    logit_steps = int(spec["logit_steps"])

    # Qwen is on approved_orgs.json, so SquatchServe runs this model with
    # remote code on: the tokenizer is Qwen's own (tokenization_qwen4.py).
    w = squatch_worker.ModelWorker(str(model_dir), is_gguf=False, trust_remote_code=True)
    t0 = time.time()
    w._load_transformers()  # also loads the tokenizer
    tok = w.tokenizer
    if type(tok).__name__ != "Qwen4Tokenizer":
        raise SystemExit(f"expected Qwen's own tokenizer, got {type(tok).__name__}")
    load_minutes = (time.time() - t0) / 60
    model = w.model
    # Optional: a second reference with other (equally valid) PyTorch kernels,
    # to measure how much the reference itself moves (rounding noise).
    if os.environ.get("SQUATCHSERVE_REF_ATTN"):
        model.set_attn_implementation(os.environ["SQUATCHSERVE_REF_ATTN"])
    if os.environ.get("SQUATCHSERVE_REF_EXPERTS"):
        model.set_experts_implementation(os.environ["SQUATCHSERVE_REF_EXPERTS"])
    print(f"loaded in {load_minutes:.1f} min; experts={model.config.get_text_config()._experts_implementation} "
          f"attn={model.config.get_text_config()._attn_implementation}", file=sys.stderr, flush=True)

    # Tokenizer cases
    tok_out = []
    for text in cases:
        tok_out.append({
            "text": text,
            "plain": tok.tokenize_segment(text, allow_special=False),
            "special": tok.tokenize_segment(text, allow_special=True),
        })

    results = []
    logits_path = out_dir / "reference_logits.bin"
    with open(logits_path, "wb") as lf:
        # header: magic, number of prompts, steps, vocab size
        vocab = None
        for p in spec["prompts"]:
            ids = tok.apply_chat_template(
                p["messages"], tools=p.get("tools"), add_generation_prompt=True, tokenize=True,
                reasoning_effort=p["reasoning_effort"])
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            ids = list(ids)
            input_ids = torch.tensor([ids], device=model.device)
            t1 = time.time()
            with torch.no_grad():
                out = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=int(p.get("max_new_tokens", max_new)),
                    do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tok.pad_token_id,
                    output_logits=True,
                    return_dict_in_generate=True,
                )
            secs = time.time() - t1
            gen = out.sequences[0, len(ids):].tolist()
            steps = []
            # top-64 for every generated token (the suite needs the margins);
            # full logit vectors only for the first logit_steps
            for s, lg in enumerate(out.logits):
                row = lg[0].float().cpu()
                if vocab is None:
                    vocab = row.numel()
                    lf.write(b"SQRL" + struct.pack("<III", len(spec["prompts"]), logit_steps, vocab))
                top = torch.topk(row, 64)
                steps.append({
                    "chosen": gen[s] if s < len(gen) else None,
                    "top_ids": top.indices.tolist(),
                    "top_logits": [float(v) for v in top.values.tolist()],
                })
            # full logits for each recorded step (zero rows if generation stopped early)
            for s in range(logit_steps):
                if s < len(out.logits):
                    lf.write(out.logits[s][0].float().cpu().numpy().astype("<f4").tobytes())
                else:
                    lf.write(b"\0" * 4 * vocab)
            results.append({
                "id": p["id"],
                "reasoning_effort": p["reasoning_effort"],
                "messages": p["messages"],
                "tools": p.get("tools"),
                "prompt_ids": ids,
                "output_ids": gen,
                "text": tok.decode(gen),
                "text_skip_special": tok.decode(gen, skip_special_tokens=True),
                "steps": steps,
                "seconds": round(secs, 2),
            })
            print(f"{p['id']}: {len(ids)} prompt tokens, {len(gen)} generated in {secs:.1f}s: "
                  f"{tok.decode(gen)!r}", file=sys.stderr, flush=True)

    tc = model.config.get_text_config()
    ref = {
        "_comment": "Made by make_reference.py with the Python SquatchServe worker's CUDA path. "
                    "Logits are the model's bfloat16 logits, shown as float.",
        "made_with": {
            "engine": "Python SquatchServe worker.py (transformers, FP8 experts dequantized to bf16 at load)",
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "experts_implementation": tc._experts_implementation,
            "attn_implementation": tc._attn_implementation,
            "dtype": str(next(model.parameters()).dtype),
            "python": platform.python_version(),
            "model_dir": model_dir.name,
            "load_minutes": round(load_minutes, 2),
        },
        "max_new_tokens": max_new,
        "logit_steps": logit_steps,
        "prompts": results,
        "tokenizer_cases": tok_out,
    }
    (out_dir / "reference.json").write_text(json.dumps(ref, indent=1, ensure_ascii=False) + "\n")
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
