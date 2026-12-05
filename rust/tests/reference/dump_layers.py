#!/usr/bin/env python3
"""Dump intermediate activations of the reference model for one prompt.

For debugging a backend: run the same prompt through SquatchServe with
SQUATCHSERVE_DUMP_DIR=<dir> and compare the two folders with
compare_dumps.py. Names match the dump points in model.rs.

Usage (same container as make_reference.py):
    python3 dump_layers.py <model_dir> <squatchserve_python_dir> <out_dir> [prompt_id]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    model_dir, squatch_dir, out_dir = map(Path, sys.argv[1:4])
    prompt_id = sys.argv[4] if len(sys.argv) > 4 else "capital"
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(squatch_dir))
    import worker as squatch_worker
    import torch

    ref = json.loads((HERE / "reference.json").read_text())
    ids = next(p["prompt_ids"] for p in ref["prompts"] if p["id"] == prompt_id)

    w = squatch_worker.ModelWorker(str(model_dir), trust_remote_code=True)
    w._load_transformers()
    model = w.model
    # AutoModelForCausalLM gives the text-only Qwen4MoeForCausalLM (model.model is the
    # text model); the multimodal class nests it under model.model.language_model.
    lm = getattr(model.model, "language_model", model.model)

    dumps = {}

    def save(name, t):
        if isinstance(t, (tuple, list)):
            t = t[0]
        t = t.detach().float().cpu()
        t = t.reshape(-1, t.shape[-1])
        dumps[name] = t

    def hook(name, index=None):
        def f(mod, inp, out):
            save(name, out if index is None else out[index])
        return f

    def pre_hook(name):
        def f(mod, inp):
            save(name, inp[0])
        return f

    lm.embed_tokens.register_forward_hook(hook("embed"))
    for i, layer in enumerate(lm.layers):
        layer.register_forward_hook(hook(f"layer{i}.out"))
        layer.attn_hyper_connection.register_forward_hook(hook(f"layer{i}.attn_hc.x", 0))
        layer.mlp_hyper_connection.register_forward_hook(hook(f"layer{i}.mlp_hc.x", 0))
        layer.mlp.register_forward_hook(hook(f"layer{i}.moe"))
        if layer.ple is not None:
            layer.ple.register_forward_hook(hook(f"layer{i}.ple"))
        if hasattr(layer, "linear_attn"):
            la = layer.linear_attn
            la.register_forward_hook(hook(f"layer{i}.mixer"))
            la.in_proj_qkv.register_forward_hook(hook(f"layer{i}.dn.qkv"))
            la.norm.register_forward_hook(hook(f"layer{i}.dn.normed"))
        else:
            sa = layer.self_attn
            sa.register_forward_hook(hook(f"layer{i}.mixer", 0))
            sa.o_proj.register_forward_pre_hook(pre_hook(f"layer{i}.attn.gated"))
        layer.mlp.experts.register_forward_hook(hook(f"layer{i}.moe.routed"))
        # the router's own decisions: logits, weights, chosen experts
        layer.mlp.gate.register_forward_hook(hook(f"layer{i}.router.logits", 0))
        layer.mlp.gate.register_forward_hook(hook(f"layer{i}.router.weights", 1))
        layer.mlp.gate.register_forward_hook(hook(f"layer{i}.router.experts", 2))
        layer.mlp.shared_expert.register_forward_hook(hook(f"layer{i}.moe.shared"))
    lm.hyper_connection_mixer.register_forward_hook(hook("final.x"))

    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
    save("logits", out.logits[0, -1:])

    index = {}
    with open(out_dir / "dump.bin", "wb") as f:
        off = 0
        for name, t in dumps.items():
            b = t.numpy().astype("<f4").tobytes()
            f.write(b)
            index[name] = {"rows": t.shape[0], "cols": t.shape[1], "offset": off}
            off += len(b)
    (out_dir / "dump.json").write_text(json.dumps(index, indent=1))
    print(f"dumped {len(index)} tensors for prompt {prompt_id} ({len(ids)} tokens)", file=sys.stderr)


if __name__ == "__main__":
    main()
