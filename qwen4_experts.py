"""Batched MoE experts for Qwen4 (and other models whose experts are stored
the same way), with no expert choices read back to the CPU.

transformers' plain ("eager") expert loop asks the GPU which experts were
picked, copies that back to the CPU (.nonzero() / Python loop), then
launches each chosen expert as its own small matmul. On Halo that made the
experts about half of all decode time, mostly spent waiting on those
read-backs (see reports/qwen4-halo-baseline.md, 5 December 2026).

This module replaces that loop with GPU tensor operations only:

* Few tokens (writing, one token at a time): gather the chosen experts'
  weights for each (token, slot) pair and run the two projections as two
  batched matmuls.
* Many tokens (reading the prompt): run every token through every expert
  with one batched matmul per projection (tokens in chunks, to bound
  memory), then keep only each token's chosen experts. This does
  num_experts / top_k times more arithmetic than needed (32x for Qwen4),
  which is cheap for short prompts but grows with prompt length.

To stay as close as possible to the loop's numbers, each token's chosen
experts are added in ascending expert order, one at a time in the hidden
dtype, as the loop's index_add_ does.

Swapped in by SquatchServe's worker at load time; nothing in transformers
is edited. Ideas only (no code) from llama.cpp's MoE implementation (MIT):
gathering the chosen experts per token instead of looping over experts.
"""
import os
import types

import torch
import torch.nn.functional as F

# "batched" (default) | "eager" (transformers' own loop, for comparison)
ENV_SWITCH = "SQUATCHSERVE_QWEN4_EXPERTS"
EXPERT_CLASS_NAMES = ("Qwen4MoeTextExperts",)

# At or below this many tokens, gather the chosen experts' weights; above it,
# run all experts densely. Gathering copies tokens * top_k experts' weights,
# dense reads all num_experts once: for Qwen4 (256 experts, top 8) the copy
# is cheaper up to roughly 10 tokens.
GATHER_MAX_TOKENS = 8
# Tokens per chunk on the dense path: bounds the [experts, chunk, dim]
# intermediates (Qwen4: about 2 MiB per token, so ~0.5 GiB per chunk).
DENSE_CHUNK_TOKENS = 256


def _sorted_choices(top_k_index, top_k_weights):
    """Each token's chosen experts in ascending expert order (the order the
    plain loop adds them in), with their routing weights."""
    order = torch.argsort(top_k_index, dim=-1)
    return torch.gather(top_k_index, -1, order), torch.gather(top_k_weights, -1, order)


def _weighted_sum(contrib, weights, out_dtype):
    """contrib [T, K, H] (slot order = ascending expert), weights [T, K].
    Adds slot by slot in out_dtype, like index_add_ into a zeroed tensor.
    The loop is over the fixed top-k slots, never over chosen experts."""
    contrib = (contrib * weights.unsqueeze(-1)).to(out_dtype)  # same promotion as the loop
    acc = contrib[:, 0]
    for k in range(1, contrib.shape[1]):
        acc = acc + contrib[:, k]
    return acc


def _gather_path(self, x, idx, w):
    """Few tokens: x [T, H], idx/w [T, K] (sorted)."""
    t, k = idx.shape
    flat = idx.reshape(-1)
    gate_up_w = self.gate_up_proj.index_select(0, flat)          # [T*K, 2I, H]
    down_w = self.down_proj.index_select(0, flat)                # [T*K, H, I]
    xs = x.repeat_interleave(k, dim=0).unsqueeze(1)              # [T*K, 1, H]
    gate, up = torch.bmm(xs, gate_up_w.transpose(1, 2)).chunk(2, dim=-1)
    h = self.act_fn(gate) * up                                   # [T*K, 1, I]
    out = torch.bmm(h, down_w.transpose(1, 2))                   # [T*K, 1, H]
    return _weighted_sum(out.view(t, k, -1), w, x.dtype)


def _dense_path(self, x, idx, w):
    """Many tokens: every token through every expert, then keep the chosen."""
    e, two_i, hid = self.gate_up_proj.shape
    # All experts' gate/up weights as one [E*2I, H] matrix: one plain matmul
    gate_up_all = self.gate_up_proj.reshape(e * two_i, hid)
    results = []
    for start in range(0, x.shape[0], DENSE_CHUNK_TOKENS):
        xc = x[start:start + DENSE_CHUNK_TOKENS]                  # [C, H]
        ic, wc = idx[start:start + DENSE_CHUNK_TOKENS], w[start:start + DENSE_CHUNK_TOKENS]
        c = xc.shape[0]
        gu = F.linear(xc, gate_up_all).view(c, e, two_i).transpose(0, 1)  # [E, C, 2I]
        gate, up = gu.chunk(2, dim=-1)
        h = self.act_fn(gate) * up                               # [E, C, I]
        out = torch.matmul(h, self.down_proj.transpose(1, 2))    # [E, C, H]
        tok = torch.arange(c, device=x.device).unsqueeze(1).expand_as(ic)
        chosen = out[ic, tok]                                    # [C, K, H]
        results.append(_weighted_sum(chosen, wc, x.dtype))
    return torch.cat(results, dim=0)


def batched_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Drop-in for Qwen4MoeTextExperts.forward: hidden_states [T, H],
    top_k_index / top_k_weights [T, K]; returns [T, H]."""
    if hidden_states.shape[0] == 0:
        return torch.zeros_like(hidden_states)
    idx, w = _sorted_choices(top_k_index, top_k_weights)
    if hidden_states.shape[0] <= GATHER_MAX_TOKENS:
        return _gather_path(self, hidden_states, idx, w)
    return _dense_path(self, hidden_states, idx, w)


_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_supported(module) -> bool:
    gu, dn = getattr(module, "gate_up_proj", None), getattr(module, "down_proj", None)
    if not (isinstance(gu, torch.Tensor) and isinstance(dn, torch.Tensor)):
        return False
    # Plain concatenated [gate; up] layout only, as transformers' decorator records it
    if (getattr(module, "_is_expert_parallel", False) or getattr(module, "is_transposed", False)
            or not getattr(module, "is_concatenated", True)):
        return False
    # accelerate offload hooks live in the instance forward: never replace them
    if hasattr(module, "_hf_hook"):
        return False
    if gu.dim() != 3 or dn.dim() != 3 or gu.dtype != dn.dtype or gu.dtype not in _DTYPES:
        return False
    # Non-contiguous weights would make the dense path copy them on every call
    if not (gu.is_contiguous() and dn.is_contiguous()):
        return False
    e, two_i, h = gu.shape
    return two_i % 2 == 0 and dn.shape == (e, h, two_i // 2) and hasattr(module, "act_fn")


# "hip" = batched plus SquatchServe's fused kernel for one-token steps
# (qwen4_experts_hip; the worker installs it and falls back to batched)
MODES = ("batched", "eager", "hip")


def selected_mode(mode=None, environ=os.environ) -> str:
    """The switch's value; empty or unset means the default ("batched").
    Raises ValueError for anything else (checked before loading a model)."""
    mode = (mode or environ.get(ENV_SWITCH, "") or "batched").strip().lower() or "batched"
    if mode not in MODES:
        raise ValueError(f"{ENV_SWITCH}={mode!r}: expected one of {', '.join(MODES)}")
    return mode


def install(model, mode=None) -> int:
    """Swap the batched forward into every supported Qwen4 experts module.
    Returns how many were swapped (0 if switched off or none found)."""
    if selected_mode(mode) == "eager":
        return 0
    # "hip" also uses the batched path here (for prompts); the kernel itself
    # is installed by qwen4_experts_hip
    if not isinstance(model, torch.nn.Module):
        return 0
    swapped = 0
    for module in model.modules():
        # transformers' own class only, never a model's remote-code lookalike
        cls = type(module)
        if (cls.__name__ in EXPERT_CLASS_NAMES and cls.__module__.startswith("transformers.")
                and _is_supported(module)):
            module.forward = types.MethodType(batched_experts_forward, module)
            module._squatch_experts = "batched"
            swapped += 1
    return swapped


def uninstall(model) -> int:
    """Back to the class's own forward (transformers' dispatch)."""
    restored = 0
    for module in model.modules():
        # Only what we swapped in (never accelerate's or anyone else's forward)
        if getattr(module, "_squatch_experts", None) and "forward" in module.__dict__:
            del module.forward
            del module._squatch_experts
            restored += 1
    return restored
