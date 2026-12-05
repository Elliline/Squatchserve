"""Step 2: SquatchServe's own fused HIP kernel for the Qwen4 MoE decode step
(one token): router softmax + top-k, the chosen experts' matmuls and the
weighted sum in two GPU launches per layer (csrc/qwen4_moe_decode.hip).

Opt-in with SQUATCHSERVE_QWEN4_EXPERTS=hip. Prompts (more than one token)
still go through qwen4_experts' batched path. The extension is built with
the hipcc already on the machine on first use, into build/ inside the repo.

Fedora installs ROCm under /usr, so torch would pass `-isystem /usr/include`
to the compiler, which breaks libstdc++'s `#include_next <math.h>`. The
build therefore points ROCM_HOME at a small folder in build/ that holds only
a link to /usr/bin/hipcc and an empty include folder; the HIP headers are
still found in their normal place.
"""
import os
import stat
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

import qwen4_experts

REPO = Path(__file__).resolve().parent
SOURCE = REPO / "csrc" / "qwen4_moe_decode.hip"
BUILD = REPO / "build" / "qwen4_moe_decode"
BLOCK_CLASS_NAMES = ("Qwen4MoeTextSparseMoeBlock",)
HIPCC = Path("/usr/bin/hipcc")
STALE_LOCK_SECONDS = 600

_ext = None


def _rocm_home_shim() -> Path:
    shim = BUILD / "rocm_home"
    (shim / "bin").mkdir(parents=True, exist_ok=True)
    (shim / "include").mkdir(exist_ok=True)
    link = shim / "bin" / "hipcc"
    if not (link.is_symlink() and os.readlink(link) == str(HIPCC)):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(HIPCC)
    return shim


def load_extension():
    """Build (first time) and import the kernel. Raises on failure."""
    global _ext
    if _ext is not None:
        return _ext
    if not torch.version.hip:
        raise RuntimeError("HIP kernel needs a ROCm build of torch")
    if not HIPCC.is_file():
        raise RuntimeError(f"{HIPCC} not found")
    for d in (BUILD.parent, BUILD):  # 0755 whatever the umask (Fedora's is 002)
        d.mkdir(mode=0o755, exist_ok=True)
    # Our own build folders only: real folders (not links), owned by us, not
    # writable by others
    for d in (BUILD.parent, BUILD):
        st = d.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
            raise RuntimeError(f"{d} must be a folder owned by you and not group/world-writable")
    # A build killed half-way leaves torch's lock behind, and every later
    # load would wait on it forever
    lock = BUILD / "lock"
    try:
        if time.time() - lock.lstat().st_mtime > STALE_LOCK_SECONDS:
            print(f"Removing stale build lock {lock}", file=sys.stderr, flush=True)
            lock.unlink(missing_ok=True)
    except FileNotFoundError:
        pass  # no lock, or another build just finished
    if not (BUILD / "squatch_qwen4_moe_decode.so").exists():
        print("Building SquatchServe's HIP expert kernel (first run, about half a minute)...",
              file=sys.stderr, flush=True)
    from torch.utils import cpp_extension
    env_keys = ("ROCM_HOME", "PYTORCH_ROCM_ARCH")
    saved = {k: os.environ.get(k) for k in env_keys}
    os.environ["ROCM_HOME"] = str(_rocm_home_shim())
    os.environ["PYTORCH_ROCM_ARCH"] = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    old_home = cpp_extension.ROCM_HOME
    cpp_extension.ROCM_HOME = os.environ["ROCM_HOME"]
    try:
        _ext = cpp_extension.load(name="squatch_qwen4_moe_decode", sources=[str(SOURCE)],
                                  build_directory=str(BUILD), extra_cuda_cflags=["-O3"],
                                  verbose=False)
    finally:
        cpp_extension.ROCM_HOME = old_home
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return _ext


def _block_supported(block) -> bool:
    ex, gate = getattr(block, "experts", None), getattr(block, "gate", None)
    if ex is None or gate is None or not qwen4_experts._is_supported(ex):
        return False
    gu, dn = ex.gate_up_proj, ex.down_proj
    e, two_i, h = gu.shape
    act = getattr(ex.config, "hidden_act", None) if hasattr(ex, "config") else None
    aligned = gu.data_ptr() % 16 == 0 and dn.data_ptr() % 16 == 0
    return (gu.dtype == torch.bfloat16 and dn.dtype == torch.bfloat16 and gu.is_contiguous()
            and dn.is_contiguous() and gu.is_cuda and aligned and h % 256 == 0 and (two_i // 2) % 256 == 0
            and gate.weight.dtype == torch.bfloat16
            and e <= 1024 and 1 <= getattr(gate, "top_k", 0) <= 32
            and getattr(gate, "weight", None) is not None and gate.weight.shape == (e, h)
            and act == "silu" and not hasattr(block, "_hf_hook") and not hasattr(gate, "_hf_hook"))


def hip_moe_block_forward(self, hidden_states):
    """Qwen4MoeTextSparseMoeBlock.forward with the routed experts done by the
    fused kernel when there is exactly one token; otherwise the class's own
    forward (whose experts use qwen4_experts' batched path).
    Note: on one-token steps the router module itself isn't called, so
    output_router_logits recording (off in SquatchServe) would miss them."""
    b, s, h = hidden_states.shape
    if b * s != 1 or hidden_states.dtype != torch.bfloat16:
        return type(self).forward(self, hidden_states)
    x = hidden_states.reshape(1, h).contiguous()
    shared = self.shared_expert(x)
    router_logits = F.linear(x, self.gate.weight)  # as the router computes them
    routed = _ext.moe_decode(x, router_logits.contiguous(), self.experts.gate_up_proj,
                             self.experts.down_proj, int(self.gate.top_k), bool(self.gate.norm_topk_prob))
    shared = F.sigmoid(self.shared_expert_gate(x)) * shared
    return (routed + shared).reshape(b, s, h)


def install(model) -> int:
    """Batched experts everywhere, plus the fused kernel for one-token steps
    in every supported Qwen4 MoE block. Returns the number of blocks given
    the kernel; raises if the kernel can't be built."""
    if not isinstance(model, torch.nn.Module):
        return 0
    load_extension()
    qwen4_experts.install(model, mode="batched")
    swapped = 0
    for module in model.modules():
        cls = type(module)
        if (cls.__name__ in BLOCK_CLASS_NAMES and cls.__module__.startswith("transformers.")
                and _block_supported(module)):
            module.forward = types.MethodType(hip_moe_block_forward, module)
            module._squatch_experts = "hip"
            swapped += 1
    return swapped


def uninstall(model) -> int:
    restored = 0
    for module in model.modules():
        if getattr(module, "_squatch_experts", None) == "hip" and "forward" in module.__dict__:
            del module.forward
            del module._squatch_experts
            restored += 1
    qwen4_experts.uninstall(model)
    return restored
