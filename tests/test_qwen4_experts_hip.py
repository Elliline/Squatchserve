"""SquatchServe's fused HIP decode kernel against transformers' plain loop
(GPU + hipcc only; the first run builds the extension into build/)."""
from pathlib import Path

import pytest
import torch

import qwen4_experts_hip
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.version.hip and Path("/usr/bin/hipcc").is_file()),
    reason="needs a ROCm GPU and hipcc")

H = I = 256


def block(norm_topk=False, seed=0, hidden=H, inter=I, experts=16, top_k=4):
    cfg = Qwen4MoeTextConfig(hidden_size=hidden, moe_intermediate_size=inter, shared_expert_intermediate_size=inter,
                             num_experts=experts, num_experts_per_tok=top_k, hidden_act="silu",
                             norm_topk_prob=norm_topk)
    cfg._experts_implementation = "eager"
    torch.manual_seed(seed)
    blk = Qwen4MoeTextSparseMoeBlock(cfg).to(torch.bfloat16).cuda().eval()
    with torch.no_grad():
        for p in blk.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    return blk


@pytest.mark.parametrize("norm_topk", [False, True])
def test_hip_one_token_matches_plain_loop(norm_topk):
    blk = block(norm_topk)
    identical = 0
    for _ in range(50):
        x = torch.randn(1, 1, H, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            ref = blk(x)
            assert qwen4_experts_hip.install(blk) == 1
            got = blk(x)
            qwen4_experts_hip.uninstall(blk)
        # fp32 sums in a different order: at most a bf16 step or so apart
        torch.testing.assert_close(got.float(), ref.float(), rtol=1e-2, atol=5e-2)
        identical += torch.equal(got, ref)
    assert identical >= 35  # most outputs bit-identical


def test_hip_many_tokens_use_batched_path():
    blk = block()
    x = torch.randn(1, 5, H, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref = blk(x)
        qwen4_experts_hip.install(blk)
        assert blk.experts._squatch_experts == "batched"
        got = blk(x)
        qwen4_experts_hip.uninstall(blk)
    torch.testing.assert_close(got.float(), ref.float(), rtol=1e-2, atol=5e-2)
    assert "forward" not in blk.__dict__ and "forward" not in blk.experts.__dict__


def test_hip_rejects_bad_inputs():
    ext = qwen4_experts_hip.load_extension()
    blk = block()
    x = torch.randn(1, H, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(1, 16, device="cuda", dtype=torch.bfloat16)
    gu, dn = blk.experts.gate_up_proj, blk.experts.down_proj
    with pytest.raises(RuntimeError):
        ext.moe_decode(x.float(), logits, gu, dn, 4, False)       # wrong dtype
    with pytest.raises(RuntimeError):
        ext.moe_decode(x, logits, gu, dn, 33, False)              # top_k too big
    with pytest.raises(RuntimeError):
        ext.moe_decode(torch.randn(2, H, device="cuda", dtype=torch.bfloat16), logits, gu, dn, 4, False)



@pytest.mark.parametrize("hidden,inter,experts,top_k", [
    (2048, 512, 256, 8),   # Qwen4-35B-A3B's own sizes
    (1024, 256, 320, 8),   # more experts than threads per block
])
def test_hip_real_sizes_as_accurate_as_plain_loop(hidden, inter, experts, top_k):
    """At real sizes the kernel's fp32 sums run in a different order from
    rocBLAS's, so bf16 roundings differ from the plain loop now and then.
    What matters is that it is as close to the exact (float64) answer."""
    import copy
    blk = block(hidden=hidden, inter=inter, experts=experts, top_k=top_k)
    exact_blk = copy.deepcopy(blk).double()
    loop_err, hip_err = [], []
    for _ in range(20):
        x = torch.randn(1, 1, hidden, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            exact = exact_blk(x.double())
            ref = blk(x)
            assert qwen4_experts_hip.install(blk) == 1
            got = blk(x)
            qwen4_experts_hip.uninstall(blk)
        loop_err.append((ref.double() - exact).abs().mean().item())
        hip_err.append((got.double() - exact).abs().mean().item())
        # and never far from the loop (same experts chosen, same arithmetic)
        assert (got.float() - ref.float()).abs().mean().item() < 0.02 * ref.float().abs().mean().item()
    assert sum(hip_err) <= 1.05 * sum(loop_err)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_hip_survives_nan_and_inf(bad):
    """Non-finite hidden states: NaN/garbage out like the plain loop, but no
    out-of-range expert index (that would fault the GPU and kill the process)."""
    blk = block()
    x = torch.randn(1, 1, H, device="cuda", dtype=torch.bfloat16)
    x[0, 0, 3] = bad
    qwen4_experts_hip.install(blk)
    try:
        with torch.no_grad():
            got = blk(x)
        torch.cuda.synchronize()
    finally:
        qwen4_experts_hip.uninstall(blk)
    assert got.shape == (1, 1, H)
    # and the GPU still works afterwards
    assert torch.ones(4, device="cuda").sum().item() == 4.0


def test_hip_kernel_picks_valid_experts_for_all_nan_logits():
    ext = qwen4_experts_hip.load_extension()
    blk = block()
    x = torch.randn(1, H, device="cuda", dtype=torch.bfloat16)
    logits = torch.full((1, 16), float("nan"), device="cuda", dtype=torch.bfloat16)
    out = ext.moe_decode(x, logits, blk.experts.gate_up_proj, blk.experts.down_proj, 4, False)
    torch.cuda.synchronize()
    assert out.shape == (1, H)


def test_hip_block_never_syncs():
    blk = block()
    x = torch.randn(1, 1, H, device="cuda", dtype=torch.bfloat16)
    qwen4_experts_hip.install(blk)
    with torch.no_grad():
        blk(x)  # first call outside the check (lazy set-up)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.no_grad():
            blk(x)
    finally:
        torch.cuda.set_sync_debug_mode("default")
        qwen4_experts_hip.uninstall(blk)
    torch.cuda.synchronize()


def test_misaligned_weights_rejected():
    ext = qwen4_experts_hip.load_extension()
    blk = block()
    gu = blk.experts.gate_up_proj
    storage = torch.empty(gu.numel() + 1, device="cuda", dtype=torch.bfloat16)
    shifted = storage[1:].view_as(gu)  # 2-byte offset: not 16-byte aligned
    x = torch.randn(1, H, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(1, 16, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        ext.moe_decode(x, logits, shifted, blk.experts.down_proj, 4, False)
