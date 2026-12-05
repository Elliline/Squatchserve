"""Batched Qwen4 experts (qwen4_experts.py) against transformers' own plain
per-expert loop, on a tiny fake model built from transformers' real Qwen4
expert classes."""
import pytest
import torch

import qwen4_experts
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextExperts,
    Qwen4MoeTextSparseMoeBlock,
)

E, K, H, I = 16, 4, 32, 8


def tiny_config(**overrides):
    cfg = Qwen4MoeTextConfig(hidden_size=H, moe_intermediate_size=I, shared_expert_intermediate_size=I,
                             num_experts=E, num_experts_per_tok=K, hidden_act="silu", **overrides)
    cfg._experts_implementation = "eager"
    return cfg


def tiny_block(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    block = Qwen4MoeTextSparseMoeBlock(tiny_config()).to(dtype)
    with torch.no_grad():
        for p in block.parameters():
            p.copy_(torch.randn_like(p) * 0.2)
    return block.eval()


def run(block, x, batched):
    qwen4_experts.uninstall(block)
    if batched:
        assert qwen4_experts.install(block, mode="batched") == 1
    with torch.no_grad():
        out = block(x)
    qwen4_experts.uninstall(block)
    return out


# Token counts covering: one token (writing), the gather/dense boundary,
# and the dense path across several chunks
TOKEN_COUNTS = [1, 2, qwen4_experts.GATHER_MAX_TOKENS, qwen4_experts.GATHER_MAX_TOKENS + 1, 37]


@pytest.mark.parametrize("tokens", TOKEN_COUNTS)
def test_batched_matches_plain_loop_float32(tokens, monkeypatch):
    monkeypatch.setattr(qwen4_experts, "DENSE_CHUNK_TOKENS", 16)  # several chunks at 37 tokens
    block = tiny_block()
    x = torch.randn(1, tokens, H)
    old, new = run(block, x, False), run(block, x, True)
    assert old.shape == new.shape
    torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("tokens", [1, 37])
def test_batched_close_to_plain_loop_bfloat16(tokens):
    block = tiny_block(torch.bfloat16)
    x = torch.randn(2, tokens, H, dtype=torch.bfloat16)
    old, new = run(block, x, False), run(block, x, True)
    assert new.dtype == torch.bfloat16
    torch.testing.assert_close(new.float(), old.float(), rtol=2e-2, atol=2e-2)


def test_experts_module_direct_with_unsorted_choices():
    torch.manual_seed(1)
    experts = Qwen4MoeTextExperts(tiny_config())
    with torch.no_grad():
        experts.gate_up_proj.normal_(0, 0.2)
        experts.down_proj.normal_(0, 0.2)
    x = torch.randn(5, H)
    idx = torch.tensor([[3, 1, 15, 0], [0, 1, 2, 3], [15, 14, 13, 12], [7, 3, 9, 1], [2, 8, 4, 6]])
    w = torch.rand(5, K)
    with torch.no_grad():
        old = experts(x, idx, w)
        new = qwen4_experts.batched_experts_forward(experts, x, idx, w)
    torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-5)


def test_no_tokens():
    experts = Qwen4MoeTextExperts(tiny_config())
    out = qwen4_experts.batched_experts_forward(
        experts, torch.zeros(0, H), torch.zeros(0, K, dtype=torch.long), torch.zeros(0, K))
    assert out.shape == (0, H)


@pytest.mark.parametrize("tokens", [1, 37])
def test_batched_never_reads_expert_choices_back(tokens, monkeypatch):
    """No .item() / .tolist() / .cpu() / .nonzero() / truth-testing of tensors
    inside the batched path: each of those is a GPU->CPU read-back."""
    block = tiny_block()
    x = torch.randn(1, tokens, H)
    qwen4_experts.install(block, mode="batched")
    experts = block.experts
    _, w, idx = block.gate(x.view(-1, H))  # router runs before the guard

    def forbidden(name):
        def raiser(*a, **k):
            raise AssertionError(f"CPU read-back: Tensor.{name}")
        return raiser

    for name in ("item", "tolist", "cpu", "nonzero", "__bool__", "__int__", "__index__", "numpy"):
        monkeypatch.setattr(torch.Tensor, name, forbidden(name))
    with torch.no_grad():
        experts(x.view(-1, H), idx, w)


def test_plain_loop_does_read_back(monkeypatch):
    """Sanity check for the guard above: the old loop trips it."""
    block = tiny_block()
    x = torch.randn(1, 3, H)
    _, w, idx = block.gate(x.view(-1, H))
    monkeypatch.setattr(torch.Tensor, "nonzero", lambda *a, **k: (_ for _ in ()).throw(AssertionError("nonzero")))
    with pytest.raises(AssertionError):
        with torch.no_grad():
            block.experts(x.view(-1, H), idx, w)


def test_install_switch_and_uninstall(monkeypatch):
    block = tiny_block()
    monkeypatch.setenv(qwen4_experts.ENV_SWITCH, "eager")
    assert qwen4_experts.install(block) == 0
    monkeypatch.setenv(qwen4_experts.ENV_SWITCH, "batched")
    assert qwen4_experts.install(block) == 1
    assert "forward" in block.experts.__dict__
    assert qwen4_experts.uninstall(block) == 1
    assert "forward" not in block.experts.__dict__
    monkeypatch.setenv(qwen4_experts.ENV_SWITCH, "")
    assert qwen4_experts.install(block) == 1  # empty = default
    qwen4_experts.uninstall(block)
    monkeypatch.setenv(qwen4_experts.ENV_SWITCH, "bogus")
    with pytest.raises(ValueError):
        qwen4_experts.install(block)


def test_unsupported_layout_left_alone():
    block = tiny_block()
    block.experts.down_proj = torch.nn.Parameter(torch.zeros(E, I, H))  # wrong orientation
    assert qwen4_experts.install(block, mode="batched") == 0


def test_lookalike_class_outside_transformers_left_alone():
    block = tiny_block()
    fake_cls = type("Qwen4MoeTextExperts", (Qwen4MoeTextExperts,), {"__module__": "remote_code.modeling"})
    block.experts.__class__ = fake_cls
    assert qwen4_experts.install(block, mode="batched") == 0



def test_hooked_noncontiguous_and_odd_layouts_left_alone():
    for tweak in ("hook", "noncontig", "fp8", "parallel", "transposed"):
        block = tiny_block()
        ex = block.experts
        if tweak == "hook":
            ex._hf_hook = object()
        elif tweak == "noncontig":
            ex.gate_up_proj = torch.nn.Parameter(torch.randn(E, H, 2 * I).transpose(1, 2))
        elif tweak == "fp8":
            ex.gate_up_proj = torch.nn.Parameter(ex.gate_up_proj.data.to(torch.float8_e4m3fn), requires_grad=False)
            ex.down_proj = torch.nn.Parameter(ex.down_proj.data.to(torch.float8_e4m3fn), requires_grad=False)
        elif tweak == "parallel":
            ex._is_expert_parallel = True
        elif tweak == "transposed":
            ex.is_transposed = True
        assert qwen4_experts.install(block, mode="batched") == 0, tweak


def test_uninstall_leaves_other_instance_forwards_alone():
    block = tiny_block()
    sentinel = lambda *a, **k: None  # e.g. accelerate's hook wrapper
    block.experts.forward = sentinel
    assert qwen4_experts.uninstall(block) == 0
    assert block.experts.forward is sentinel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("tokens", [1, 37])
def test_no_gpu_sync_on_gpu(tokens):
    """torch's own sync detector: catches read-backs inside C++ ops too."""
    block = tiny_block(torch.bfloat16).cuda()
    x = torch.randn(1, tokens, H, device="cuda", dtype=torch.bfloat16)
    _, w, idx = block.gate(x.view(-1, H))
    qwen4_experts.install(block, mode="batched")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.no_grad():
            block.experts(x.view(-1, H), idx, w)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_sync_detector_catches_the_plain_loop():
    block = tiny_block(torch.bfloat16).cuda()
    x = torch.randn(1, 3, H, device="cuda", dtype=torch.bfloat16)
    _, w, idx = block.gate(x.view(-1, H))
    torch.cuda.set_sync_debug_mode("error")
    try:
        with pytest.raises(RuntimeError):
            with torch.no_grad():
                block.experts(x.view(-1, H), idx, w)
    finally:
        torch.cuda.set_sync_debug_mode("default")
