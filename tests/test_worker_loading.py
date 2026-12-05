"""
Worker loading choices (dtype, FP8 checkpoints) and the chat "think" switch.
transformers is faked, so no model is loaded.

Run:  ./venv/bin/python -m pytest tests -v
"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import worker  # noqa: E402


FP8_CONFIG = {
    "model_type": "qwen4_moe",
    "text_config": {"dtype": "bfloat16"},
    "quantization_config": {
        "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128],
        "modules_to_not_convert": ["lm_head", "model.language_model.embed_tokens"],
        "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
    },
}


def _fake_loader(monkeypatch):
    calls = {}

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["model"] = kw
            return FakeModel()

        def eval(self):
            pass

    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    return calls


@pytest.mark.parametrize("config, bf16_ok, expected", [
    ({"torch_dtype": "bfloat16"}, True, torch.bfloat16),
    ({"dtype": "bfloat16"}, True, torch.bfloat16),
    ({"text_config": {"dtype": "bfloat16"}}, True, torch.bfloat16),
    ({"torch_dtype": "bfloat16"}, False, torch.float16),   # GPU without bf16
    ({"torch_dtype": "float16"}, True, torch.float16),     # fp16 models stay fp16
    ({}, True, torch.float16),                             # unknown: as before
])
def test_choose_dtype(monkeypatch, config, bf16_ok, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16_ok)
    assert worker.choose_dtype(config) == expected


def test_fp8_checkpoint_is_converted_while_loading_keeping_its_settings():
    q = worker.fp8_dequantize_config(FP8_CONFIG)
    assert q.dequantize is True
    # The checkpoint's own lists must survive: transformers replaces them with ours
    assert q.modules_to_not_convert == ["lm_head", "model.language_model.embed_tokens"]
    assert q.modules_to_convert == ["ple.ple_embedding.ngram_embedding"]
    assert list(q.weight_block_size) == [128, 128]
    assert q.get_loading_attributes()["modules_to_not_convert"] == q.modules_to_not_convert


@pytest.mark.parametrize("config", [{}, {"quantization_config": {"quant_method": "awq"}},
                                    {"quantization_config": "fp8"}])
def test_non_fp8_models_get_no_quantization_override(config):
    assert worker.fp8_dequantize_config(config) is None


def test_worker_passes_fp8_and_dtype_to_transformers(monkeypatch, tmp_path):
    calls = _fake_loader(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    (tmp_path / "config.json").write_text(json.dumps(FP8_CONFIG))
    worker.ModelWorker(str(tmp_path))._load_transformers()
    kw = calls["model"]
    assert kw["dtype"] == torch.bfloat16
    assert kw["quantization_config"].dequantize is True
    assert kw["trust_remote_code"] is False


def test_worker_plain_model_unchanged(monkeypatch, tmp_path):
    calls = _fake_loader(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert "quantization_config" not in calls["model"]
    assert calls["model"]["dtype"] == torch.float16


class _TemplateTok:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kw):
        self.calls.append(kw)
        return {"input_ids": "IDS", "attention_mask": "MASK"}


@pytest.mark.parametrize("think, expected", [(None, None), (False, False), (True, True)])
def test_chat_passes_think_to_template_and_generates_from_its_tokens(monkeypatch, think, expected):
    w = worker.ModelWorker("/x")
    w.tokenizer = _TemplateTok()
    seen = {}

    def fake_generate(prompt, max_tokens, temperature, stream, stop, inputs=None):
        seen["prompt"], seen["inputs"] = prompt, inputs
        yield {"token": "ok", "done": True}

    monkeypatch.setattr(w, "_generate_transformers", fake_generate)
    out = list(w.chat([{"role": "user", "content": "hi"}], think=think))
    assert out == [{"token": "ok", "done": True}]
    kw = w.tokenizer.calls[0]
    assert kw.get("enable_thinking") == expected
    assert ("enable_thinking" in kw) == (think is not None)
    assert kw["tokenize"] is True and kw["return_dict"] is True
    assert seen == {"prompt": None, "inputs": {"input_ids": "IDS", "attention_mask": "MASK"}}


def test_generate_moves_given_inputs_to_model_device(monkeypatch):
    """Inputs from the chat template are moved to the model's device and
    passed to generate() as they are (not re-tokenized)."""
    import contextlib
    w = worker.ModelWorker("/x")

    class Stop(Exception):
        pass

    class T:
        def __init__(self, name):
            self.name = name

        def to(self, device):
            return f"{self.name}@{device}"

    seen = {}

    class M:
        device = "gpu0"

        def generate(self, **kw):
            seen.update(kw)
            raise Stop

    class Tok:
        pad_token_id = 0

        def __call__(self, *a, **k):
            raise AssertionError("must not re-tokenize")

    w.model, w.tokenizer = M(), Tok()
    monkeypatch.setattr(worker.torch, "no_grad", contextlib.nullcontext)
    with pytest.raises(Stop):
        list(w._generate_transformers(None, 5, 0, False, None,
                                      inputs={"input_ids": T("ids"), "attention_mask": T("mask")}))
    assert seen["input_ids"] == "ids@gpu0" and seen["attention_mask"] == "mask@gpu0"


def test_server_passes_think_to_worker():
    import server
    assert "think" in server.ChatRequest.model_fields
    assert server.ChatRequest(model="m", messages=[]).think is None



def test_worker_turns_off_tiktoken_shared_cache():
    import os
    assert os.environ["TIKTOKEN_CACHE_DIR"] == ""


# --- Review follow-ups ---

def test_mxfp8_is_also_converted_while_loading():
    cfg = {"quantization_config": {**FP8_CONFIG["quantization_config"], "quant_method": "mxfp8"}}
    assert worker.fp8_dequantize_config(cfg).dequantize is True


def test_fp8_config_accepts_extra_checkpoint_fields():
    cfg = {"quantization_config": {**FP8_CONFIG["quantization_config"],
                                   "weight_per_tensor": False, "act_per_tensor": False}}
    assert worker.fp8_dequantize_config(cfg).dequantize is True


def test_choose_dtype_without_gpu_is_fp16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert worker.choose_dtype({"torch_dtype": "bfloat16"}) == torch.float16


def test_tokenizer_without_chat_template_uses_plain_prompt(monkeypatch):
    from transformers import PreTrainedTokenizerBase

    class NoTemplate(PreTrainedTokenizerBase):
        chat_template = None

        def __init__(self):
            pass

    w = worker.ModelWorker("/x")
    w.tokenizer = NoTemplate()
    seen = {}

    def fake_generate(prompt, *a, **k):
        seen["prompt"] = prompt
        yield {"token": "", "done": True}

    monkeypatch.setattr(w, "generate", fake_generate)
    list(w.chat([{"role": "user", "content": "hi"}]))
    assert seen["prompt"] == "User: hi\n\nAssistant:"


def test_generation_error_ends_the_stream_with_an_error(monkeypatch):
    w = worker.ModelWorker("/x")

    class M:
        device = "cpu"

        def generate(self, **kw):
            raise RuntimeError("HIP out of memory (simulated)")

    class Tok:
        pad_token_id = 0

        def decode(self, *a, **k):
            return ""

    w.model, w.tokenizer = M(), Tok()
    gen = w._generate_transformers(None, 5, 0, True, None,
                                   inputs={"input_ids": torch.tensor([[1, 2]])})
    with pytest.raises(RuntimeError, match="out of memory"):
        list(gen)


def test_server_sends_think_to_worker(monkeypatch, tmp_path):
    import server
    from fastapi.testclient import TestClient

    sent = []

    class FakeWorker:
        is_alive = True

        def touch(self):
            pass

        async def send_command(self, cmd):
            sent.append(cmd)
            return {"token": "ok", "done": True}

    monkeypatch.setattr(server, "loaded_models", {"m": FakeWorker()})
    client = TestClient(server.app, base_url="http://localhost")
    for think, expected in ((False, False), (None, None)):
        body = {"model": "m", "messages": [], "stream": False}
        if think is not None:
            body["think"] = think
        assert client.post("/api/chat", json=body).status_code == 200
        assert sent[-1]["think"] is expected


def test_worker_stderr_flood_does_not_hang_start(tmp_path, monkeypatch):
    """A worker that writes far more than a pipe holds (64 KB) to stderr
    before it is ready must still start; its last stderr lines are kept."""
    import asyncio
    import server
    script = tmp_path / "chatty_worker.py"
    script.write_text(
        "import sys, json\n"
        "for i in range(4000):\n"
        "    sys.stderr.write(f'loading shard {i} ' + 'x' * 60 + '\\n')\n"
        "sys.stderr.buffer.write(b'bad byte \\xff here\\n')\n"
        "sys.stderr.flush()\n"
        "print(json.dumps({'status': 'ready'}), flush=True)\n"
        "sys.stdin.readline()\n")
    w = server.WorkerProcess("chatty", str(tmp_path))
    monkeypatch.setattr(w, "build_command", lambda: [sys.executable, str(script)])

    async def go():
        await asyncio.wait_for(w.start(), timeout=20)
        await w.stop()

    asyncio.run(go())
    w._stderr_thread.join(5)
    assert any("bad byte" in line for line in w.stderr_tail)
    assert any("loading shard 3999" in line for line in w.stderr_tail)



def test_stream_ends_even_if_the_streamer_cannot_flush(monkeypatch):
    """generate failing inside the streamer (e.g. a token that can't be
    decoded) makes streamer.end() fail too; the stream must still end."""
    w = worker.ModelWorker("/x")

    class Tok:
        pad_token_id = 0

        def decode(self, *a, **k):
            raise ValueError("undecodable token (simulated)")

    class M:
        device = "cpu"

        def generate(self, streamer=None, **kw):
            streamer.put(torch.tensor([[5]]))  # prompt (skipped)
            streamer.put(torch.tensor([7]))    # decode raises

    w.model, w.tokenizer = M(), Tok()
    gen = w._generate_transformers(None, 5, 0, True, None, inputs={"input_ids": torch.tensor([[5]])})
    with pytest.raises(RuntimeError, match="undecodable"):
        list(gen)



def _tokenizer_loader(monkeypatch, fail_main):
    calls = []

    class Tok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            calls.append(kw)
            if fail_main and "subfolder" not in kw:
                raise ImportError("This modeling file requires the following packages that were "
                                  "not found in your environment: xgrammar")
            return Tok()

    monkeypatch.setattr(worker, "AutoTokenizer", Tok)
    return calls


def test_tokenizer_falls_back_to_compat_without_model_code(monkeypatch, tmp_path):
    calls = _tokenizer_loader(monkeypatch, fail_main=True)
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer_config.json").write_text("{}")
    tok = worker.ModelWorker(str(tmp_path), trust_remote_code=True)._load_tokenizer()
    assert calls[0] == {"trust_remote_code": True}
    assert calls[1] == {"subfolder": "tokenizer-compat", "trust_remote_code": False}
    assert tok.sanitize_control_tokens is True


def test_tokenizer_error_kept_when_no_compat_folder(monkeypatch, tmp_path):
    _tokenizer_loader(monkeypatch, fail_main=True)
    with pytest.raises(ImportError):
        worker.ModelWorker(str(tmp_path), trust_remote_code=True)._load_tokenizer()


def test_main_tokenizer_used_when_it_loads(monkeypatch, tmp_path):
    calls = _tokenizer_loader(monkeypatch, fail_main=False)
    (tmp_path / "tokenizer-compat").mkdir()
    (tmp_path / "tokenizer-compat" / "tokenizer_config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_tokenizer()
    assert calls == [{"trust_remote_code": False}]



@pytest.mark.parametrize("shared", [True, False])
def test_allocator_warmup_skipped_only_on_shared_memory_gpus(monkeypatch, tmp_path, shared):
    import transformers.modeling_utils as mu
    original = mu.caching_allocator_warmup
    seen = {}

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            seen["warmup_is_original"] = mu.caching_allocator_warmup is original
            return FakeModel()

        def eval(self):
            pass

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: shared)
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert seen["warmup_is_original"] is (not shared)
    assert mu.caching_allocator_warmup is original  # restored afterwards


def _count_empty_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(worker.torch.cuda, "empty_cache", lambda: calls.append(1))
    return calls


@pytest.mark.parametrize("fails", [False, True])
def test_spare_gpu_cache_returned_after_load_on_shared_memory(monkeypatch, fails):
    calls = _count_empty_cache(monkeypatch)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: True)
    import transformers.modeling_utils as mu
    original = mu.caching_allocator_warmup
    if fails:
        with pytest.raises(ValueError):
            with worker._low_peak_load_on_shared_memory():
                assert mu.caching_allocator_warmup is not original
                raise ValueError("load failed")
        assert mu.caching_allocator_warmup is original
    else:
        with worker._low_peak_load_on_shared_memory():
            pass
    assert calls == [1]


def test_discrete_gpu_untouched(monkeypatch):
    calls = _count_empty_cache(monkeypatch)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: False)
    with worker._low_peak_load_on_shared_memory():
        pass
    assert calls == []


@pytest.mark.parametrize("supported", [True, False])
def test_experts_fall_back_to_eager_without_grouped_mm(monkeypatch, tmp_path, supported):
    seen = {}

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            seen.update(kw)
            return FakeModel()

        def eval(self):
            pass

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: False)
    monkeypatch.setattr(worker, "grouped_mm_supported", lambda: supported)
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert ("experts_implementation" in seen) is (not supported)
    if not supported:
        assert seen["experts_implementation"] == "eager"


def test_grouped_mm_probe_reports_failure(monkeypatch):
    monkeypatch.setattr(worker.torch.cuda, "is_available", lambda: True)

    monkeypatch.setattr(worker.torch, "zeros", lambda *a, **k: None)
    monkeypatch.setattr(worker.torch, "tensor", lambda *a, **k: None)
    monkeypatch.setattr(worker.torch.cuda, "synchronize", lambda: None)
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("grouped gemm is not supported on ROCM")

    monkeypatch.setattr(worker.torch, "_grouped_mm", boom)
    assert worker.grouped_mm_supported() is False
    assert calls == [1]
    monkeypatch.setattr(worker.torch, "_grouped_mm", lambda *a, **k: None)
    assert worker.grouped_mm_supported() is True


@pytest.mark.parametrize("grouped", [True, False])
def test_batched_experts_installed_only_with_plain_loop(monkeypatch, tmp_path, grouped):
    installed = []

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            return FakeModel()

        def eval(self):
            pass

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: False)
    monkeypatch.setattr(worker, "grouped_mm_supported", lambda: grouped)
    monkeypatch.setattr(worker.qwen4_experts, "install", lambda m, mode=None: installed.append(m) or 40)
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert len(installed) == (0 if grouped else 1)


def test_hip_mode_falls_back_to_batched_when_kernel_fails(monkeypatch, tmp_path):
    import sys as _sys
    import types as _types
    calls = []

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            return FakeModel()

        def eval(self):
            pass

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    def broken_install(model):
        raise RuntimeError("hipcc failed")

    monkeypatch.setitem(_sys.modules, "qwen4_experts_hip", _types.SimpleNamespace(install=broken_install))
    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "gpu_shares_system_memory", lambda: False)
    monkeypatch.setattr(worker, "grouped_mm_supported", lambda: False)
    monkeypatch.setattr(worker.qwen4_experts, "install", lambda m, mode=None: calls.append(mode) or 1)
    monkeypatch.setenv(worker.qwen4_experts.ENV_SWITCH, "hip")
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert calls == ["batched"]


def test_bad_experts_switch_fails_before_loading(monkeypatch, tmp_path):
    loaded = []

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            loaded.append(1)
            return FakeModel()

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            return FakeTok()

    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setenv(worker.qwen4_experts.ENV_SWITCH, "bogus")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        worker.ModelWorker(str(tmp_path))._load_transformers()
    assert loaded == []
