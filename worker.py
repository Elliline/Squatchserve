#!/usr/bin/env python3
"""
SquatchServe Model Worker
Runs as a subprocess, loads ONE model, handles inference requests.
Kill this process = VRAM fully released.
"""
import contextlib
import os
import sys
import json
import argparse
from pathlib import Path

# Never download "kernels" from the Hugging Face Hub: that is code from
# outside approved_orgs.json. Must be set before transformers is imported.
os.environ["USE_HUB_KERNELS"] = "NO"
# tiktoken (used by some tokenizers, e.g. Qwen4's) otherwise copies vocab
# files into a shared /tmp cache and later trusts whatever it finds there.
# An empty value turns that cache off: vocab is read from the model folder.
os.environ["TIKTOKEN_CACHE_DIR"] = ""

import torch
import qwen4_experts
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread


# Attention settings that use code already installed with torch/transformers.
# Anything else in config.json (a Hub kernel like "org/kernel", or
# flash_attention_* without flash-attn installed) could make transformers
# fetch a kernel from the Hub. USE_HUB_KERNELS=NO above blocks Hub kernels
# in general; this is a second layer for the attention setting.
BUILTIN_ATTENTION = {None, "sdpa", "eager"}


def _config_attention_values(node) -> set:
    """Every attn_implementation value anywhere in a config (incl. nested
    text_config / vision_config)."""
    found = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("attn_implementation", "_attn_implementation"):
                found.add(value if isinstance(value, str) or value is None else repr(value))
            else:
                found |= _config_attention_values(value)
    elif isinstance(node, list):
        for item in node:
            found |= _config_attention_values(item)
    return found


def safe_attention_override(model_path: str):
    """Return "sdpa" if config.json asks for a non-built-in attention
    implementation, else None (let transformers pick sdpa or eager)."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except Exception:
        return None
    asked = _config_attention_values(config) - BUILTIN_ATTENTION
    if asked:
        print(f"config.json asks for attention {sorted(asked)}; using built-in sdpa instead",
              file=sys.stderr, flush=True)
        return "sdpa"
    return None


def _read_config(model_path: str) -> dict:
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
        return config if isinstance(config, dict) else {}
    except Exception:
        return {}


def choose_dtype(config: dict):
    """bfloat16 for models stored in bfloat16 when the GPU supports it
    (fp16 can overflow on them); float16 otherwise, as before."""
    stored = config.get("torch_dtype") or config.get("dtype")
    text = config.get("text_config")
    if not stored and isinstance(text, dict):
        stored = text.get("torch_dtype") or text.get("dtype")
    if stored == "bfloat16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def fp8_dequantize_config(config: dict):
    """For an FP8 checkpoint, a quantization config that converts the FP8
    weights to the load dtype as they are read.

    transformers only runs FP8 maths through a kernel it downloads from the
    Hugging Face Hub (kernels-community/finegrained-fp8), which SquatchServe
    never allows (USE_HUB_KERNELS=NO). Converting while loading needs no
    downloaded code. Big FP8 embedding tables that the checkpoint lists in
    modules_to_convert stay FP8 (transformers rescales the rows it looks up).
    Returns None for any other model."""
    q = config.get("quantization_config")
    # transformers handles "mxfp8" with the same FP8 config and quantizer
    if not (isinstance(q, dict) and q.get("quant_method") in ("fp8", "mxfp8")):
        return None
    from transformers import FineGrainedFP8Config
    # Start from the checkpoint's own settings: the loading attributes passed
    # here (incl. modules_to_not_convert) replace the checkpoint's.
    fields = {k: v for k, v in q.items() if k != "quant_method"}
    return FineGrainedFP8Config(**{**fields, "dequantize": True})


def _has_own_chat_template(tokenizer) -> bool:
    """True for tokenizers that render chats in code (their class overrides
    apply_chat_template, like Qwen4's) rather than with a Jinja template."""
    from transformers import PreTrainedTokenizerBase
    own = getattr(type(tokenizer), "apply_chat_template", None)
    return own is not None and own is not PreTrainedTokenizerBase.apply_chat_template


def gpu_shares_system_memory() -> bool:
    """True on integrated GPUs / APUs (e.g. AMD Strix Halo), where GPU
    memory and ordinary RAM are the same pool."""
    try:
        return torch.cuda.is_available() and bool(torch.cuda.get_device_properties(0).is_integrated)
    except Exception:
        return False


def grouped_mm_supported() -> bool:
    """Whether torch's grouped matmul (transformers' default for MoE
    experts) runs on this GPU. Fedora's ROCm torch 2.9.1 raises "grouped
    gemm is not supported on ROCM" for it. Checked once, on tiny tensors.
    No GPU: True (nothing to decide; transformers handles CPU itself)."""
    try:
        if not torch.cuda.is_available():
            return True
        a = torch.zeros(2, 16, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(1, 16, 16, device="cuda", dtype=torch.bfloat16)
        offs = torch.tensor([2], device="cuda", dtype=torch.int32)
        torch._grouped_mm(a, b, offs=offs)
        torch.cuda.synchronize()  # surface a failure reported late, here
        return True
    except Exception:
        return False


@contextlib.contextmanager
def _low_peak_load_on_shared_memory():
    """Keep memory down when loading on a GPU that shares system RAM (Strix
    Halo: Qwen4-FP8 is 84 GiB of weights in 123 GiB of RAM). Discrete GPUs
    are left alone.

    1. Skip transformers' "caching allocator warmup", which reserves the
       whole model's GPU memory (84.5 GiB for Qwen4-FP8) before reading any
       weights, so every CPU-side buffer loading needs (Qwen4 joins its
       ~20 GB n-gram table on the CPU) comes on top of the full model from
       the first second. Without it, memory fills as weights arrive.
    2. Afterwards, hand back the spare GPU memory PyTorch kept from the
       load's temporary buffers: for Qwen4-FP8, 98 -> 85 GiB held, leaving
       about 35 GiB available while the model runs."""
    if not gpu_shares_system_memory():
        yield
        return
    import transformers.modeling_utils as mu
    original = getattr(mu, "caching_allocator_warmup", None)
    if original is None:  # renamed/removed in some future transformers
        print("transformers has no caching_allocator_warmup; nothing to skip",
              file=sys.stderr, flush=True)
    else:
        mu.caching_allocator_warmup = lambda *args, **kwargs: None
        print("GPU shares system memory: skipping transformers' allocator warmup",
              file=sys.stderr, flush=True)
    try:
        yield
    finally:
        if original is not None:
            mu.caching_allocator_warmup = original
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


class ModelWorker:
    def __init__(self, model_path: str, is_gguf: bool = False, trust_remote_code: bool = False):
        self.model_path = model_path
        self.is_gguf = is_gguf
        # Only True when the server has confirmed the model's org is approved
        self.trust_remote_code = trust_remote_code
        self.model = None
        self.tokenizer = None
        self.llama_model = None

    def load(self):
        """Load the model into GPU memory."""
        if self.is_gguf:
            self._load_gguf()
        else:
            self._load_transformers()
        self._send({"status": "ready", "model": self.model_path})

    def _load_transformers(self):
        """Load HuggingFace transformers model."""
        self._send({"status": "loading", "message": f"Loading {self.model_path}..."})

        self.tokenizer = self._load_tokenizer()

        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = _read_config(self.model_path)
        load_kwargs = dict(
            dtype=choose_dtype(config),
            device_map="auto",
            trust_remote_code=self.trust_remote_code,
        )
        fp8 = fp8_dequantize_config(config)
        if fp8 is not None:
            print("FP8 checkpoint: converting weights while loading (no Hub FP8 kernel)",
                  file=sys.stderr, flush=True)
            load_kwargs["quantization_config"] = fp8
        override = safe_attention_override(self.model_path)
        if override:
            load_kwargs["attn_implementation"] = override
        experts_mode = qwen4_experts.selected_mode()  # bad switch value fails before the long load
        if not grouped_mm_supported():
            # transformers runs MoE experts with torch's grouped matmul by
            # default without checking the GPU supports it; use its built-in
            # plain per-expert loop instead (no effect on non-MoE models)
            print("This GPU has no grouped matmul: running MoE experts with transformers' "
                  "eager implementation", file=sys.stderr, flush=True)
            load_kwargs["experts_implementation"] = "eager"
        if experts_mode != "batched" and "experts_implementation" not in load_kwargs:
            print(f"{qwen4_experts.ENV_SWITCH}={experts_mode}: ignored, this GPU has grouped "
                  "matmul so transformers' own expert path is used", file=sys.stderr, flush=True)
        try:
            with _low_peak_load_on_shared_memory():
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        except ValueError as e:
            # Model doesn't support sdpa: use eager (also built-in) rather than the config's choice
            if not override or "sdpa" not in str(e).lower():
                raise
            load_kwargs["attn_implementation"] = "eager"
            with _low_peak_load_on_shared_memory():
                self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        self.model.eval()
        if load_kwargs.get("experts_implementation") == "eager":
            # No grouped matmul here: replace transformers' per-expert loop
            # (CPU read-back per expert) with SquatchServe's batched experts
            swapped = 0
            if experts_mode == "hip":
                try:
                    import qwen4_experts_hip
                    swapped = qwen4_experts_hip.install(self.model)
                    print(f"HIP expert kernel: swapped into {swapped} MoE blocks (one-token steps)"
                          + ("" if swapped else ": none match its requirements (bf16 Qwen4 MoE blocks, "
                             "sizes multiple of 256, silu); using batched experts"),
                          file=sys.stderr, flush=True)
                except Exception as e:  # build or load failure: batched still works
                    print(f"HIP expert kernel unavailable ({e}); using batched experts",
                          file=sys.stderr, flush=True)
                    experts_mode = "batched"
            swapped = qwen4_experts.install(self.model, mode=experts_mode)
            if swapped:
                print(f"Batched experts: swapped into {swapped} expert layers "
                      f"(set {qwen4_experts.ENV_SWITCH}=eager for the plain loop)",
                      file=sys.stderr, flush=True)

    def _load_tokenizer(self):
        """The model's own tokenizer; if that needs Python packages that
        aren't installed, the conventional one some repos also ship in
        tokenizer-compat/ (Qwen4 does), loaded without any model code.

        Qwen4's own tokenizer imports xgrammar (for SGLang only), which
        needs triton, a GPU compiler whose PyPI build targets NVIDIA: not
        something to install on this ROCm box for an unused code path."""
        try:
            return AutoTokenizer.from_pretrained(self.model_path,
                                                 trust_remote_code=self.trust_remote_code)
        except ImportError as e:
            compat = Path(self.model_path) / "tokenizer-compat"
            if not (compat / "tokenizer_config.json").is_file():
                raise
            print(f"Model's own tokenizer can't load ({e}); using tokenizer-compat/ "
                  f"(no model code)", file=sys.stderr, flush=True)
            tok = AutoTokenizer.from_pretrained(self.model_path, subfolder="tokenizer-compat",
                                                trust_remote_code=False)
            # Chat path only: text in messages that looks like control tokens (<|im_start|>,
            # <think>, ...) stays text instead of becoming the real tokens
            tok.sanitize_control_tokens = True
            return tok

    def _load_gguf(self):
        """Load GGUF model via llama-cpp-python."""
        from llama_cpp import Llama
        self._send({"status": "loading", "message": f"Loading GGUF {self.model_path}..."})

        self.llama_model = Llama(
            model_path=self.model_path,
            n_ctx=4096,
            n_gpu_layers=-1,  # All layers on GPU
            verbose=False
        )

    def _send(self, data: dict):
        """Send JSON response to stdout."""
        print(json.dumps(data), flush=True)

    def _recv(self) -> dict:
        """Receive JSON request from stdin."""
        line = sys.stdin.readline()
        if not line:
            return None
        return json.loads(line.strip())

    def generate(self, prompt: str, max_tokens: int = 512, temperature: float = 0.7,
                 stream: bool = True, stop: list = None):
        """Generate text completion."""
        if self.is_gguf:
            yield from self._generate_gguf(prompt, max_tokens, temperature, stream, stop)
        else:
            yield from self._generate_transformers(prompt, max_tokens, temperature, stream, stop)

    def _generate_transformers(self, prompt: str, max_tokens: int, temperature: float,
                                stream: bool, stop: list, inputs=None):
        """Generate with transformers model, from a text prompt or from
        already-tokenized inputs (input_ids, attention_mask)."""
        if inputs is None:
            inputs = self.tokenizer(prompt, return_tensors="pt")
        if isinstance(inputs, torch.Tensor):
            inputs = {"input_ids": inputs}
        inputs = {k: v.to(self.model.device) for k, v in dict(inputs).items() if hasattr(v, "to")}
        if "input_ids" not in inputs:
            raise ValueError("the tokenizer returned no input_ids tensor for this prompt")

        if stream:
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

            generation_kwargs = {
                **inputs,
                "max_new_tokens": max_tokens,
                "temperature": temperature if temperature > 0 else 1.0,
                "do_sample": temperature > 0,
                "streamer": streamer,
                "pad_token_id": self.tokenizer.pad_token_id,
            }

            failure = []

            def run_generate():
                # If generate fails (e.g. out of memory), end the stream and
                # report it instead of leaving the reader waiting forever
                try:
                    self.model.generate(**generation_kwargs)
                except Exception as e:
                    failure.append(e)
                    try:
                        streamer.end()
                    except Exception:
                        # end() re-decodes cached tokens and can fail the
                        # same way; stop the reader directly instead
                        streamer.text_queue.put(streamer.stop_signal)

            thread = Thread(target=run_generate)
            thread.start()

            full_response = ""
            for text in streamer:
                full_response += text
                # Check stop sequences
                if stop:
                    for s in stop:
                        if s in full_response:
                            idx = full_response.find(s)
                            text = text[:max(0, len(text) - (len(full_response) - idx))]
                            if text:
                                yield {"token": text, "done": False}
                            yield {"token": "", "done": True}
                            return
                yield {"token": text, "done": False}

            thread.join()
            if failure:
                raise RuntimeError(f"generation failed: {failure[0]}") from failure[0]
            yield {"token": "", "done": True}
        else:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature if temperature > 0 else 1.0,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                             skip_special_tokens=True)
            yield {"token": response, "done": True}

    def _generate_gguf(self, prompt: str, max_tokens: int, temperature: float,
                       stream: bool, stop: list):
        """Generate with GGUF model."""
        if stream:
            for output in self.llama_model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop or [],
                stream=True
            ):
                token = output["choices"][0]["text"]
                yield {"token": token, "done": False}
            yield {"token": "", "done": True}
        else:
            output = self.llama_model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=stop or []
            )
            yield {"token": output["choices"][0]["text"], "done": True}

    def chat(self, messages: list, max_tokens: int = 512, temperature: float = 0.7,
             stream: bool = True, think=None):
        """Chat completion - convert messages to prompt and generate."""
        if self.is_gguf:
            # GGUF chat
            yield from self._chat_gguf(messages, max_tokens, temperature, stream)
        else:
            # Build prompt from messages using chat template if available
            if getattr(self.tokenizer, "chat_template", None) or _has_own_chat_template(self.tokenizer):
                # think=True/False switches the model's thinking on/off
                # (Ollama's "think"); None leaves the template's default
                extra = {} if think is None else {"enable_thinking": bool(think)}
                # Tokenize in the template call: some tokenizers (e.g. Qwen4's)
                # only support that, and it avoids re-tokenizing rendered text
                # (which can add a second BOS or split special tokens).
                inputs = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    **extra
                )
                yield from self._generate_transformers(None, max_tokens, temperature, stream,
                                                       None, inputs=inputs)
                return
            else:
                # Fallback: simple format
                prompt = ""
                for msg in messages:
                    role = msg.get("role", "user")
                    content = msg.get("content", "")
                    if role == "system":
                        prompt += f"System: {content}\n\n"
                    elif role == "user":
                        prompt += f"User: {content}\n\n"
                    elif role == "assistant":
                        prompt += f"Assistant: {content}\n\n"
                prompt += "Assistant:"

            yield from self.generate(prompt, max_tokens, temperature, stream)

    def _chat_gguf(self, messages: list, max_tokens: int, temperature: float, stream: bool):
        """Chat with GGUF model."""
        if stream:
            for output in self.llama_model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True
            ):
                delta = output["choices"][0].get("delta", {})
                token = delta.get("content", "")
                if token:
                    yield {"token": token, "done": False}
            yield {"token": "", "done": True}
        else:
            output = self.llama_model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            yield {"token": output["choices"][0]["message"]["content"], "done": True}

    def get_vram_usage(self) -> dict:
        """Get VRAM usage for this worker."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            return {"allocated_gb": round(allocated, 2), "reserved_gb": round(reserved, 2)}
        return {"allocated_gb": 0, "reserved_gb": 0}

    def run(self):
        """Main loop - receive requests, process, respond."""
        self.load()

        while True:
            try:
                request = self._recv()
                if request is None:
                    break

                cmd = request.get("cmd")

                if cmd == "generate":
                    for chunk in self.generate(
                        prompt=request.get("prompt", ""),
                        max_tokens=request.get("max_tokens", 512),
                        temperature=request.get("temperature", 0.7),
                        stream=request.get("stream", True),
                        stop=request.get("stop")
                    ):
                        self._send(chunk)

                elif cmd == "chat":
                    for chunk in self.chat(
                        messages=request.get("messages", []),
                        max_tokens=request.get("max_tokens", 512),
                        temperature=request.get("temperature", 0.7),
                        stream=request.get("stream", True),
                        think=request.get("think")
                    ):
                        self._send(chunk)

                elif cmd == "status":
                    vram = self.get_vram_usage()
                    self._send({
                        "status": "running",
                        "model": self.model_path,
                        "vram": vram
                    })

                elif cmd == "ping":
                    self._send({"status": "pong"})

                elif cmd == "quit":
                    self._send({"status": "shutting_down"})
                    break

            except Exception as e:
                self._send({"error": str(e)})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SquatchServe Model Worker")
    parser.add_argument("model_path", help="Path to model directory or GGUF file")
    parser.add_argument("--gguf", action="store_true", help="Model is GGUF format")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow the model's own Python code to run (off by default)")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    worker = ModelWorker(args.model_path, is_gguf=args.gguf,
                         trust_remote_code=args.trust_remote_code)
    worker.run()


if __name__ == "__main__":
    main()
