#!/usr/bin/env python3
"""
SquatchServe Model Worker
Runs as a subprocess, loads ONE model, handles inference requests.
Kill this process = VRAM fully released.
"""
import os
import sys
import json
import argparse
from pathlib import Path

# Never download "kernels" from the Hugging Face Hub: that is code from
# outside approved_orgs.json. Must be set before transformers is imported.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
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

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code
        )

        # Ensure pad token exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs = dict(
            torch_dtype=torch.float16,  # fp16 only for RTX 3090
            device_map="auto",
            trust_remote_code=self.trust_remote_code,
        )
        override = safe_attention_override(self.model_path)
        if override:
            load_kwargs["attn_implementation"] = override
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        except ValueError as e:
            # Model doesn't support sdpa: use eager (also built-in) rather than the config's choice
            if not override or "sdpa" not in str(e).lower():
                raise
            load_kwargs["attn_implementation"] = "eager"
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        self.model.eval()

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
                                stream: bool, stop: list):
        """Generate with transformers model."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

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

            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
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
             stream: bool = True):
        """Chat completion - convert messages to prompt and generate."""
        if self.is_gguf:
            # GGUF chat
            yield from self._chat_gguf(messages, max_tokens, temperature, stream)
        else:
            # Build prompt from messages using chat template if available
            if hasattr(self.tokenizer, 'apply_chat_template'):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )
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
                        stream=request.get("stream", True)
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
