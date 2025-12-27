"""Inference engine for SquatchServe"""
import torch
from typing import Generator, Optional
from .model_loader import LoadedModel, get_model_manager
from .config import get_config


def generate_response(
    model_id: str,
    messages: list[dict],
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    top_p: Optional[float] = None,
    stream: bool = False
) -> Generator[str, None, None] | str:
    """Generate a response from the model"""
    config = get_config()
    manager = get_model_manager()

    # Get defaults from config
    temperature = temperature if temperature is not None else config.default_temperature
    max_tokens = max_tokens if max_tokens is not None else config.default_max_tokens
    top_p = top_p if top_p is not None else config.default_top_p

    # Get the loaded model
    loaded = manager.get_model(model_id)
    if not loaded:
        raise ValueError(f"Model not loaded: {model_id}")

    # Apply chat template
    prompt = loaded.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize
    inputs = loaded.tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(loaded.model.device) for k, v in inputs.items()}

    if stream:
        return _generate_stream(
            loaded, inputs, temperature, max_tokens, top_p
        )
    else:
        return _generate_full(
            loaded, inputs, temperature, max_tokens, top_p
        )


def _generate_full(
    loaded: LoadedModel,
    inputs: dict,
    temperature: float,
    max_tokens: int,
    top_p: float
) -> str:
    """Generate complete response (non-streaming)"""
    with torch.no_grad():
        outputs = loaded.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=loaded.tokenizer.eos_token_id,
        )

    # Decode only the new tokens
    input_length = inputs["input_ids"].shape[1]
    generated_tokens = outputs[0][input_length:]
    response = loaded.tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return response


def _generate_stream(
    loaded: LoadedModel,
    inputs: dict,
    temperature: float,
    max_tokens: int,
    top_p: float
) -> Generator[str, None, None]:
    """Generate response with streaming"""
    from transformers import TextIteratorStreamer
    from threading import Thread

    streamer = TextIteratorStreamer(
        loaded.tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = {
        **inputs,
        "max_new_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "do_sample": temperature > 0,
        "pad_token_id": loaded.tokenizer.eos_token_id,
        "streamer": streamer,
    }

    # Run generation in a thread
    thread = Thread(target=loaded.model.generate, kwargs=generation_kwargs)
    thread.start()

    # Yield tokens as they're generated
    for text in streamer:
        yield text

    thread.join()
