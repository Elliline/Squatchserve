#!/usr/bin/env python3
"""
SquatchServe Console - Interactive testing interface.
"""
import httpx
import sys
import json
import readline  # Enables arrow keys and history

BASE_URL = "http://localhost:8111"


def print_help():
    """Print available commands."""
    print("""
SquatchServe Console Commands:
------------------------------
  list              - List available models
  ps                - Show loaded models + VRAM usage
  load <model>      - Load a model into memory
  unload <model>    - Unload model (releases VRAM)
  generate <model>  - Generate text (prompts for input)
  chat <model>      - Interactive chat session
  pull <hf_model>   - Download model from HuggingFace
  delete <model>    - Delete a model from disk
  help              - Show this help
  quit/exit         - Exit console
""")


def api_get(endpoint: str) -> dict:
    """GET request to API."""
    try:
        r = httpx.get(f"{BASE_URL}{endpoint}", timeout=30)
        return r.json()
    except httpx.ConnectError:
        print("Error: Cannot connect to server. Is it running?")
        return {}
    except Exception as e:
        print(f"Error: {e}")
        return {}


def api_post(endpoint: str, data: dict) -> dict:
    """POST request to API (non-streaming)."""
    try:
        r = httpx.post(f"{BASE_URL}{endpoint}", json=data, timeout=300)
        return r.json()
    except httpx.ConnectError:
        print("Error: Cannot connect to server. Is it running?")
        return {}
    except Exception as e:
        print(f"Error: {e}")
        return {}


def api_post_stream(endpoint: str, data: dict):
    """POST request with streaming response."""
    try:
        with httpx.stream("POST", f"{BASE_URL}{endpoint}", json=data, timeout=300) as r:
            for line in r.iter_lines():
                if line:
                    yield json.loads(line)
    except httpx.ConnectError:
        print("Error: Cannot connect to server. Is it running?")
    except Exception as e:
        print(f"Error: {e}")


def api_delete(endpoint: str, data: dict) -> dict:
    """DELETE request to API."""
    try:
        r = httpx.request("DELETE", f"{BASE_URL}{endpoint}", json=data, timeout=30)
        return r.json()
    except Exception as e:
        print(f"Error: {e}")
        return {}


def cmd_list():
    """List available models."""
    result = api_get("/api/tags")
    models = result.get("models", [])

    if not models:
        print("No models found in /home/ellie/models/")
        return

    print(f"\n{'Model':<30} {'Type':<15} {'Size':<12}")
    print("-" * 60)
    for m in models:
        name = m.get("name", "unknown")
        fmt = m.get("details", {}).get("format", "unknown")
        size_gb = m.get("size", 0) / 1024**3
        print(f"{name:<30} {fmt:<15} {size_gb:.2f} GB")
    print()


def cmd_ps():
    """Show loaded models and VRAM."""
    result = api_get("/api/ps")

    gpu = result.get("gpu", {})
    print(f"\nGPU: {gpu.get('name', 'Unknown')}")
    print(f"VRAM: {gpu.get('used_gb', 0):.2f} / {gpu.get('total_gb', 0):.2f} GB "
          f"(Free: {gpu.get('free_gb', 0):.2f} GB)\n")

    models = result.get("models", [])
    if not models:
        print("No models currently loaded.\n")
        return

    print(f"{'Model':<30} {'VRAM':<15} {'Loaded At'}")
    print("-" * 70)
    for m in models:
        name = m.get("name", "unknown")
        vram = m.get("vram", {})
        vram_str = f"{vram.get('allocated_gb', 0):.2f} GB" if vram else "N/A"
        loaded = m.get("loaded_at", "unknown")
        print(f"{name:<30} {vram_str:<15} {loaded}")
    print()


def cmd_load(model_name: str):
    """Load a model."""
    print(f"Loading {model_name}...")
    result = api_post("/api/load", {"name": model_name})

    status = result.get("status")
    if status == "loaded":
        print(f"Model '{model_name}' loaded successfully.")
    elif status == "already_loaded":
        print(f"Model '{model_name}' is already loaded.")
    elif "detail" in result:
        print(f"Error: {result['detail']}")
    else:
        print(f"Result: {result}")


def cmd_unload(model_name: str):
    """Unload a model."""
    print(f"Unloading {model_name}...")
    result = api_post("/api/unload", {"name": model_name})

    status = result.get("status")
    if status == "unloaded":
        print(f"Model '{model_name}' unloaded. VRAM released.")
    elif "detail" in result:
        print(f"Error: {result['detail']}")
    else:
        print(f"Result: {result}")


def cmd_generate(model_name: str):
    """Generate text completion."""
    print(f"Enter prompt (Ctrl+D or empty line to finish):")
    lines = []
    try:
        while True:
            line = input()
            if not line:
                break
            lines.append(line)
    except EOFError:
        pass

    prompt = "\n".join(lines)
    if not prompt.strip():
        print("No prompt entered.")
        return

    print(f"\n--- Generating with {model_name} ---\n")

    for chunk in api_post_stream("/api/generate", {
        "model": model_name,
        "prompt": prompt,
        "stream": True,
        "options": {"num_predict": 512, "temperature": 0.7}
    }):
        if "error" in chunk:
            print(f"\nError: {chunk['error']}")
            break
        token = chunk.get("response", "")
        print(token, end="", flush=True)
        if chunk.get("done"):
            print("\n")


def cmd_chat(model_name: str):
    """Interactive chat session."""
    print(f"\n--- Chat with {model_name} ---")
    print("Type 'quit' to exit chat.\n")

    messages = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            break

        if user_input.lower() in ("quit", "exit"):
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        print("Assistant: ", end="", flush=True)

        full_response = ""
        for chunk in api_post_stream("/api/chat", {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "options": {"num_predict": 512, "temperature": 0.7}
        }):
            if "error" in chunk:
                print(f"\nError: {chunk['error']}")
                break
            msg = chunk.get("message", {})
            token = msg.get("content", "")
            full_response += token
            print(token, end="", flush=True)
            if chunk.get("done"):
                print("\n")

        if full_response:
            messages.append({"role": "assistant", "content": full_response})


def cmd_pull(model_id: str):
    """Download model from HuggingFace."""
    print(f"Pulling {model_id} from HuggingFace...")

    for chunk in api_post_stream("/api/pull", {"name": model_id}):
        status = chunk.get("status", "")
        if status:
            print(f"  {status}")
        if "error" in chunk:
            print(f"Error: {chunk['error']}")


def cmd_delete(model_name: str):
    """Delete a model."""
    confirm = input(f"Delete model '{model_name}'? (y/N): ")
    if confirm.lower() != 'y':
        print("Cancelled.")
        return

    result = api_delete("/api/delete", {"name": model_name})

    status = result.get("status")
    if status == "deleted":
        print(f"Model '{model_name}' deleted.")
    elif "detail" in result:
        print(f"Error: {result['detail']}")
    else:
        print(f"Result: {result}")


def main():
    print("SquatchServe Console")
    print("Type 'help' for commands.\n")

    while True:
        try:
            cmd_line = input("squatch> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not cmd_line:
            continue

        parts = cmd_line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""

        if cmd in ("quit", "exit"):
            print("Goodbye!")
            break
        elif cmd == "help":
            print_help()
        elif cmd == "list":
            cmd_list()
        elif cmd == "ps":
            cmd_ps()
        elif cmd == "load":
            if not arg:
                print("Usage: load <model_name>")
            else:
                cmd_load(arg)
        elif cmd == "unload":
            if not arg:
                print("Usage: unload <model_name>")
            else:
                cmd_unload(arg)
        elif cmd == "generate":
            if not arg:
                print("Usage: generate <model_name>")
            else:
                cmd_generate(arg)
        elif cmd == "chat":
            if not arg:
                print("Usage: chat <model_name>")
            else:
                cmd_chat(arg)
        elif cmd == "pull":
            if not arg:
                print("Usage: pull <huggingface_model_id>")
            else:
                cmd_pull(arg)
        elif cmd == "delete":
            if not arg:
                print("Usage: delete <model_name>")
            else:
                cmd_delete(arg)
        else:
            print(f"Unknown command: {cmd}")
            print("Type 'help' for available commands.")


if __name__ == "__main__":
    main()
