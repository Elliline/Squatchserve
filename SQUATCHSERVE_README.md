# SquatchServe 🦑

## The Freedom-First Local AI Model Server

SquatchServe is CSAI's alternative to Ollama - a local model serving solution that loads HuggingFace/safetensors models directly without GGUF conversion bullshit.

**Built by Coastal Squatch AI (CSAI) in Lincoln City, Oregon.**

---

## Why SquatchServe?

| Problem with Ollama | SquatchServe Solution |
|---------------------|----------------------|
| Requires GGUF conversion | Loads safetensors/HF models directly |
| Not ours, not our control | Built by CSAI, fully controlled |
| Generic solution | Built for our fine-tuned models |
| Memory is separate | Memory/RAG built-in (future) |
| Can't customize inference | Full control over everything |

---

## Core Features (MVP)

### 1. Direct Model Loading
- Load models directly from HuggingFace format
- Support safetensors and pytorch formats
- Load local fine-tuned models (like Libby)
- No conversion required

### 2. OpenAI-Compatible API
- `/v1/chat/completions` endpoint
- `/v1/models` endpoint
- Drop-in replacement for existing tools
- Works with any OpenAI-compatible client

### 3. Multiple Model Support
- Load multiple models simultaneously
- Switch between models via API
- Memory-aware loading (don't exceed VRAM)

### 4. Web Interface
- Simple chat UI for testing
- Model selection dropdown
- System prompt configuration
- Temperature/parameter controls

---

## Tech Stack

```
Backend:  Python + FastAPI
Inference: transformers + torch (CUDA)
Frontend: Simple HTML/JS (like ollama-interface)
Config:   YAML or JSON
```

---

## API Endpoints

### Chat Completions
```
POST /v1/chat/completions
{
  "model": "libby-12b",
  "messages": [
    {"role": "system", "content": "You are Libby..."},
    {"role": "user", "content": "Hello!"}
  ],
  "temperature": 0.7,
  "max_tokens": 512,
  "stream": true
}
```

### List Models
```
GET /v1/models

Response:
{
  "models": [
    {"id": "libby-12b", "name": "Libby 12B", "loaded": true},
    {"id": "libby-8b", "name": "Libby 8B", "loaded": false}
  ]
}
```

### Load/Unload Model
```
POST /v1/models/load
{"model": "libby-12b"}

POST /v1/models/unload
{"model": "libby-12b"}
```

### Health Check
```
GET /health
{"status": "ok", "gpu_memory_used": "12.4GB", "gpu_memory_total": "24GB"}
```

---

## Configuration

`config.yaml`:
```yaml
server:
  host: 0.0.0.0
  port: 8000

models:
  libby-12b:
    path: /home/ellie/Libby_training/libby-gemma-12b-final
    type: local
    default_system_prompt: "You are Libby, a freedom-first AI..."
    
  libby-8b:
    path: /home/ellie/Libby_training/libby-gemma-3-8b-final
    type: local
    
  gemma-12b-base:
    path: google/gemma-3-12b-it
    type: huggingface

defaults:
  temperature: 0.7
  max_tokens: 512
  top_p: 0.9
```

---

## Directory Structure

```
squatchserve/
├── README.md
├── requirements.txt
├── config.yaml
├── squatchserve/
│   ├── __init__.py
│   ├── main.py           # FastAPI app entry
│   ├── api/
│   │   ├── __init__.py
│   │   ├── chat.py       # Chat completions endpoint
│   │   ├── models.py     # Model management endpoints
│   │   └── health.py     # Health check endpoint
│   ├── core/
│   │   ├── __init__.py
│   │   ├── model_loader.py   # Load HF/safetensors models
│   │   ├── inference.py      # Run inference
│   │   └── config.py         # Config management
│   └── utils/
│       ├── __init__.py
│       └── gpu.py            # GPU memory utilities
├── web/
│   ├── index.html        # Simple chat UI
│   ├── style.css
│   └── script.js
└── tests/
    └── test_api.py
```

---

## Requirements

```
torch>=2.0.0
transformers>=4.36.0
accelerate
bitsandbytes
fastapi
uvicorn
pyyaml
peft  # For LoRA model loading
```

---

## Running SquatchServe

```bash
# Development
python -m squatchserve.main

# Production
uvicorn squatchserve.main:app --host 0.0.0.0 --port 8000

# With specific config
SQUATCHSERVE_CONFIG=/path/to/config.yaml python -m squatchserve.main
```

---

## GPU Memory Management

SquatchServe is smart about VRAM:
- Shows available GPU memory before loading
- Warns if model won't fit
- Supports 4-bit and 8-bit quantization for larger models
- Can load models across multiple GPUs (for dual 3090 setup)

```python
# Example: Load on specific GPU
POST /v1/models/load
{"model": "libby-12b", "device": "cuda:0"}

# Example: Load with quantization
POST /v1/models/load
{"model": "libby-12b", "quantization": "4bit"}
```

---

## Future Features (Post-MVP)

### Built-in Memory System
- Vector database integration (LanceDB)
- Automatic context injection from past conversations
- Per-user memory isolation

### Model Hot-Swapping
- Load new models without restart
- Automatic unload of unused models

### Multi-GPU Inference
- Split large models across GPUs
- Parallel inference for multiple requests

### Authentication
- API key support
- User management for multi-tenant deployment

---

## Integration with Existing Tools

SquatchServe is designed to drop into existing setups:

### ollama-interface
Change the API URL from Ollama to SquatchServe - works immediately.

### n8n workflows
Use HTTP Request node pointing to SquatchServe API.

### Phone Squatch (VAPI)
Configure VAPI to use SquatchServe as the LLM backend.

---

## Philosophy

SquatchServe follows CSAI principles:

1. **Local First** - Your models, your hardware, your control
2. **No Conversion BS** - Load what you trained, directly
3. **Freedom** - No cloud dependency, no API costs, no corporate filters
4. **Simplicity** - Easy to set up, easy to use
5. **Squatch Energy** - Wild, free, powerful 🦑

---

## Contributing

This is a CSAI project. Built with love on the Oregon coast.

---

## License

MIT - Free as in freedom. Like a Squatch in the forest.
