#!/usr/bin/env python3
"""
SquatchServe - Local LLM Inference Server
Ollama-compatible API with subprocess-based model isolation.
Kill subprocess = VRAM fully released.
"""
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from huggingface_hub import snapshot_download, HfApi
import pynvml

# Configuration
MODELS_DIR = Path("/home/ellie/models")
WORKER_SCRIPT = Path(__file__).parent / "worker.py"

# Idle timeout: seconds before auto-unloading inactive models (0 = disabled)
IDLE_TIMEOUT = int(os.environ.get("SQUATCHSERVE_IDLE_TIMEOUT", "300"))
IDLE_CHECK_INTERVAL = 60  # Check for idle models every 60 seconds

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("squatchserve")

app = FastAPI(title="SquatchServe", description="Local LLM Inference Server")

# Track loaded models: model_name -> WorkerProcess
loaded_models: dict[str, "WorkerProcess"] = {}

# Background task handle
_idle_check_task: Optional[asyncio.Task] = None


async def _check_idle_models():
    """Background task: auto-unload models idle for > IDLE_TIMEOUT seconds."""
    while True:
        await asyncio.sleep(IDLE_CHECK_INTERVAL)

        if IDLE_TIMEOUT <= 0:
            continue  # Auto-unload disabled

        # Build list of models to unload (can't modify dict during iteration)
        to_unload = []
        for name, worker in loaded_models.items():
            if worker.is_alive and worker.idle_seconds > IDLE_TIMEOUT:
                to_unload.append(name)

        # Unload idle models
        for name in to_unload:
            worker = loaded_models.pop(name, None)
            if worker:
                logger.info(f"Auto-unloading {name} after {int(worker.idle_seconds)} seconds idle")
                await worker.stop()
                logger.info(f"Auto-unloaded {name} - VRAM released")


class WorkerProcess:
    """Manages a model worker subprocess."""

    def __init__(self, model_name: str, model_path: str, is_gguf: bool = False):
        self.model_name = model_name
        self.model_path = model_path
        self.is_gguf = is_gguf
        self.process: Optional[subprocess.Popen] = None
        self.loaded_at: float = 0
        self.last_used: float = 0  # Track last request time for auto-unload
        self._lock = asyncio.Lock()

    async def start(self):
        """Spawn the worker subprocess."""
        cmd = [sys.executable, str(WORKER_SCRIPT), self.model_path]
        if self.is_gguf:
            cmd.append("--gguf")

        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )

        # Wait for ready signal (may get loading messages first)
        while True:
            response = await self._read_response()
            if response.get("status") == "ready":
                break
            elif response.get("error"):
                raise RuntimeError(f"Worker failed to start: {response.get('error')}")
            # Keep reading until ready (skip loading messages)

        self.loaded_at = time.time()
        self.last_used = time.time()

    async def stop(self):
        """Kill the worker subprocess - releases all VRAM."""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

    async def send_command(self, cmd: dict) -> dict:
        """Send command and get single response."""
        async with self._lock:
            self.process.stdin.write(json.dumps(cmd) + "\n")
            self.process.stdin.flush()
            return await self._read_response()

    async def send_command_stream(self, cmd: dict) -> AsyncGenerator[dict, None]:
        """Send command and stream responses until done=True."""
        async with self._lock:
            self.process.stdin.write(json.dumps(cmd) + "\n")
            self.process.stdin.flush()

            while True:
                response = await self._read_response()
                yield response
                if response.get("done", False) or response.get("error"):
                    break

    async def _read_response(self) -> dict:
        """Read one JSON line from worker stdout."""
        loop = asyncio.get_event_loop()
        line = await loop.run_in_executor(None, self.process.stdout.readline)
        if not line:
            # Check if process died
            if self.process.poll() is not None:
                stderr = self.process.stderr.read()
                raise RuntimeError(f"Worker died: {stderr}")
            return {}
        return json.loads(line.strip())

    def touch(self):
        """Update last_used timestamp (call on each request)."""
        self.last_used = time.time()

    @property
    def idle_seconds(self) -> float:
        """Seconds since last request."""
        return time.time() - self.last_used

    @property
    def is_alive(self) -> bool:
        return self.process is not None and self.process.poll() is None


# --- Pydantic Models ---

class GenerateRequest(BaseModel):
    model: str
    prompt: str
    stream: bool = True
    options: dict = {}

class ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    stream: bool = True
    options: dict = {}

class PullRequest(BaseModel):
    name: str  # HuggingFace model ID

class DeleteRequest(BaseModel):
    name: str

class LoadRequest(BaseModel):
    name: str

class UnloadRequest(BaseModel):
    name: str


# --- Helper Functions ---

def get_available_models() -> list[dict]:
    """Scan models directory for available models."""
    models = []
    if not MODELS_DIR.exists():
        return models

    for item in MODELS_DIR.iterdir():
        if item.is_dir():
            # Check if it's a transformers model
            if (item / "config.json").exists():
                size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())
                models.append({
                    "name": item.name,
                    "path": str(item),
                    "type": "transformers",
                    "size": size,
                    "modified_at": time.ctime(item.stat().st_mtime)
                })
        elif item.suffix == ".gguf":
            models.append({
                "name": item.stem,
                "path": str(item),
                "type": "gguf",
                "size": item.stat().st_size,
                "modified_at": time.ctime(item.stat().st_mtime)
            })

    return models


def find_model_path(model_name: str) -> tuple[str, bool]:
    """Find model path and type. Returns (path, is_gguf)."""
    # Check for directory (transformers model)
    model_dir = MODELS_DIR / model_name
    if model_dir.exists() and model_dir.is_dir():
        return str(model_dir), False

    # Check for GGUF file
    gguf_path = MODELS_DIR / f"{model_name}.gguf"
    if gguf_path.exists():
        return str(gguf_path), True

    # Check if model_name includes .gguf
    if model_name.endswith(".gguf"):
        gguf_path = MODELS_DIR / model_name
        if gguf_path.exists():
            return str(gguf_path), True

    raise FileNotFoundError(f"Model not found: {model_name}")


def get_gpu_info() -> dict:
    """Get GPU VRAM info using pynvml."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name = pynvml.nvmlDeviceGetName(handle)
        pynvml.nvmlShutdown()
        return {
            "name": name,
            "total_gb": round(info.total / 1024**3, 2),
            "used_gb": round(info.used / 1024**3, 2),
            "free_gb": round(info.free / 1024**3, 2)
        }
    except Exception:
        return {"name": "Unknown", "total_gb": 0, "used_gb": 0, "free_gb": 0}


# --- API Endpoints ---

@app.get("/")
async def root():
    return {"name": "SquatchServe", "version": "0.1.0"}


@app.get("/api/tags")
async def list_models():
    """List available models (Ollama-compatible)."""
    models = get_available_models()
    return {
        "models": [
            {
                "name": m["name"],
                "model": m["name"],
                "modified_at": m["modified_at"],
                "size": m["size"],
                "details": {"format": m["type"]}
            }
            for m in models
        ]
    }


@app.get("/api/ps")
async def list_running():
    """Show loaded models and VRAM usage."""
    gpu = get_gpu_info()
    running = []

    for name, worker in loaded_models.items():
        if worker.is_alive:
            try:
                status = await worker.send_command({"cmd": "status"})
                running.append({
                    "name": name,
                    "model": name,
                    "size": 0,
                    "vram": status.get("vram", {}),
                    "loaded_at": time.ctime(worker.loaded_at)
                })
            except Exception:
                running.append({
                    "name": name,
                    "model": name,
                    "status": "error"
                })

    return {
        "models": running,
        "gpu": gpu
    }


@app.post("/api/load")
async def load_model(request: LoadRequest):
    """Load a model (spawn worker subprocess)."""
    model_name = request.name

    if model_name in loaded_models and loaded_models[model_name].is_alive:
        return {"status": "already_loaded", "model": model_name}

    try:
        model_path, is_gguf = find_model_path(model_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    logger.info(f"Loading {model_name}")
    worker = WorkerProcess(model_name, model_path, is_gguf)
    try:
        await worker.start()
        loaded_models[model_name] = worker
        logger.info(f"Loaded {model_name}")
        return {"status": "loaded", "model": model_name}
    except Exception as e:
        logger.error(f"Failed to load {model_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


@app.post("/api/unload")
async def unload_model(request: UnloadRequest):
    """Unload a model (kill worker subprocess = VRAM released)."""
    model_name = request.name

    if model_name not in loaded_models:
        raise HTTPException(status_code=404, detail=f"Model not loaded: {model_name}")

    logger.info(f"Unloading {model_name} (manual)")
    worker = loaded_models.pop(model_name)
    await worker.stop()
    logger.info(f"Unloaded {model_name} - VRAM released")

    return {"status": "unloaded", "model": model_name}


@app.post("/api/generate")
async def generate(request: GenerateRequest):
    """Generate text completion (streaming)."""
    model_name = request.model

    # Auto-load if not loaded
    if model_name not in loaded_models or not loaded_models[model_name].is_alive:
        try:
            model_path, is_gguf = find_model_path(model_name)
            worker = WorkerProcess(model_name, model_path, is_gguf)
            await worker.start()
            loaded_models[model_name] = worker
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    worker = loaded_models[model_name]
    worker.touch()  # Reset idle timer

    cmd = {
        "cmd": "generate",
        "prompt": request.prompt,
        "stream": request.stream,
        "max_tokens": request.options.get("num_predict", 512),
        "temperature": request.options.get("temperature", 0.7),
        "stop": request.options.get("stop")
    }

    if request.stream:
        async def stream_response():
            full_response = ""
            async for chunk in worker.send_command_stream(cmd):
                if "error" in chunk:
                    yield json.dumps({"error": chunk["error"]}) + "\n"
                    break
                token = chunk.get("token", "")
                full_response += token
                yield json.dumps({
                    "model": model_name,
                    "response": token,
                    "done": chunk.get("done", False)
                }) + "\n"

        return StreamingResponse(
            stream_response(),
            media_type="application/x-ndjson"
        )
    else:
        response = await worker.send_command(cmd)
        return {
            "model": model_name,
            "response": response.get("token", ""),
            "done": True
        }


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Chat completion (streaming)."""
    model_name = request.model

    # Auto-load if not loaded
    if model_name not in loaded_models or not loaded_models[model_name].is_alive:
        try:
            model_path, is_gguf = find_model_path(model_name)
            worker = WorkerProcess(model_name, model_path, is_gguf)
            await worker.start()
            loaded_models[model_name] = worker
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

    worker = loaded_models[model_name]
    worker.touch()  # Reset idle timer

    cmd = {
        "cmd": "chat",
        "messages": request.messages,
        "stream": request.stream,
        "max_tokens": request.options.get("num_predict", 512),
        "temperature": request.options.get("temperature", 0.7)
    }

    if request.stream:
        async def stream_response():
            full_response = ""
            async for chunk in worker.send_command_stream(cmd):
                if "error" in chunk:
                    yield json.dumps({"error": chunk["error"]}) + "\n"
                    break
                token = chunk.get("token", "")
                full_response += token
                yield json.dumps({
                    "model": model_name,
                    "message": {"role": "assistant", "content": token},
                    "done": chunk.get("done", False)
                }) + "\n"

        return StreamingResponse(
            stream_response(),
            media_type="application/x-ndjson"
        )
    else:
        response = await worker.send_command(cmd)
        return {
            "model": model_name,
            "message": {"role": "assistant", "content": response.get("token", "")},
            "done": True
        }


@app.post("/api/pull")
async def pull_model(request: PullRequest):
    """Download model from HuggingFace."""
    model_id = request.name

    async def download_stream():
        try:
            yield json.dumps({"status": f"pulling {model_id}"}) + "\n"

            # Determine local name (last part of model ID)
            local_name = model_id.split("/")[-1]
            local_path = MODELS_DIR / local_name

            yield json.dumps({"status": f"downloading to {local_path}"}) + "\n"

            # Download using huggingface_hub
            snapshot_download(
                repo_id=model_id,
                local_dir=str(local_path),
                local_dir_use_symlinks=False
            )

            yield json.dumps({"status": "success", "model": local_name}) + "\n"

        except Exception as e:
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(
        download_stream(),
        media_type="application/x-ndjson"
    )


@app.delete("/api/delete")
async def delete_model(request: DeleteRequest):
    """Delete a model."""
    model_name = request.name

    # Unload if loaded
    if model_name in loaded_models:
        await loaded_models[model_name].stop()
        loaded_models.pop(model_name)

    try:
        model_path, is_gguf = find_model_path(model_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")

    import shutil
    if is_gguf:
        os.remove(model_path)
    else:
        shutil.rmtree(model_path)

    return {"status": "deleted", "model": model_name}


@app.on_event("startup")
async def startup():
    """Start background tasks."""
    global _idle_check_task
    _idle_check_task = asyncio.create_task(_check_idle_models())
    if IDLE_TIMEOUT > 0:
        logger.info(f"Auto-unload enabled: models idle > {IDLE_TIMEOUT}s will be unloaded")
    else:
        logger.info("Auto-unload disabled (SQUATCHSERVE_IDLE_TIMEOUT=0)")


@app.on_event("shutdown")
async def shutdown():
    """Clean up all workers on shutdown."""
    global _idle_check_task
    if _idle_check_task:
        _idle_check_task.cancel()
        try:
            await _idle_check_task
        except asyncio.CancelledError:
            pass
    for worker in loaded_models.values():
        await worker.stop()


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8111)


if __name__ == "__main__":
    main()
