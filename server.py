#!/usr/bin/env python3
"""
SquatchServe - Local LLM Inference Server
Ollama-compatible API with subprocess-based model isolation.
Kill subprocess = VRAM fully released.
"""
import argparse
import asyncio
import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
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

# Hugging Face orgs allowed for /api/pull and trust_remote_code (see approved_orgs.json)
APPROVED_ORGS_FILE = Path(__file__).parent / "approved_orgs.json"

# SquatchServe's own record of which org each pulled folder came from. Kept here,
# outside the model folders, so a model can't vouch for itself. Only /api/pull
# writes it. To trust a folder you copied in by hand, add an entry here yourself.
PULL_RECORDS_FILE = Path(__file__).parent / "pull_records.json"

# Default listen address: this machine only. Change with --host or SQUATCHSERVE_HOST.
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8111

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

    def __init__(self, model_name: str, model_path: str, is_gguf: bool = False,
                 trust_remote_code: bool = False):
        self.model_name = model_name
        self.model_path = model_path
        self.is_gguf = is_gguf
        self.trust_remote_code = trust_remote_code
        self.process: Optional[subprocess.Popen] = None
        self.loaded_at: float = 0
        self.last_used: float = 0  # Track last request time for auto-unload
        self._lock = asyncio.Lock()

    def build_command(self) -> list[str]:
        """Command line for the worker subprocess."""
        cmd = [sys.executable, str(WORKER_SCRIPT), self.model_path]
        if self.is_gguf:
            cmd.append("--gguf")
        if self.trust_remote_code:
            cmd.append("--trust-remote-code")
        return cmd

    async def start(self):
        """Spawn the worker subprocess."""
        cmd = self.build_command()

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
        # Skip anything that isn't a plain name or that links outside the models folder
        if model_name_problem(item.name) or not _is_direct_child_of_models_dir(item):
            continue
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


# --- Safety: model names must stay inside MODELS_DIR ---

class UnsafeModelName(ValueError):
    """A model name/path that would reach outside the models folder."""


class OrgNotApproved(PermissionError):
    """A Hugging Face org that is not on the approved list."""


# One plain name: letters, digits, '.', '_', '-', '+'. No slashes, no leading dot.
# Deliberately strict (no spaces, colons or accents): Hugging Face folder names
# never need them, and a short allow-list is easier to trust than a block-list.
_MODEL_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
# Hugging Face repo id: org/name
_REPO_ID_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)")


def model_name_problem(name) -> Optional[str]:
    """Return why a model name is unsafe, or None if it is a plain name."""
    if not isinstance(name, str) or not name:
        return "the model name is empty"
    if "\x00" in name:
        return "the model name contains a null byte"
    if os.path.isabs(name) or name.startswith("~"):
        return "absolute paths are not allowed; give just the model's name"
    if ".." in name:
        return "names containing '..' are not allowed"
    if "/" in name or "\\" in name:
        return "the name must be a single model name, not a path"
    if not _MODEL_NAME_RE.fullmatch(name):
        return "the name may only contain letters, numbers, '.', '_', '-' and '+'"
    return None


def _refuse(action: str, name, reason: str):
    logger.warning(f"REFUSED {action}: name={name!r} - {reason}")
    raise UnsafeModelName(f"Refused {action} of {name!r}: {reason}.")


def _is_direct_child_of_models_dir(path: Path) -> bool:
    """True if path, with symlinks and '..' fully resolved, is an entry
    directly inside MODELS_DIR (and is not MODELS_DIR itself)."""
    root = MODELS_DIR.resolve()
    real = path.resolve()
    return real.parent == root and real != root


def safe_model_path(name: str, action: str) -> Path:
    """Validate a model name and return MODELS_DIR/name (not resolved).
    Raises UnsafeModelName (and logs) if it is unsafe."""
    problem = model_name_problem(name)
    if problem:
        _refuse(action, name, f"{problem} (models must be inside {MODELS_DIR})")
    candidate = MODELS_DIR / name
    if not _is_direct_child_of_models_dir(candidate):
        _refuse(action, name, f"it resolves to a location outside the models folder {MODELS_DIR} (symlink?)")
    return candidate


def _locate_model(model_name: str, action: str) -> tuple[Path, bool]:
    """Find a model inside MODELS_DIR. Returns (unresolved path, is_gguf).
    Only real models count: a folder with config.json, or a .gguf file."""
    # Directory (transformers model)
    model_dir = safe_model_path(model_name, action)
    if model_dir.is_dir() and (model_dir / "config.json").is_file():
        return model_dir, False

    # GGUF file
    gguf_path = safe_model_path(f"{model_name}.gguf", action)
    if gguf_path.is_file():
        return gguf_path, True

    # model_name already includes .gguf
    if model_name.endswith(".gguf") and model_dir.is_file():
        return model_dir, True

    raise FileNotFoundError(f"Model not found: {model_name}")


def find_model_path(model_name: str, action: str = "load") -> tuple[str, bool]:
    """Find model path and type. Returns (fully resolved path, is_gguf)."""
    path, is_gguf = _locate_model(model_name, action)
    return str(path.resolve()), is_gguf


# --- Safety: approved Hugging Face orgs ---

def load_approved_orgs() -> set[str]:
    """Read approved_orgs.json (re-read every time, so edits apply at once).
    If it can't be read, nothing is approved."""
    try:
        data = json.loads(APPROVED_ORGS_FILE.read_text())
        orgs = data.get("approved_orgs", [])
        return {o.strip().lower() for o in orgs if isinstance(o, str) and o.strip()}
    except Exception as e:
        logger.error(f"Could not read approved orgs list {APPROVED_ORGS_FILE}: {e} "
                     f"- treating every org as NOT approved")
        return set()


def is_org_approved(org: Optional[str]) -> bool:
    return bool(org) and org.lower() in load_approved_orgs()


class PullRecordsUnreadable(RuntimeError):
    """pull_records.json exists but can't be parsed."""


def _read_pull_records() -> dict:
    """Read pull_records.json: {folder name: {repo_id, org, status, fingerprint, ...}}.
    Raises PullRecordsUnreadable if the file exists but is damaged."""
    if not PULL_RECORDS_FILE.exists():
        return {}
    try:
        data = json.loads(PULL_RECORDS_FILE.read_text())
        if not isinstance(data, dict):
            raise ValueError("top level is not a JSON object")
        return data
    except Exception as e:
        raise PullRecordsUnreadable(
            f"{PULL_RECORDS_FILE} can't be read ({e}). Fix or move it aside, then retry. "
            f"Until then every model loads with remote code off.") from e


def load_pull_records() -> dict:
    """Records for trust decisions: a damaged file means nothing is trusted."""
    try:
        return _read_pull_records()
    except PullRecordsUnreadable as e:
        logger.error(str(e))
        return {}


def save_pull_record(folder: str, record: Optional[dict]):
    """Add, replace or (record=None) remove one folder's pull record.
    Never overwrites a damaged file (that would wipe every other record)."""
    records = _read_pull_records()
    if record is None:
        if folder not in records:
            return
        records.pop(folder)
    else:
        records[folder] = record
    tmp = PULL_RECORDS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(records, indent=2) + "\n")
    tmp.replace(PULL_RECORDS_FILE)


def model_fingerprint(model_dir: Path) -> str:
    """Hash of the files that decide what code a model runs: every .py file
    and the top-level .json files (config.json's auto_map, tokenizer config).
    Weights are not included."""
    import hashlib
    root = model_dir.resolve()
    files = sorted(set(root.glob("*.json")) | set(root.rglob("*.py")))
    h = hashlib.sha256()
    for f in files:
        if f.is_file() and ".cache" not in f.relative_to(root).parts:
            h.update(str(f.relative_to(root)).encode() + b"\0")
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def detect_model_org(model_path: Path) -> tuple[Optional[str], str]:
    """Work out which Hugging Face org a local model folder came from.
    Returns (org or None, where it was found).

    Only SquatchServe's own pull record counts, and only for a finished
    pull whose code files are unchanged since. Nothing inside the model
    folder vouches for itself (config.json, marker files, the folder's
    name), because whoever made the folder controls all of it."""
    record = load_pull_records().get(model_path.resolve().name)
    if not (isinstance(record, dict) and record.get("status") == "complete"):
        return None, "no finished pull record"
    org, repo_id = record.get("org"), record.get("repo_id")
    if not (isinstance(org, str) and isinstance(repo_id, str) and repo_id.split("/")[0] == org):
        return None, "pull record is malformed"
    expected = record.get("fingerprint")
    if expected is not None and expected != model_fingerprint(model_path):
        return None, "model's code/config files changed since it was pulled"
    return org, "SquatchServe pull record"


def decide_trust_remote_code(model_name: str, model_path: str, is_gguf: bool) -> tuple[bool, Optional[str]]:
    """trust_remote_code is only allowed for models from an approved org.
    Returns (trust, org)."""
    if is_gguf:
        return False, None  # GGUF models never run Python code
    org, source = detect_model_org(Path(model_path))
    if org and is_org_approved(org):
        return True, org
    if org:
        logger.info(f"Remote code OFF for {model_name!r}: org {org!r} is not approved")
    else:
        logger.info(f"Remote code OFF for {model_name!r}: org could not be confirmed ({source})")
    return False, org


def check_pull_allowed(model_id) -> tuple[str, Path]:
    """Check a /api/pull request. Returns (org, local folder).
    Raises UnsafeModelName or OrgNotApproved (and logs)."""
    if not isinstance(model_id, str) or ".." in model_id or not _REPO_ID_RE.fullmatch(model_id):
        _refuse("pull", model_id, "it must be a Hugging Face id like 'Qwen/Qwen3-8B'")
    org, repo = _REPO_ID_RE.fullmatch(model_id).groups()
    if not is_org_approved(org):
        logger.warning(f"REFUSED pull: {model_id!r} - org {org!r} is not approved")
        raise OrgNotApproved(
            f"Refused to download {model_id}: the org '{org}' is not on the approved list. "
            f"Approved makers are listed in {APPROVED_ORGS_FILE}; add '{org}' there if you trust it."
        )
    local_path = safe_model_path(repo, "pull")
    _read_pull_records()  # raises PullRecordsUnreadable before anything is downloaded
    # Don't download into a folder that came from somewhere else: its leftover
    # files would then be trusted as this org's. Re-pulling the same repo
    # (e.g. retrying a failed pull) is fine.
    if local_path.exists() or local_path.is_symlink():
        record = load_pull_records().get(repo)
        same_repo = isinstance(record, dict) and str(record.get("repo_id", "")).lower() == model_id.lower()
        if not same_repo:
            _refuse("pull", model_id,
                    f"a folder named '{repo}' already exists in {MODELS_DIR} and was not pulled "
                    f"from {model_id}; delete or rename it first")
    return org, local_path


async def spawn_worker(model_name: str, action: str) -> "WorkerProcess":
    """Find, safety-check and start a worker for model_name."""
    model_path, is_gguf = find_model_path(model_name, action)
    trust, org = decide_trust_remote_code(model_name, model_path, is_gguf)
    if trust:
        logger.warning(f"REMOTE CODE LOAD: model={model_name!r} org={org!r} "
                       f"time={datetime.now(timezone.utc).isoformat()}")
    worker = WorkerProcess(model_name, model_path, is_gguf, trust_remote_code=trust)
    await worker.start()
    return worker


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

    logger.info(f"Loading {model_name!r}")
    try:
        worker = await spawn_worker(model_name, "load")
        loaded_models[model_name] = worker
        logger.info(f"Loaded {model_name}")
        return {"status": "loaded", "model": model_name}
    except UnsafeModelName as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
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
            loaded_models[model_name] = await spawn_worker(model_name, "generate")
        except UnsafeModelName as e:
            raise HTTPException(status_code=400, detail=str(e))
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
            loaded_models[model_name] = await spawn_worker(model_name, "chat")
        except UnsafeModelName as e:
            raise HTTPException(status_code=400, detail=str(e))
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

    # Check org and destination before anything is downloaded
    try:
        org, local_path = check_pull_allowed(model_id)
    except OrgNotApproved as e:
        raise HTTPException(status_code=403, detail=str(e))
    except UnsafeModelName as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PullRecordsUnreadable as e:
        raise HTTPException(status_code=409, detail=str(e))
    local_name = local_path.name

    async def download_stream():
        record = {"repo_id": model_id, "org": org, "status": "downloading",
                  "started_at": datetime.now(timezone.utc).isoformat()}
        try:
            save_pull_record(local_name, record)
            yield json.dumps({"status": f"pulling {model_id}"}) + "\n"

            yield json.dumps({"status": f"downloading to {local_path}"}) + "\n"

            # Download using huggingface_hub
            snapshot_download(
                repo_id=model_id,
                local_dir=str(local_path),
                local_dir_use_symlinks=False
            )

            # Only a finished pull counts as confirmed
            save_pull_record(local_name, {**record, "status": "complete",
                                          "pulled_at": datetime.now(timezone.utc).isoformat(),
                                          "fingerprint": model_fingerprint(local_path)})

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

    # Refuse unsafe names before touching anything
    problem = model_name_problem(model_name)
    if problem:
        try:
            _refuse("delete", model_name, f"{problem} (models must be inside {MODELS_DIR})")
        except UnsafeModelName as e:
            raise HTTPException(status_code=400, detail=str(e))

    async def unload_if_loaded():
        if model_name in loaded_models:
            await loaded_models[model_name].stop()
            loaded_models.pop(model_name)

    # Only a real model directly inside the models folder may be removed
    try:
        path, _ = _locate_model(model_name, "delete")
        if path.is_symlink():
            _refuse("delete", model_name, "it is a symlink; remove the link by hand if you mean to")
        real = path.resolve()
        if not _is_direct_child_of_models_dir(real):
            _refuse("delete", model_name, f"it resolves to a location outside the models folder {MODELS_DIR}")
        _read_pull_records()  # don't delete if its record can't be removed afterwards
    except UnsafeModelName as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PullRecordsUnreadable as e:
        raise HTTPException(status_code=409, detail=str(e))
    except FileNotFoundError:
        await unload_if_loaded()  # files already gone: still free the memory
        raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")

    await unload_if_loaded()
    import shutil
    logger.info(f"Deleting model {model_name!r} at {real}")
    if real.is_dir():
        shutil.rmtree(real)
    else:
        os.remove(real)
    save_pull_record(real.name, None)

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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="SquatchServe - Local LLM Inference Server")
    parser.add_argument(
        "--host", default=os.environ.get("SQUATCHSERVE_HOST") or DEFAULT_HOST,
        help="Address to listen on (default 127.0.0.1 = this machine only; "
             "0.0.0.0 = whole network). Also settable with SQUATCHSERVE_HOST.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Port to listen on (default {DEFAULT_PORT})")
    args = parser.parse_args(argv)
    if not args.host.strip():
        # An empty host means "every network interface" to uvicorn
        parser.error("--host must not be empty")
    return args


def main():
    import uvicorn
    args = parse_args()
    if args.host != DEFAULT_HOST:
        logger.warning(f"Listening on {args.host}, not just this machine. There is no login on this API.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
