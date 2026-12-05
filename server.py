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


# --- Safety: only answer requests addressed to this machine (DNS rebinding) ---
#
# A web page can point its own domain name at 127.0.0.1 and then talk to us
# with the browser's help. The browser still sends the page's domain in the
# Host header, so refusing every Host that isn't a local name blocks that.

LOCAL_HOST_NAMES = {"localhost", "127.0.0.1", "[::1]"}
# Listen addresses that mean "every interface": never valid as a Host header.
_WILDCARD_HOSTS = {"0.0.0.0", "[::]"}
_PORT_RE = re.compile(r"[0-9]{1,5}")
_configured_hosts: set[str] = set()


def _normalize_host_name(name: str) -> Optional[str]:
    """Lower-case a host name; put IPv6 addresses in [brackets], written
    the short way (so [0:0:0:0:0:0:0:1] and [::1] match)."""
    import ipaddress
    name = name.strip().lower()
    if not name:
        return None
    inner = name[1:-1] if name.startswith("[") and name.endswith("]") else name
    if ":" in inner:
        try:
            return f"[{ipaddress.IPv6Address(inner).compressed}]"
        except ValueError:
            return None
    if "[" in name or "]" in name:
        return None
    return name


def host_header_name(value: str) -> Optional[str]:
    """The host part of a Host header ('localhost:8111' -> 'localhost',
    '[::1]:8111' -> '[::1]'), or None if the header is malformed."""
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        name, rest = value[:end + 1], value[end + 1:]
        if rest and not (rest.startswith(":") and _PORT_RE.fullmatch(rest[1:])):
            return None
    else:
        name, sep, port = value.partition(":")
        if sep and not _PORT_RE.fullmatch(port):
            return None
    return _normalize_host_name(name)


def add_configured_host(host: Optional[str]):
    """Also accept requests addressed to the --host SquatchServe listens on.
    Wildcards (0.0.0.0, ::) are not host names, so they add nothing."""
    name = _normalize_host_name(host) if isinstance(host, str) else None
    if not name:
        return
    if name in _WILDCARD_HOSTS:
        logger.warning(f"Listening on {host}: requests are still only accepted when addressed "
                       f"to {', '.join(sorted(allowed_host_names()))} (DNS-rebinding protection)")
        return
    _configured_hosts.add(name)


def allowed_host_names() -> set[str]:
    return LOCAL_HOST_NAMES | _configured_hosts


def _is_uvicorn_command(argv: list[str]) -> bool:
    # `uvicorn ...` -> argv[0] is .../uvicorn; `python -m uvicorn ...` -> .../uvicorn/__main__.py
    first = Path(argv[0]) if argv else None
    return first is not None and "uvicorn" in (first.name, first.parent.name)


def _uvicorn_cli_host(argv: list[str]) -> Optional[str]:
    """The --host given on a `uvicorn server:app --host X` command line
    (the last one, as uvicorn itself uses the last)."""
    if not _is_uvicorn_command(argv):
        return None
    found = None
    for i, arg in enumerate(argv):
        if arg == "--host" and i + 1 < len(argv):
            found = argv[i + 1]
        elif arg.startswith("--host="):
            found = arg.split("=", 1)[1]
    return found


def load_configured_hosts(environ, argv):
    """Hosts given outside main(): our own env var, and uvicorn's (when run
    directly as `python -m uvicorn server:app --host X`; its UVICORN_HOST
    only counts when there is no --host on the command line)."""
    add_configured_host(environ.get("SQUATCHSERVE_HOST"))
    cli_host = _uvicorn_cli_host(argv)
    if cli_host is not None:
        add_configured_host(cli_host)
    elif _is_uvicorn_command(argv):
        add_configured_host(environ.get("UVICORN_HOST"))


load_configured_hosts(os.environ, sys.argv)


class HostCheckMiddleware:
    """Refuse any HTTP request whose Host header isn't an allowed local name."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        hosts = [v.decode("latin-1") for k, v in scope.get("headers", []) if k == b"host"]
        name = host_header_name(hosts[0]) if len(hosts) == 1 else None
        if name is not None and name in allowed_host_names():
            return await self.app(scope, receive, send)

        shown = hosts[0] if len(hosts) == 1 else (f"{len(hosts)} Host headers" if hosts else "no Host header")
        client = (scope.get("client") or ("?",))[0]
        logger.warning(f"REFUSED request: Host {shown!r} is not allowed "
                       f"(client={client!r}, path={scope.get('path', '')!r})")
        if scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        allowed = ", ".join(sorted(allowed_host_names()))
        response = JSONResponse(status_code=403, content={
            "error": f"Refused: this request was addressed to {shown!r}. SquatchServe only "
                     f"answers requests addressed to {allowed} (with or without the port). "
                     f"This blocks web pages from reaching it through DNS rebinding."})
        await response(scope, receive, send)


app.add_middleware(HostCheckMiddleware)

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
            # Native libraries may write non-UTF-8 bytes to stderr: never
            # let that kill the reader (the pipe would fill and hang)
            encoding="utf-8",
            errors="replace",
            bufsize=1
        )
        # Read the worker's stderr all the time: if nobody reads it, the pipe
        # fills (64 KB) and the worker blocks mid-load or mid-generation.
        self._start_stderr_reader()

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

    def _start_stderr_reader(self):
        import collections
        import threading
        tail = self.stderr_tail = collections.deque(maxlen=40)
        process, name = self.process, self.model_name

        def pump():
            try:
                # readline(4096): a huge line without a newline can't fill memory
                while line := process.stderr.readline(4096):
                    line = line.rstrip()
                    if line:
                        tail.append(line[-2000:])
                        logger.info(f"[worker {name}] {line[-500:]!r}")
            except Exception as e:
                logger.error(f"[worker {name}] stderr reader stopped: {e!r}")
                # keep draining so the worker can never block on a full pipe
                try:
                    while process.stderr.buffer.read(65536):
                        pass
                except Exception:
                    pass

        self._stderr_thread = threading.Thread(target=pump, name=f"stderr-{name}", daemon=True)
        self._stderr_thread.start()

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
                thread = getattr(self, "_stderr_thread", None)
                if thread is not None:
                    await loop.run_in_executor(None, thread.join, 5)
                stderr = "\n".join(list(getattr(self, "stderr_tail", ())))
                raise RuntimeError(f"Worker died (exit {self.process.returncode}): {stderr}")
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
    think: Optional[bool] = None  # Ollama's switch: False = thinking off, None = model default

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


def find_symlinks(model_dir: Path) -> list[str]:
    """Every entry anywhere inside a model folder (.cache included) that is
    a symlink or anything but a plain file or folder (named pipe, socket,
    device), without following links. Such a folder is never trusted:
    what's read through these can change without its hash changing."""
    import stat
    root = model_dir.resolve()
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            path = Path(dirpath, name)
            try:
                mode = path.lstat().st_mode
            except OSError:
                continue  # vanished meanwhile
            if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                found.append(str(path.relative_to(root)))
    return sorted(found)


# Weight formats that can't run code when loaded; every other file in a
# model folder is checked and fingerprinted (incl. .bin/.pt/.pkl pickles,
# which a model's own code may load).
_INERT_WEIGHT_SUFFIXES = (".safetensors", ".gguf")


def _covered_files(root: Path) -> list[Path]:
    """The files that can decide what code a model runs: every file in the
    folder (any depth, not following links) except .cache and safetensors/
    gguf weights. Fixed order, so fingerprints are stable."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d != ".cache"] if Path(dirpath) == root else dirnames
        for name in filenames:
            f = Path(dirpath, name)
            if f.is_file() and not f.is_symlink() and not name.endswith(_INERT_WEIGHT_SUFFIXES):
                files.append(f)
    return sorted(files)


def _hash_file(path: Path, git_sha1: bool = False) -> tuple[bytes, Optional[str]]:
    """(sha256 digest, git blob sha1 hex or None), reading the file once in
    1 MiB chunks so big files don't have to fit in memory."""
    import hashlib
    sha256 = hashlib.sha256()
    sha1 = None
    if git_sha1:
        sha1 = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            sha256.update(chunk)
            if sha1 is not None:
                sha1.update(chunk)
    return sha256.digest(), (sha1.hexdigest() if sha1 is not None else None)


def _fingerprint_from(root: Path, digests: dict[Path, bytes]) -> str:
    import hashlib
    h = hashlib.sha256()
    for f in sorted(digests):
        h.update(str(f.relative_to(root)).encode() + b"\0")
        h.update(digests[f])
    return h.hexdigest()


def model_fingerprint(model_dir: Path) -> str:
    """Hash of the files _covered_files lists. A folder containing any
    symlink gets a value no pull ever records, so it is never trusted
    (files behind a symlink could change without the hash noticing)."""
    import hashlib
    root = model_dir.resolve()
    links = find_symlinks(root)
    if links:
        return "contains-symlinks-or-special-files:" + ",".join(links)
    return _fingerprint_from(root, {f: _hash_file(f)[0] for f in _covered_files(root)})


def repo_revision(model_id: str) -> str:
    """The commit the repo's main branch points to now."""
    sha = HfApi().repo_info(model_id).sha
    if not sha:
        raise RuntimeError(f"the Hub gave no commit id for {model_id}; try again")
    return sha


def repo_file_hashes(model_id: str, revision: str) -> dict[str, tuple[str, str]]:
    """{path: (kind, hash)} for every file in a Hugging Face repo, as the Hub
    publishes them: ("sha256", ...) for LFS files, else ("git-sha1", blob id).
    Needs the network; raises if the Hub can't be reached."""
    hashes = {}
    for entry in HfApi().list_repo_tree(model_id, recursive=True, revision=revision):
        blob_id = getattr(entry, "blob_id", None)
        if blob_id is None:
            continue  # a folder
        lfs = getattr(entry, "lfs", None)
        sha256 = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        hashes[entry.path] = ("sha256", sha256) if sha256 else ("git-sha1", blob_id)
    return hashes


def verify_against_repo_and_fingerprint(model_id: str, model_dir: Path, revision: str) -> str:
    """Before a pull is recorded as complete: every file the fingerprint
    covers must be in the repo with exactly the Hub's contents, and the
    folder must hold no symlinks. Returns the fingerprint, computed from
    the same bytes that were checked.

    huggingface_hub keeps files already in a folder without re-reading
    them (and keeps them when the Hub can't be reached), so without this a
    re-pull could record someone's edited or added code as the org's own.
    Asking the Hub for the hashes also makes an offline pull fail."""
    import hashlib
    root = model_dir.resolve()
    links = find_symlinks(root)
    if links:
        logger.warning(f"REFUSED pull record for {model_id!r}: symlinks/special files in the folder: {links}")
        raise RuntimeError(f"{model_dir.name} contains symlinks or special files ({', '.join(links)}). "
                           f"Delete the folder and pull again.")
    expected = repo_file_hashes(model_id, revision)
    digests, bad = {}, []
    for f in _covered_files(root):
        rel = str(f.relative_to(root))
        kind, want = expected.get(rel, (None, None))
        digests[f], sha1 = _hash_file(f, git_sha1=(kind == "git-sha1"))
        if kind == "sha256":
            ok = digests[f].hex() == want
        elif kind == "git-sha1":
            ok = sha1 == want
        else:
            ok = False  # not in the repo at all
        if not ok:
            bad.append(rel)
    # Every repo file that can carry code must be here as a plain file
    present = {str(f.relative_to(root)) for f in digests}
    bad += sorted(rel for rel in expected
                  if not rel.endswith(_INERT_WEIGHT_SUFFIXES) and rel not in present)
    if bad:
        logger.warning(f"REFUSED pull record for {model_id!r}: files not in the repo, changed or missing: {bad}")
        raise RuntimeError(
            f"{model_dir.name} has files that are not part of {model_id}, differ from it, "
            f"or are missing: {', '.join(bad)}. Delete the folder and pull again.")
    return _fingerprint_from(root, digests)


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
    record = load_pull_records().get(repo)
    same_repo = isinstance(record, dict) and str(record.get("repo_id", "")).lower() == model_id.lower()
    if record is not None and not same_repo:
        _refuse("pull", model_id,
                f"the folder name '{repo}' is recorded as coming from "
                f"{record.get('repo_id') if isinstance(record, dict) else 'an unreadable entry'}; "
                f"delete that model first")
    if local_path.exists() or local_path.is_symlink():
        if not same_repo:
            _refuse("pull", model_id,
                    f"a folder named '{repo}' already exists in {MODELS_DIR} and was not pulled "
                    f"from {model_id}; delete or rename it first")
    return org, local_path


async def spawn_worker(model_name: str, action: str) -> "WorkerProcess":
    """Find, safety-check and start a worker for model_name."""
    model_path, is_gguf = find_model_path(model_name, action)
    # In a thread: the fingerprint reads every non-weight file of the model
    trust, org = await asyncio.to_thread(decide_trust_remote_code, model_name, model_path, is_gguf)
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
        "temperature": request.options.get("temperature", 0.7),
        "think": request.think,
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


# Folder names with a pull running now, and the running pull tasks (kept
# referenced so they aren't garbage-collected mid-download).
_pulls_in_progress: set[str] = set()
_pull_tasks: set[asyncio.Task] = set()


async def _in_daemon_thread(func, *args, **kwargs):
    """Like asyncio.to_thread, but in a daemon thread: stopping the server
    doesn't wait for a multi-GB download to finish (the abandoned pull's
    record stays "downloading", so it is never trusted)."""
    import contextvars
    import threading
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    context = contextvars.copy_context()

    def settle(result, error):
        if not future.done():
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)

    def run():
        try:
            result, error = context.run(func, *args, **kwargs), None
        except Exception as e:  # passed to the awaiting task
            result, error = None, e
        try:
            loop.call_soon_threadsafe(settle, result, error)
        except RuntimeError:
            pass  # the loop has closed: the server stopped meanwhile

    threading.Thread(target=run, name="squatchserve-pull", daemon=True).start()
    return await future


async def _run_pull(model_id: str, record: dict, local_path: Path):
    """Download one repo into local_path and mark its pull record complete."""
    local_name = local_path.name
    try:
        # Files written to local_dir are real files, not links into a cache
        # (the old local_dir_use_symlinks setting is gone; the installed
        # huggingface_hub 2.x rejects it). In a thread, so a long download
        # doesn't freeze the server.
        # huggingface_hub writes through symlinks: don't start into one
        if local_path.is_symlink():
            raise RuntimeError(f"{local_name} is a symlink; remove it and pull again")
        if local_path.exists() and (links := await asyncio.to_thread(find_symlinks, local_path)):
            raise RuntimeError(f"{local_name} contains symlinks or special files ({', '.join(links)}); "
                               f"delete the folder and pull again")
        # Download and check one fixed commit, so a push meanwhile can't mix them
        revision = await _in_daemon_thread(repo_revision, model_id)
        record["revision"] = revision
        await _in_daemon_thread(snapshot_download, repo_id=model_id, revision=revision,
                                local_dir=str(local_path))
        fingerprint = await _in_daemon_thread(verify_against_repo_and_fingerprint,
                                              model_id, local_path, revision)
        # The model may have been deleted (or re-pulled) meanwhile: only
        # complete the record this pull started
        current = _read_pull_records().get(local_name)
        if not (isinstance(current, dict) and current.get("started_at") == record["started_at"]
                and current.get("repo_id") == model_id):
            raise RuntimeError(f"the pull record for {local_name} changed during the download "
                               f"(deleted?); not marking it complete")
        # Only a finished pull counts as confirmed
        save_pull_record(local_name, {**record, "status": "complete",
                                      "pulled_at": datetime.now(timezone.utc).isoformat(),
                                      "fingerprint": fingerprint})
        logger.info(f"Pulled {model_id!r} into {local_name!r}")
    except Exception as e:
        logger.error(f"Pull of {model_id!r} failed: {e}")
        raise
    finally:
        _pulls_in_progress.discard(local_name)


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

    # One pull per folder at a time. Checked and claimed with no await in
    # between, so two requests can't both pass.
    if local_name in _pulls_in_progress:
        logger.warning(f"REFUSED pull: {model_id!r} - a pull into {local_name!r} is already running")
        raise HTTPException(status_code=409, detail=(
            f"A download into '{local_name}' is already running; wait for it to finish."))
    record = {"repo_id": model_id, "org": org, "status": "downloading",
              "started_at": datetime.now(timezone.utc).isoformat()}
    try:
        save_pull_record(local_name, record)
    except PullRecordsUnreadable as e:
        raise HTTPException(status_code=409, detail=str(e))
    _pulls_in_progress.add(local_name)

    # The download runs as its own task, not inside the response: if the
    # client disconnects it still finishes and its record is still written,
    # and the folder stays claimed until then.
    task = asyncio.create_task(_run_pull(model_id, record, local_path))
    _pull_tasks.add(task)
    task.add_done_callback(_pull_tasks.discard)

    async def download_stream():
        yield json.dumps({"status": f"pulling {model_id}"}) + "\n"
        yield json.dumps({"status": f"downloading to {local_path}"}) + "\n"
        try:
            await asyncio.shield(task)
            yield json.dumps({"status": "success", "model": local_name}) + "\n"
        except asyncio.CancelledError:
            logger.info(f"Client stopped waiting for pull of {model_id!r}; it continues in the background")
            raise
        except Exception as e:
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(
        download_stream(),
        media_type="application/x-ndjson"
    )


def _refuse_if_pull_running(model_name: str):
    if model_name in _pulls_in_progress or model_name.removesuffix(".gguf") in _pulls_in_progress:
        logger.warning(f"REFUSED delete: name={model_name!r} - a pull into it is running")
        raise HTTPException(status_code=409, detail=(
            f"A download into '{model_name}' is running; wait for it to finish, then delete."))


def _clear_unfinished_pull(name: str) -> bool:
    """Remove what a pull that never finished left behind (its record and
    a partial folder with no config.json), so the name can be used again.
    Only for records not marked complete; a symlink is never followed."""
    record = _read_pull_records().get(name)  # damaged file: raises, nothing deleted
    if not isinstance(record, dict) or record.get("status") == "complete":
        return False
    path = MODELS_DIR / name
    if path.is_symlink():
        return False
    if path.exists():
        if not (path.is_dir() and _is_direct_child_of_models_dir(path)):
            return False
        import shutil
        # The unresolved path: rmtree refuses a symlink there, so swapping one
        # in after the checks above can't redirect the delete
        logger.info(f"Deleting unfinished pull folder {name!r} at {path}")
        shutil.rmtree(path)
    save_pull_record(name, None)
    return True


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

    _refuse_if_pull_running(model_name)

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
        _refuse_if_pull_running(model_name)  # one may have started during the await
        try:
            cleared = _clear_unfinished_pull(model_name)
        except PullRecordsUnreadable as e:
            raise HTTPException(status_code=409, detail=str(e))
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"Could not delete {model_name}: {e}")
        if cleared:
            return {"status": "deleted", "model": model_name}
        raise HTTPException(status_code=404, detail=f"Model not found: {model_name}")

    await unload_if_loaded()
    _refuse_if_pull_running(model_name)  # one may have started during the await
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
    if _pulls_in_progress:
        logger.warning(f"Stopping with pulls unfinished: {sorted(_pulls_in_progress)} "
                       f"(their records stay 'downloading'; pull again to finish them)")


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
    add_configured_host(args.host)
    if args.host != DEFAULT_HOST:
        logger.warning(f"Listening on {args.host}, not just this machine. There is no login on this API.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
