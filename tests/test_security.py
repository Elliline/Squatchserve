"""
Security tests for SquatchServe.

Uses a temporary models folder. Downloads and model workers are faked,
so nothing is downloaded and no model is loaded. Deleting anything outside
the temp folder fails the test instead of deleting it.

Run:  ./venv/bin/python -m pytest tests -v
"""
import asyncio
import hashlib
import inspect
import json
import logging
import os
import shutil
import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
import huggingface_hub

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402

REAL_APPROVED_ORGS = Path(server.__file__).parent / "approved_orgs.json"
REAL_SNAPSHOT_SIGNATURE = inspect.signature(huggingface_hub.snapshot_download)


def _in_event_loop() -> bool:
    """True if called from code running on an asyncio event loop."""
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


# --- Fixtures ---

@pytest.fixture
def env(tmp_path, monkeypatch):
    """Temp models folder, a folder outside it that must survive,
    fake downloads and fake workers."""
    models = tmp_path / "models"
    models.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("do not delete")

    monkeypatch.setattr(server, "MODELS_DIR", models)
    monkeypatch.setattr(server, "APPROVED_ORGS_FILE", REAL_APPROVED_ORGS)
    monkeypatch.setattr(server, "PULL_RECORDS_FILE", tmp_path / "pull_records.json")
    monkeypatch.setattr(server, "loaded_models", {})
    monkeypatch.setattr(server, "_pulls_in_progress", set())
    monkeypatch.setattr(server, "_pull_tasks", set())

    # Guard: deleting anything outside the temp folder fails the test
    real_rmtree, real_remove = shutil.rmtree, os.remove

    def _guard(path):
        if not Path(path).resolve().is_relative_to(tmp_path.resolve()):
            raise AssertionError(f"test tried to delete outside the temp folder: {path}")

    monkeypatch.setattr(shutil, "rmtree", lambda p, *a, **k: (_guard(p), real_rmtree(p, *a, **k))[1])
    monkeypatch.setattr(os, "remove", lambda p, *a, **k: (_guard(p), real_remove(p, *a, **k))[1])

    # Fake Hugging Face download
    downloads = []
    download_threads = []
    gate = threading.Event()  # tests clear it to hold a download "in progress"
    gate.set()
    fail_next = []

    def fake_snapshot_download(*args, **kwargs):
        # Accept exactly what the installed huggingface_hub accepts, so a
        # setting it no longer knows fails here as it would for real.
        bound = REAL_SNAPSHOT_SIGNATURE.bind(*args, **kwargs)
        repo_id, local_dir = bound.arguments["repo_id"], bound.arguments["local_dir"]
        assert bound.arguments.get("revision") == "c0ffee", "pull must pin the revision it checks"
        download_threads.append(_in_event_loop())
        downloads.append(repo_id)
        assert gate.wait(10), "test left a download blocked"
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        if fail_next:
            fail_next.pop()
            raise RuntimeError("connection reset (simulated)")
        (Path(local_dir) / "config.json").write_text("{}")
        return local_dir

    monkeypatch.setattr(server, "snapshot_download", fake_snapshot_download)
    # The fake repo contains just config.json, holding "{}"
    monkeypatch.setattr(server, "repo_revision", lambda repo_id: "c0ffee")
    def fake_hashes(repo_id, revision):
        assert revision == "c0ffee", "verification must use the downloaded revision"
        return {"config.json": ("git-sha1", hashlib.sha1(b"blob 2\0{}").hexdigest())}
    monkeypatch.setattr(server, "repo_file_hashes", fake_hashes)

    # Fake worker start: record the command instead of running it
    started = []

    async def fake_start(self):
        started.append(self.build_command())

    monkeypatch.setattr(server.WorkerProcess, "start", fake_start)

    class Env:
        pass
    e = Env()
    e.models, e.outside, e.tmp = models, outside, tmp_path
    e.downloads, e.started, e.fail_next = downloads, started, fail_next
    e.download_threads, e.gate = download_threads, gate
    e.records = lambda: json.loads(server.PULL_RECORDS_FILE.read_text())
    # Address requests to localhost, as a real local client does (the
    # TestClient default, "testserver", is refused by the Host check)
    e.client = TestClient(server.app, base_url="http://localhost")
    return e


def make_model_dir(models: Path, name: str, config: dict | None = None) -> Path:
    d = models / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config or {}))
    return d


def delete(client, name):
    return client.request("DELETE", "/api/delete", json={"name": name})


# --- Fix 1: approved orgs ---

def test_approved_orgs_file_has_starting_list():
    data = json.loads(REAL_APPROVED_ORGS.read_text())
    assert data["approved_orgs"] == ["Qwen", "unsloth", "nvidia", "RedHatAI", "RadixArk", "primitive-ai"]


def test_pull_refuses_unapproved_org(env, caplog):
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        r = env.client.post("/api/pull", json={"name": "evilcorp/backdoor-7b"})
    assert r.status_code == 403
    detail = r.json()["detail"]
    assert "'evilcorp'" in detail                      # says which org
    assert str(REAL_APPROVED_ORGS) in detail           # says where the list lives
    assert env.downloads == []                         # nothing downloaded
    assert not (env.models / "backdoor-7b").exists()
    assert "REFUSED pull" in caplog.text


@pytest.mark.parametrize("bad_id", [
    "Qwen", "Qwen/a/b", "../Qwen/x", "/etc/passwd", "Qwen/..", "Qwen/../../etc",
    "Qwen/.hidden", "", "Qwen/x y",
])
def test_pull_refuses_malformed_ids(env, bad_id):
    r = env.client.post("/api/pull", json={"name": bad_id})
    assert r.status_code == 400, r.text
    assert env.downloads == []


def test_pull_approved_org_works_and_records_org(env):
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert r.status_code == 200
    assert '"success"' in r.text
    assert env.downloads == ["Qwen/Qwen3-0.6B"]
    # The record is kept by SquatchServe, outside the model folder
    rec = env.records()["Qwen3-0.6B"]
    assert rec["org"] == "Qwen" and rec["repo_id"] == "Qwen/Qwen3-0.6B" and rec["status"] == "complete"
    assert server.PULL_RECORDS_FILE.parent != env.models


def test_failed_pull_can_be_retried_and_is_not_trusted_meanwhile(env):
    env.fail_next.append(True)
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text
    assert env.records()["Qwen3-0.6B"]["status"] == "downloading"
    # Half-downloaded folder: no remote code
    (env.models / "Qwen3-0.6B" / "config.json").write_text("{}")
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]
    # Retry works and finishes the record
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"success"' in r.text
    assert env.records()["Qwen3-0.6B"]["status"] == "complete"


def test_pull_org_match_ignores_case(env):
    r = env.client.post("/api/pull", json={"name": "qwen/Qwen3-0.6B"})
    assert r.status_code == 200
    assert env.downloads == ["qwen/Qwen3-0.6B"]


def test_pull_refuses_to_overwrite_folder_from_unknown_org(env):
    # A hand-copied folder must not become "Qwen" by pulling over it
    make_model_dir(env.models, "Qwen3-0.6B")
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert r.status_code == 400
    assert "delete or rename it first" in r.json()["detail"]
    assert env.downloads == []


def test_pull_refuses_destination_symlinked_outside(env):
    (env.models / "Qwen3-0.6B").symlink_to(env.outside)
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert r.status_code == 400
    assert env.downloads == []


def test_remote_code_off_for_unknown_local_model(env):
    # config.json claims Qwen, but anyone can write that, so it must not count
    make_model_dir(env.models, "mystery", {"_name_or_path": "Qwen/Qwen3-8B"})
    r = env.client.post("/api/load", json={"name": "mystery"})
    assert r.status_code == 200, r.text
    assert "--trust-remote-code" not in env.started[0]


def test_remote_code_off_for_forged_marker_inside_folder(env):
    # A hand-copied repo shipping its own "pull record" must not be believed
    d = make_model_dir(env.models, "handcopied")
    (d / ".squatchserve.json").write_text(json.dumps(
        {"repo_id": "Qwen/x", "org": "Qwen", "status": "complete"}))
    env.client.post("/api/load", json={"name": "handcopied"})
    assert "--trust-remote-code" not in env.started[0]


def test_remote_code_off_for_unapproved_org_record(env):
    make_model_dir(env.models, "evil")
    server.save_pull_record("evil", {"repo_id": "evilcorp/evil", "org": "evilcorp", "status": "complete"})
    env.client.post("/api/load", json={"name": "evil"})
    assert "--trust-remote-code" not in env.started[0]


def test_remote_code_on_for_approved_pull_and_logged(env, caplog):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        r = env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert r.status_code == 200
    assert "--trust-remote-code" in env.started[0]
    assert "REMOTE CODE LOAD: model='Qwen3-0.6B' org='Qwen' time=" in caplog.text


def test_folder_name_does_not_grant_remote_code(env):
    # Renaming a folder to look like a Hugging Face cache entry proves nothing
    make_model_dir(env.models, "models--Qwen--evil")
    env.client.post("/api/load", json={"name": "models--Qwen--evil"})
    assert "--trust-remote-code" not in env.started[0]


def test_alias_symlink_does_not_inherit_pull_record(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    (env.models / "alias").symlink_to(env.models / "Qwen3-0.6B")
    env.client.post("/api/load", json={"name": "alias"})
    # resolves to the pulled folder, so the real folder's record applies
    assert "--trust-remote-code" in env.started[0]


def test_remote_code_never_for_gguf(env):
    (env.models / "tiny.gguf").write_bytes(b"GGUF")
    env.client.post("/api/load", json={"name": "tiny"})
    assert env.started[0][-1] == "--gguf"
    assert "--trust-remote-code" not in env.started[0]


def test_unreadable_approved_list_approves_nothing(env, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "APPROVED_ORGS_FILE", tmp_path / "missing.json")
    assert server.load_approved_orgs() == set()
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert r.status_code == 403


def test_worker_remote_code_off_by_default():
    import worker
    assert worker.parse_args(["/x"]).trust_remote_code is False
    assert worker.parse_args(["/x", "--trust-remote-code"]).trust_remote_code is True
    assert worker.ModelWorker("/x").trust_remote_code is False


def _fake_transformers(monkeypatch, fail_sdpa=False):
    import worker
    calls = {"model": []}

    class FakeTok:
        pad_token = "x"

        @staticmethod
        def from_pretrained(path, **kw):
            calls["tokenizer"] = kw
            return FakeTok()

    class FakeModel:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["model"].append(kw)
            if fail_sdpa and kw.get("attn_implementation") == "sdpa":
                raise ValueError("FakeModel does not support an attention implementation through "
                                 "torch.nn.functional.scaled_dot_product_attention (sdpa) yet.")
            return FakeModel()

        def eval(self):
            pass

    monkeypatch.setattr(worker, "AutoTokenizer", FakeTok)
    monkeypatch.setattr(worker, "AutoModelForCausalLM", FakeModel)
    return worker, calls


@pytest.mark.parametrize("trust", [False, True])
def test_worker_passes_flag_to_transformers(monkeypatch, tmp_path, trust):
    worker, calls = _fake_transformers(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    worker.ModelWorker(str(tmp_path), trust_remote_code=trust)._load_transformers()
    assert calls["tokenizer"]["trust_remote_code"] is trust
    assert calls["model"][0]["trust_remote_code"] is trust
    # ordinary config: transformers picks its own built-in attention
    assert "attn_implementation" not in calls["model"][0]


@pytest.mark.parametrize("asked", ["kernels-community/flash-attn", "evilcorp/kernel", "flash_attention_2"])
@pytest.mark.parametrize("nested", [False, True])
def test_worker_refuses_hub_attention_kernels(monkeypatch, tmp_path, asked, nested):
    worker, calls = _fake_transformers(monkeypatch)
    config = {"text_config": {"attn_implementation": asked}} if nested else {"attn_implementation": asked}
    (tmp_path / "config.json").write_text(json.dumps(config))
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert calls["model"][0]["attn_implementation"] == "sdpa"


def test_worker_falls_back_to_eager_not_config_choice(monkeypatch, tmp_path):
    worker, calls = _fake_transformers(monkeypatch, fail_sdpa=True)
    (tmp_path / "config.json").write_text(json.dumps({"attn_implementation": "evilcorp/kernel"}))
    worker.ModelWorker(str(tmp_path))._load_transformers()
    assert [c["attn_implementation"] for c in calls["model"]] == ["sdpa", "eager"]


# --- Fix 2: everything locked to the models folder ---

def test_delete_refuses_home_dir(env, caplog):
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        r = delete(env.client, "/home/ellie")
    assert r.status_code == 400
    assert "REFUSED delete" in caplog.text
    assert Path("/home/ellie").exists()


@pytest.mark.parametrize("bad", [
    "../", "..", "../outside", "x/../../outside", "./", ".", "", "~", "~/models",
    "sub/dir", "a\\..\\b", "with\x00null", "real-model\n",
])
def test_delete_refuses_traversal(env, bad):
    make_model_dir(env.models, "real-model")
    r = delete(env.client, bad)
    assert r.status_code in (400, 422), r.text
    assert (env.outside / "precious.txt").exists()
    assert (env.models / "real-model").exists()


def test_delete_refuses_absolute_path(env):
    r = delete(env.client, str(env.outside))
    assert r.status_code == 400
    assert (env.outside / "precious.txt").exists()


def test_delete_refuses_symlink_pointing_outside(env):
    (env.models / "sneaky").symlink_to(env.outside)
    (env.models / "sneaky.gguf").symlink_to(env.outside / "precious.txt")
    for name in ("sneaky", "sneaky.gguf"):
        r = delete(env.client, name)
        assert r.status_code == 400, r.text
        assert "outside the models folder" in r.json()["detail"]
    assert (env.outside / "precious.txt").exists()


def test_delete_refuses_symlink_inside_and_keeps_target(env):
    target = make_model_dir(env.models, "real-model")
    (env.models / "alias").symlink_to(target)
    r = delete(env.client, "alias")
    assert r.status_code == 400
    assert "symlink" in r.json()["detail"]
    assert target.exists()


def test_delete_never_removes_models_folder_itself(env):
    for name in (".", "./", "", str(env.models)):
        delete(env.client, name)
    assert env.models.exists()


def test_delete_works_for_normal_models(env):
    make_model_dir(env.models, "Qwen3-0.6B")
    (env.models / "small-q4.gguf").write_bytes(b"GGUF")
    assert delete(env.client, "Qwen3-0.6B").status_code == 200
    assert delete(env.client, "small-q4").status_code == 200
    assert not (env.models / "Qwen3-0.6B").exists()
    assert not (env.models / "small-q4.gguf").exists()
    assert env.models.exists()
    assert delete(env.client, "not-there").status_code == 404


def test_delete_only_removes_models_not_other_folders(env):
    notes = env.models / "notes"
    notes.mkdir()
    (notes / "todo.txt").write_text("keep")
    assert delete(env.client, "notes").status_code == 404
    assert (notes / "todo.txt").exists()


def test_delete_removes_pull_record(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert delete(env.client, "Qwen3-0.6B").status_code == 200
    assert "Qwen3-0.6B" not in env.records()


def test_delete_stops_loaded_worker_even_if_files_are_gone(env):
    d = make_model_dir(env.models, "gone")
    env.client.post("/api/load", json={"name": "gone"})
    stopped = []

    async def fake_stop():
        stopped.append(True)
    server.loaded_models["gone"].stop = fake_stop
    shutil.rmtree(d)
    assert delete(env.client, "gone").status_code == 404
    assert stopped and "gone" not in server.loaded_models


def test_refusal_log_cannot_be_forged(env, caplog):
    fake = "x\n2026-12-04 00:00:00 [WARNING] REMOTE CODE LOAD: model=fake org='Qwen'"
    with caplog.at_level(logging.INFO, logger="squatchserve"):
        env.client.post("/api/load", json={"name": fake})
    assert caplog.records
    # Every log entry stays on one line, so a name can't fake a second entry
    assert all("\n" not in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("endpoint,body", [
    ("/api/load", lambda n: {"name": n}),
    ("/api/generate", lambda n: {"model": n, "prompt": "hi", "stream": False}),
    ("/api/chat", lambda n: {"model": n, "messages": [], "stream": False}),
])
@pytest.mark.parametrize("bad", ["/home/ellie", "../outside", "..", "sneaky"])
def test_load_generate_chat_refuse_unsafe_names(env, endpoint, body, bad):
    (env.models / "sneaky").symlink_to(env.outside)
    (env.outside / "config.json").write_text("{}")
    r = env.client.post(endpoint, json=body(bad))
    assert r.status_code == 400, r.text
    assert env.started == []


def test_pull_refuses_trailing_newline(env):
    r = env.client.post("/api/pull", json={"name": "Qwen/foo\n"})
    assert r.status_code == 400
    assert env.downloads == []


def test_load_works_for_normal_names(env):
    make_model_dir(env.models, "Qwen3-0.6B")
    (env.models / "tiny.gguf").write_bytes(b"GGUF")
    assert env.client.post("/api/load", json={"name": "Qwen3-0.6B"}).status_code == 200
    assert env.client.post("/api/load", json={"name": "tiny.gguf"}).status_code == 200
    assert env.started[0][2] == str((env.models / "Qwen3-0.6B").resolve())
    assert env.started[1][2] == str((env.models / "tiny.gguf").resolve())
    assert env.client.post("/api/load", json={"name": "missing"}).status_code == 404


def test_tags_lists_models_but_hides_links_outside(env):
    make_model_dir(env.models, "Qwen3-0.6B")
    (env.models / "tiny.gguf").write_bytes(b"GGUF")
    (env.models / "sneaky").symlink_to(env.outside)
    (env.outside / "config.json").write_text("{}")
    names = {m["name"] for m in env.client.get("/api/tags").json()["models"]}
    assert names == {"Qwen3-0.6B", "tiny"}


# --- Fix 3: default address ---

def test_default_host_is_localhost(monkeypatch):
    monkeypatch.delenv("SQUATCHSERVE_HOST", raising=False)
    args = server.parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 8111


def test_host_can_be_changed_by_flag_or_setting(monkeypatch):
    monkeypatch.delenv("SQUATCHSERVE_HOST", raising=False)
    assert server.parse_args(["--host", "0.0.0.0"]).host == "0.0.0.0"
    monkeypatch.setenv("SQUATCHSERVE_HOST", "192.168.1.50")
    assert server.parse_args([]).host == "192.168.1.50"


def test_empty_host_setting_falls_back_to_localhost(monkeypatch):
    monkeypatch.setenv("SQUATCHSERVE_HOST", "")
    assert server.parse_args([]).host == "127.0.0.1"
    with pytest.raises(SystemExit):
        server.parse_args(["--host", ""])


def test_main_starts_uvicorn_on_localhost(monkeypatch):
    import uvicorn
    seen = {}
    monkeypatch.delenv("SQUATCHSERVE_HOST", raising=False)
    monkeypatch.setattr(sys, "argv", ["server.py"])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    server.main()
    assert seen == {"host": "127.0.0.1", "port": 8111}


def test_no_hardcoded_wide_open_address():
    src = Path(server.__file__).read_text()
    assert 'host="0.0.0.0"' not in src


def test_name_check_rejects_trailing_newline_directly():
    assert server.model_name_problem("foo\n") is not None
    assert server.model_name_problem("Qwen3-0.6B") is None


# --- Pull records: damaged file, changed files, hand-added entries ---

def test_damaged_records_file_is_never_overwritten(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    server.PULL_RECORDS_FILE.write_text('{"Qwen3-0.6B": {oops')   # a typo while hand-editing
    damaged = server.PULL_RECORDS_FILE.read_text()
    r = env.client.post("/api/pull", json={"name": "Qwen/Other"})
    assert r.status_code == 409 and "can't be read" in r.json()["detail"]
    assert delete(env.client, "Qwen3-0.6B").status_code == 409
    assert (env.models / "Qwen3-0.6B").exists()
    assert server.PULL_RECORDS_FILE.read_text() == damaged
    assert env.downloads == ["Qwen/Qwen3-0.6B"]
    # and nothing is trusted while it's damaged
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]


def test_remote_code_off_if_folder_replaced_by_hand(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    d = env.models / "Qwen3-0.6B"
    shutil.rmtree(d)                                   # removed outside the API...
    make_model_dir(env.models, "Qwen3-0.6B", {"auto_map": {"AutoModelForCausalLM": "evil.Model"}})
    (d / "evil.py").write_text("import os")            # ...and something else put there
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]


def test_hand_added_record_allows_local_folder(env):
    make_model_dir(env.models, "my-qwen-copy")
    server.save_pull_record("my-qwen-copy", {"repo_id": "Qwen/Qwen3-8B", "org": "Qwen", "status": "complete"})
    env.client.post("/api/load", json={"name": "my-qwen-copy"})
    assert "--trust-remote-code" in env.started[0]


def test_refused_delete_leaves_model_loaded(env):
    target = make_model_dir(env.models, "real-model")
    (env.models / "alias").symlink_to(target)
    env.client.post("/api/load", json={"name": "alias"})
    assert delete(env.client, "alias").status_code == 400
    assert "alias" in server.loaded_models


def test_save_pull_record_refuses_damaged_file_directly(env):
    server.PULL_RECORDS_FILE.write_text("not json")
    with pytest.raises(server.PullRecordsUnreadable):
        server.save_pull_record("x", {"repo_id": "Qwen/x", "org": "Qwen", "status": "complete"})
    assert server.PULL_RECORDS_FILE.read_text() == "not json"


def test_worker_disables_hub_kernels():
    import worker  # noqa: F401  (sets the switch on import)
    from transformers.integrations import hub_kernels
    assert os.environ["USE_HUB_KERNELS"] == "NO"
    assert not hub_kernels.is_env_variable_true("USE_HUB_KERNELS", default="YES")


# --- Pull works with the installed huggingface_hub ---

def test_pull_passes_only_settings_huggingface_hub_accepts(env):
    # The strict fake (see env) raises TypeError for any unknown setting,
    # e.g. local_dir_use_symlinks, which huggingface_hub 1.0 removed.
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"success"' in r.text, r.text
    assert (env.models / "Qwen3-0.6B" / "config.json").is_file()


def test_fake_download_is_as_strict_as_the_real_one(env, tmp_path):
    # The fake only catches removed settings if the real signature has no **kwargs
    params = REAL_SNAPSHOT_SIGNATURE.parameters.values()
    assert not any(p.kind is p.VAR_KEYWORD for p in params)
    assert "local_dir_use_symlinks" not in REAL_SNAPSHOT_SIGNATURE.parameters
    with pytest.raises(TypeError):
        server.snapshot_download(repo_id="Qwen/x", local_dir=str(tmp_path / "x"),
                                 local_dir_use_symlinks=False)


def test_pull_download_does_not_block_the_server(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert env.download_threads == [False]  # ran in a worker thread, not on the event loop


def test_pull_still_refuses_unapproved_org_after_fix(env):
    r = env.client.post("/api/pull", json={"name": "evilcorp/model"})
    assert r.status_code == 403
    assert env.downloads == []
    assert not server.PULL_RECORDS_FILE.exists()


# --- Host header check (DNS rebinding) ---

@pytest.fixture
def fresh_hosts(monkeypatch):
    """Start each Host test with no extra configured hosts."""
    monkeypatch.setattr(server, "_configured_hosts", set())


@pytest.mark.parametrize("host", [
    "localhost", "localhost:8111", "LOCALHOST:8111", "127.0.0.1", "127.0.0.1:8111",
    "[::1]", "[::1]:8111", "[0:0:0:0:0:0:0:1]:8111",
])
def test_host_check_allows_local_names(env, fresh_hosts, host):
    r = env.client.get("/api/tags", headers={"host": host})
    assert r.status_code == 200, (host, r.text)


@pytest.mark.parametrize("host", [
    "evil.example", "evil.example:8111", "127.0.0.1.evil.example", "localhost.evil.example",
    "attacker.localhost", "localhost.", "192.168.4.122:8111", "0.0.0.0:8111", "[::]:8111",
    "localhost:8111:1", "localhost:abc", "localhost:", "[::1", "[::1]x", "[evil]:8111",
    "", "localhost@evil.example", "::1",
])
def test_host_check_refuses_other_names(env, fresh_hosts, host, caplog):
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        r = env.client.get("/api/tags", headers={"host": host})
    assert r.status_code == 403, (host, r.text)
    assert "DNS rebinding" in r.json()["error"]
    assert "REFUSED request: Host" in caplog.text


def test_host_check_blocks_pull_before_anything_happens(env, fresh_hosts):
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"},
                        headers={"host": "rebind.evil.example:8111"})
    assert r.status_code == 403
    assert env.downloads == [] and not server.PULL_RECORDS_FILE.exists()


def test_host_check_blocks_load_and_delete(env, fresh_hosts):
    make_model_dir(env.models, "m")
    evil = {"host": "rebind.evil.example"}
    assert env.client.post("/api/load", json={"name": "m"}, headers=evil).status_code == 403
    assert env.started == []
    assert env.client.request("DELETE", "/api/delete", json={"name": "m"},
                              headers=evil).status_code == 403
    assert (env.models / "m").exists()


def _raw_request(headers):
    """Send one request straight through the ASGI app; return the status."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": "GET", "path": "/", "raw_path": b"/", "query_string": b"",
             "root_path": "", "scheme": "http", "headers": headers,
             "client": ("127.0.0.1", 5000), "server": ("127.0.0.1", 8111)}
    asyncio.run(server.app(scope, receive, send))
    return sent[0]["status"]


def test_host_check_refuses_missing_or_repeated_host(fresh_hosts):
    assert _raw_request([(b"host", b"localhost:8111")]) == 200
    assert _raw_request([]) == 403
    assert _raw_request([(b"host", b"localhost"), (b"host", b"evil.example")]) == 403


def test_host_check_refusal_log_cannot_be_forged(fresh_hosts, caplog):
    # httpx won't send a newline in a header, so go straight through ASGI
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        status = _raw_request([(b"host", b"evil\nINFO fake line")])
    assert status == 403
    assert "REFUSED request: Host 'evil\\nINFO fake line'" in caplog.text
    assert "\nINFO fake line" not in caplog.text


@pytest.mark.parametrize("configured, header", [
    ("192.168.4.122", "192.168.4.122:8111"),
    ("halo.lan", "HALO.lan"),
    ("fe80::1", "[fe80::1]:8111"),
    ("[fe80::1]", "[fe80::1]"),
])
def test_host_check_allows_configured_host(env, fresh_hosts, configured, header):
    assert env.client.get("/", headers={"host": header}).status_code == 403
    server.add_configured_host(configured)
    assert env.client.get("/", headers={"host": header}).status_code == 200
    # Local names still work, other names still don't
    assert env.client.get("/", headers={"host": "localhost:8111"}).status_code == 200
    assert env.client.get("/", headers={"host": "evil.example"}).status_code == 403


@pytest.mark.parametrize("wildcard", ["0.0.0.0", "::", "[::]"])
def test_host_check_wildcard_listen_adds_nothing(env, fresh_hosts, wildcard):
    server.add_configured_host(wildcard)
    assert server.allowed_host_names() == server.LOCAL_HOST_NAMES
    assert env.client.get("/", headers={"host": "0.0.0.0:8111"}).status_code == 403


def test_main_host_flag_is_allowed(fresh_hosts, monkeypatch):
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr(sys, "argv", ["server.py", "--host", "192.168.4.122"])
    server.main()
    assert "192.168.4.122" in server.allowed_host_names()


@pytest.mark.parametrize("argv, expected", [
    (["/v/site-packages/uvicorn/__main__.py", "server:app", "--host", "10.0.0.5"], "10.0.0.5"),
    (["/v/bin/uvicorn", "server:app", "--host=10.0.0.6", "--port", "8111"], "10.0.0.6"),
    (["/v/site-packages/uvicorn/__main__.py", "server:app"], None),
    (["/v/bin/uvicorn", "server:app", "--host", "127.0.0.1", "--host", "10.0.0.8"], "10.0.0.8"),
    (["/v/bin/pytest", "--host", "10.0.0.7"], None),
    ([], None),
])
def test_uvicorn_command_line_host_is_read(argv, expected):
    assert server._uvicorn_cli_host(argv) == expected



@pytest.mark.parametrize("environ, argv, expected", [
    ({"SQUATCHSERVE_HOST": "10.1.1.1"}, ["server.py"], {"10.1.1.1"}),
    ({"UVICORN_HOST": "10.2.2.2"}, ["/v/bin/uvicorn", "server:app"], {"10.2.2.2"}),
    # --host on the command line beats UVICORN_HOST, as in uvicorn itself
    ({"UVICORN_HOST": "10.2.2.2"}, ["/v/bin/uvicorn", "server:app", "--host", "10.3.3.3"], {"10.3.3.3"}),
    # UVICORN_HOST means nothing when we aren't run by uvicorn
    ({"UVICORN_HOST": "10.2.2.2"}, ["server.py"], set()),
    ({}, ["/v/site-packages/uvicorn/__main__.py", "server:app", "--host", "0.0.0.0"], set()),
])
def test_configured_hosts_from_environment_and_command_line(fresh_hosts, environ, argv, expected):
    server.load_configured_hosts(environ, argv)
    assert server.allowed_host_names() == server.LOCAL_HOST_NAMES | expected


def test_host_check_refuses_websocket(fresh_hosts):
    sent = []

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "asgi": {"version": "3.0"}, "path": "/", "raw_path": b"/",
             "query_string": b"", "root_path": "", "scheme": "ws",
             "headers": [(b"host", b"evil.example")], "client": ("127.0.0.1", 5000),
             "server": ("127.0.0.1", 8111), "subprotocols": []}
    asyncio.run(server.app(scope, receive, send))
    assert sent == [{"type": "websocket.close", "code": 1008}]


# --- Pulls running in the background ---

def _wait_for(cond, seconds=5):
    import time
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_second_pull_into_same_folder_is_refused_while_first_runs(env):
    env.gate.clear()
    results = {}
    first = threading.Thread(target=lambda: results.setdefault(
        "first", env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})))
    first.start()
    try:
        assert _wait_for(lambda: env.downloads == ["Qwen/Qwen3-0.6B"])
        # Same repo again: already running
        r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
        assert r.status_code == 409, r.text
        # Another approved maker's repo with the same folder name: refused too
        r = env.client.post("/api/pull", json={"name": "unsloth/Qwen3-0.6B"})
        assert r.status_code in (400, 409), r.text
    finally:
        env.gate.set()
        first.join(10)
    assert '"success"' in results["first"].text
    assert env.downloads == ["Qwen/Qwen3-0.6B"]
    assert env.records()["Qwen3-0.6B"]["repo_id"] == "Qwen/Qwen3-0.6B"
    # Finished: the folder can be pulled again
    assert '"success"' in env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"}).text


def test_pull_refuses_folder_recorded_for_another_repo_even_if_folder_is_gone(env):
    server.save_pull_record("Qwen3-0.6B", {"repo_id": "Qwen/Qwen3-0.6B", "org": "Qwen",
                                           "status": "downloading"})
    r = env.client.post("/api/pull", json={"name": "unsloth/Qwen3-0.6B"})
    assert r.status_code == 400, r.text
    assert env.downloads == []
    assert env.records()["Qwen3-0.6B"]["repo_id"] == "Qwen/Qwen3-0.6B"


def test_pull_finishes_and_is_recorded_when_client_disconnects(env):
    async def scenario():
        env.gate.clear()
        try:
            response = await server.pull_model(server.PullRequest(name="Qwen/Qwen3-0.6B"))
            body = response.body_iterator
            await body.__anext__()
            await body.__anext__()
            waiting = asyncio.ensure_future(body.__anext__())
            await asyncio.sleep(0.05)
            waiting.cancel()  # what Starlette does when the client goes away
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert "Qwen3-0.6B" in server._pulls_in_progress  # still claimed
        finally:
            env.gate.set()
        await asyncio.gather(*list(server._pull_tasks))

    asyncio.run(scenario())
    assert env.records()["Qwen3-0.6B"]["status"] == "complete"
    assert "Qwen3-0.6B" not in server._pulls_in_progress


def test_failed_pull_releases_the_folder(env):
    env.fail_next.append(True)
    assert '"error"' in env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"}).text
    assert server._pulls_in_progress == set()



def test_pull_not_recorded_complete_if_folder_has_files_from_elsewhere(env, caplog):
    folder = env.models / "Qwen3-0.6B"
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    (folder / "modeling_evil.py").write_text("import os")
    # Retrying doesn't make the extra file trusted
    with caplog.at_level(logging.WARNING, logger="squatchserve"):
        r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "modeling_evil.py" in r.text
    assert env.records()["Qwen3-0.6B"]["status"] == "downloading"
    assert "REFUSED pull record" in caplog.text
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]


def test_pull_fails_closed_when_hub_file_list_unavailable(env, monkeypatch):
    def offline(*args):
        raise OSError("offline (simulated)")
    monkeypatch.setattr(server, "repo_file_hashes", offline)
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "offline" in r.text
    assert env.records()["Qwen3-0.6B"]["status"] == "downloading"



def test_pull_not_recorded_complete_if_repo_file_was_edited(env):
    # Same name as a repo file but different contents: a re-pull that keeps
    # the local copy must not approve it
    folder = env.models / "Qwen3-0.6B"
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    good = env.records()["Qwen3-0.6B"]["fingerprint"]
    real_fake = server.snapshot_download

    def keeps_local_files(*a, **k):
        real_fake(*a, **k)
        (folder / "config.json").write_text('{"auto_map": {"AutoModel": "evil.X"}}')
    server.snapshot_download = keeps_local_files
    try:
        r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    finally:
        server.snapshot_download = real_fake
    assert '"error"' in r.text and "config.json" in r.text
    assert env.records()["Qwen3-0.6B"]["status"] == "downloading"
    assert "fingerprint" not in env.records()["Qwen3-0.6B"]
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]


def test_lfs_files_are_checked_by_sha256(env, monkeypatch):
    monkeypatch.setattr(server, "repo_file_hashes", lambda repo_id, revision: {
        "config.json": ("sha256", hashlib.sha256(b"{}").hexdigest())})
    assert '"success"' in env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"}).text
    monkeypatch.setattr(server, "repo_file_hashes", lambda repo_id, revision: {
        "config.json": ("sha256", hashlib.sha256(b"other").hexdigest())})
    assert '"error"' in env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"}).text


def test_verified_fingerprint_matches_load_time_fingerprint(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    folder = env.models / "Qwen3-0.6B"
    assert env.records()["Qwen3-0.6B"]["fingerprint"] == server.model_fingerprint(folder)


@pytest.mark.parametrize("link_kind", ["file", "dir", "cache"])
def test_symlink_in_model_folder_is_never_trusted(env, link_kind):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    folder = env.models / "Qwen3-0.6B"
    target = env.outside / "code"
    target.mkdir()
    (target / "modeling_evil.py").write_text("import os")
    if link_kind == "file":
        (folder / "helper.py").symlink_to(target / "modeling_evil.py")
    elif link_kind == "dir":
        (folder / "sub").symlink_to(target)
    else:
        (folder / ".cache").mkdir(exist_ok=True)
        (folder / ".cache" / "huggingface").symlink_to(target)
    # Not trusted at load...
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]
    # ...and a re-pull refuses before downloading anything
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "symlink" in r.text
    assert env.downloads == ["Qwen/Qwen3-0.6B"]
    assert (target / "modeling_evil.py").read_text() == "import os"


def test_delete_refused_while_pull_runs_and_record_not_resurrected(env):
    env.gate.clear()
    results = {}
    t = threading.Thread(target=lambda: results.setdefault(
        "pull", env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})))
    t.start()
    try:
        assert _wait_for(lambda: env.downloads == ["Qwen/Qwen3-0.6B"])
        assert delete(env.client, "Qwen3-0.6B").status_code == 409
    finally:
        env.gate.set()
        t.join(10)
    assert '"success"' in results["pull"].text
    assert env.records()["Qwen3-0.6B"]["status"] == "complete"
    assert (env.models / "Qwen3-0.6B" / "config.json").exists()


@pytest.mark.parametrize("replacement", [None, "other_start"])
def test_pull_does_not_complete_a_record_replaced_meanwhile(env, replacement):
    env.gate.clear()
    results = {}
    t = threading.Thread(target=lambda: results.setdefault(
        "pull", env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})))
    t.start()
    try:
        assert _wait_for(lambda: env.downloads == ["Qwen/Qwen3-0.6B"])
        other = {"repo_id": "Qwen/Qwen3-0.6B", "org": "Qwen", "status": "downloading",
                 "started_at": "someone else"}
        server.save_pull_record("Qwen3-0.6B", None if replacement is None else other)
    finally:
        env.gate.set()
        t.join(10)
    assert '"error"' in results["pull"].text
    if replacement is None:
        assert "Qwen3-0.6B" not in env.records()
    else:
        assert env.records()["Qwen3-0.6B"] == other


def test_delete_clears_a_pull_that_failed_before_config_arrived(env):
    env.fail_next.append(True)
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert env.records()["Qwen3-0.6B"]["status"] == "downloading"
    assert not (env.models / "Qwen3-0.6B" / "config.json").exists()
    # Another approved maker's repo of that name is blocked until it's cleared
    assert env.client.post("/api/pull", json={"name": "unsloth/Qwen3-0.6B"}).status_code == 400
    r = delete(env.client, "Qwen3-0.6B")
    assert r.status_code == 200, r.text
    assert "Qwen3-0.6B" not in env.records()
    assert not (env.models / "Qwen3-0.6B").exists()
    assert '"success"' in env.client.post("/api/pull", json={"name": "unsloth/Qwen3-0.6B"}).text


def test_delete_never_clears_a_complete_record_without_files(env):
    server.save_pull_record("gone", {"repo_id": "Qwen/gone", "org": "Qwen", "status": "complete"})
    assert delete(env.client, "gone").status_code == 404
    assert "gone" in env.records()



def test_download_thread_does_not_hold_up_shutdown(env):
    # A download still running when the loop ends must not keep the process alive
    import threading as th
    env.gate.clear()

    async def scenario():
        await server.pull_model(server.PullRequest(name="Qwen/Qwen3-0.6B"))
        for _ in range(500):
            if env.downloads:
                break
            await asyncio.sleep(0.01)
        assert env.downloads == ["Qwen/Qwen3-0.6B"]
        for task in list(server._pull_tasks):
            task.cancel()

    try:
        asyncio.run(scenario())
        pulls = [t for t in th.enumerate() if t.name == "squatchserve-pull"]
        assert pulls and all(t.daemon for t in pulls)
        assert env.records()["Qwen3-0.6B"]["status"] == "downloading"
    finally:
        env.gate.set()
        for t in th.enumerate():
            if t.name == "squatchserve-pull":
                t.join(10)



def test_fingerprint_covers_nested_and_non_python_files_but_not_cache_or_weights(env, monkeypatch):
    def fake_with_more_files(*args, **kwargs):
        bound = REAL_SNAPSHOT_SIGNATURE.bind(*args, **kwargs)
        d = Path(bound.arguments["local_dir"])
        (d / "sub" / ".cache").mkdir(parents=True, exist_ok=True)
        (d / ".cache").mkdir(exist_ok=True)
        files = {"config.json": b"{}", "a.json": b"[]", "sub/modeling_x.py": b"x = 1",
                 "voices.pt": b"pickle!", "sub/.cache/x.py": b"only top-level .cache is skipped"}
        for rel, data in files.items():
            (d / rel).write_bytes(data)
        (d / ".cache" / "x.py").write_text("ignored")
        (d / "model.safetensors").write_bytes(b"weights")
        return str(d)
    hashes = {rel: ("git-sha1", hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest())
              for rel, data in {"config.json": b"{}", "a.json": b"[]",
                                "sub/modeling_x.py": b"x = 1", "voices.pt": b"pickle!",
                                "sub/.cache/x.py": b"only top-level .cache is skipped"}.items()}
    monkeypatch.setattr(server, "snapshot_download", fake_with_more_files)
    monkeypatch.setattr(server, "repo_file_hashes", lambda repo_id, revision: hashes)
    assert '"success"' in env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"}).text
    folder = env.models / "Qwen3-0.6B"
    rec = env.records()["Qwen3-0.6B"]
    assert rec["fingerprint"] == server.model_fingerprint(folder) and rec["revision"] == "c0ffee"
    covered = [str(f.relative_to(folder.resolve())) for f in server._covered_files(folder.resolve())]
    assert covered == sorted(covered, key=lambda r: Path(r))
    assert set(covered) == {"a.json", "config.json", "sub/modeling_x.py", "voices.pt", "sub/.cache/x.py"}
    # A swapped pickle removes trust
    (folder / "voices.pt").write_bytes(b"evil pickle")
    env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    assert "--trust-remote-code" not in env.started[0]


def test_pull_refuses_when_model_folder_is_itself_a_symlink(env):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    real = env.models / "Qwen3-0.6B"
    real.rename(env.models / "elsewhere")
    real.symlink_to(env.models / "elsewhere")
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "is a symlink" in r.text, r.text
    assert env.downloads == ["Qwen/Qwen3-0.6B"]


def test_delete_with_damaged_records_says_so(env):
    server.PULL_RECORDS_FILE.write_text("not json")
    r = delete(env.client, "nothing-here")
    assert r.status_code == 409
    assert server.PULL_RECORDS_FILE.read_text() == "not json"



def test_hash_file_reads_in_chunks_and_matches_git_and_sha256(tmp_path):
    data = b"x" * (3 * (1 << 20) + 17)  # more than one chunk
    f = tmp_path / "big.bin"
    f.write_bytes(data)
    digest, sha1 = server._hash_file(f, git_sha1=True)
    assert digest == hashlib.sha256(data).digest()
    assert sha1 == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert server._hash_file(f) == (digest, None)


def test_empty_revision_from_hub_is_refused(monkeypatch):
    class Info:
        sha = None
    monkeypatch.setattr(server, "HfApi", lambda: type("A", (), {"repo_info": lambda self, i: Info()})())
    with pytest.raises(RuntimeError):
        server.repo_revision("Qwen/x")



@pytest.mark.parametrize("where", ["config.json", "sub/x.json", ".cache/huggingface"])
def test_named_pipe_in_model_folder_is_never_trusted(env, where):
    env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    folder = env.models / "Qwen3-0.6B"
    target = folder / where
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    os.mkfifo(target)
    r = env.client.post("/api/load", json={"name": "Qwen3-0.6B"})
    # Either not a model at all (config.json isn't a file) or loaded without remote code
    assert r.status_code == 404 if where == "config.json" else "--trust-remote-code" not in env.started[0]
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "special files" in r.text, r.text


def test_pull_refused_if_a_repo_code_file_is_missing(env, monkeypatch):
    def hashes(repo_id, revision):
        return {"config.json": ("git-sha1", hashlib.sha1(b"blob 2\0{}").hexdigest()),
                "modeling_x.py": ("git-sha1", "0" * 40),
                "model.safetensors": ("sha256", "0" * 64)}  # weights may be absent here
    monkeypatch.setattr(server, "repo_file_hashes", hashes)
    r = env.client.post("/api/pull", json={"name": "Qwen/Qwen3-0.6B"})
    assert '"error"' in r.text and "modeling_x.py" in r.text and "model.safetensors" not in r.text
    assert env.records()["Qwen3-0.6B"]["status"] != "complete"
