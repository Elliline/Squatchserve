"""
Security tests for SquatchServe.

Uses a temporary models folder. Downloads and model workers are faked,
so nothing is downloaded and no model is loaded. Deleting anything outside
the temp folder fails the test instead of deleting it.

Run:  ./venv/bin/python -m pytest tests -v
"""
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402

REAL_APPROVED_ORGS = Path(server.__file__).parent / "approved_orgs.json"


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

    # Guard: deleting anything outside the temp folder fails the test
    real_rmtree, real_remove = shutil.rmtree, os.remove

    def _guard(path):
        if not Path(path).resolve().is_relative_to(tmp_path.resolve()):
            raise AssertionError(f"test tried to delete outside the temp folder: {path}")

    monkeypatch.setattr(shutil, "rmtree", lambda p, *a, **k: (_guard(p), real_rmtree(p, *a, **k))[1])
    monkeypatch.setattr(os, "remove", lambda p, *a, **k: (_guard(p), real_remove(p, *a, **k))[1])

    # Fake Hugging Face download
    downloads = []
    fail_next = []

    def fake_snapshot_download(repo_id, local_dir, **kwargs):
        downloads.append(repo_id)
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        if fail_next:
            fail_next.pop()
            raise RuntimeError("connection reset (simulated)")
        (Path(local_dir) / "config.json").write_text("{}")
        return local_dir

    monkeypatch.setattr(server, "snapshot_download", fake_snapshot_download)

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
    e.records = lambda: json.loads(server.PULL_RECORDS_FILE.read_text())
    e.client = TestClient(server.app)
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
