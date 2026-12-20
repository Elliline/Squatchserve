#!/usr/bin/env python3
"""Long-context speed and word-for-word output against a SquatchServe test server (Halo, 2026-12-20).

usage: longctx.py <port> <model folder name> <out dir> <kind> <target tokens...>
  kind: chat  engineering notes (prose) + a short question
        code  Rust source + a request for a small function with tests
  The context is taken from git commit 7f93a62 of this repository (fixed, so every build gets the
  same prompt), cut at a line end to about <target> prompt tokens. The cut points are worked out
  once per kind (one calibration request) and kept in <out dir>/cuts-<kind>.json; later runs reuse
  them, so every build and mode is sent exactly the same text (its SHA-256 is recorded).

Greedy (temperature 0, penalties 0), thinking off, 256 tokens, streamed. Per length, 2 runs:
  ttft_s   time from sending the request to the first streamed piece (the prompt pass)
  tok_s    (tokens - 1) / (last piece time - first piece time), decode only, as sscheck.py
Writes <out dir>/longctx-<kind>-<label>.json (label from LONGCTX_LABEL); never overwrites a file.
Only talks to 127.0.0.1:<port> (no proxy).
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

REPO = os.path.join(os.path.expanduser("~"), "projects", "Squatchserve")
COMMIT = "7f93a62c02fd0fa5286b65a18321fe9888758b05"
SOURCES = {
    "chat": ["docs/engine-research.md", "rust/HANDOFF.md", "rust/MERGE-CHECK.md", "notes/halo-2026-12/qwen4-halo-baseline.md",
             "reports/halo-speed-3.md", "docs/dflash2.md", "notes/halo-2026-12/merge-dec6-halo.md",
             "notes/halo-2026-12/merge-dec6-halo-recheck.md", "notes/halo-2026-12/llamacpp-halo-qwen4.md",
             "notes/halo-2026-12/halo-speed-night2.md", "notes/halo-2026-12/qwen4-baseline/decisions.md"],
    "code": ["rust/crates/squatchserve-core/src/model.rs", "rust/crates/squatchserve-core/src/engine.rs",
             "rust/crates/squatchserve-core/src/backend.rs", "rust/crates/squatchserve-core/src/dflash.rs",
             "rust/crates/squatchserve-core/src/spec.rs"],
}
ASK = {
    "chat": ("Here are some engineering notes:\n\n", "\n\nIn one short, friendly paragraph, what is the most important lesson in these notes?"),
    "code": ("Here is part of a Rust code base:\n\n```rust\n", "\n```\n\nWrite a small Rust function `fn median(v: &mut [f64]) -> Option<f64>` in the same style, with two unit tests."),
}
MAX_TOKENS = 256
RUNS = 2

port, model, out, kind = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
targets = [int(t) for t in sys.argv[5:]]
if kind not in SOURCES or not targets or any(t < 100 or t > 200_000 for t in targets):
    sys.exit("usage: longctx.py <port> <model> <out> chat|code <target tokens...>")
label = os.environ.get("LONGCTX_LABEL", "run")
if not label.replace("-", "").replace("_", "").isalnum():
    sys.exit("bad LONGCTX_LABEL")
base = f"http://127.0.0.1:{port}"
os.makedirs(out, mode=0o700, exist_ok=True)
result_path = os.path.join(out, f"longctx-{kind}-{label}.json")
if os.path.exists(result_path):
    sys.exit(f"{result_path} exists")
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))


def corpus():
    parts = []
    for p in SOURCES[kind]:
        r = subprocess.run(["git", "-C", REPO, "show", f"{COMMIT}:{p}"], capture_output=True, check=True)
        parts.append(r.stdout.decode("utf-8"))
    return "\n\n".join(parts)


def body(msg, max_tokens, stream):
    b = {"model": model, "messages": [{"role": "user", "content": msg}], "max_tokens": max_tokens,
         "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1.0,
         "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        b.update({"stream": True, "stream_options": {"include_usage": True}})
    return json.dumps(b).encode()


def post(data, timeout=1800):
    req = urllib.request.Request(base + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def wait_ready():
    t0 = time.time()
    while time.time() - t0 < 1200:
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=10) as r:
                if any(m["id"] == model for m in json.loads(r.read())["data"]):
                    return
        except Exception:
            pass
        pid = os.environ.get("LONGCTX_SERVER_PID")
        if pid and not os.path.exists(f"/proc/{pid}"):
            sys.exit("the test server ended before it was ready (see its log)")
        time.sleep(5)
    sys.exit("server not ready")


def prompt(text, chars):
    cut = text[:chars]
    if chars < len(text):
        nl = cut.rfind("\n")
        cut = cut[: nl if nl > 0 else chars]
    head, tail = ASK[kind]
    return head + cut + tail


def cuts(text):
    """Characters of context per target, from one calibration request (kept for later runs)."""
    path = os.path.join(out, f"cuts-{kind}.json")
    if os.path.exists(path):
        saved = json.load(open(path))
        if not all(str(t) in saved["chars"] for t in targets):
            sys.exit(f"{path} has no cut for some of {targets}: measure the same lengths as before (or a new out dir)")
        return saved["chars"]
    probe = min(len(text), 60_000)
    with post(body(prompt(text, probe), 1, False)) as r:
        n = json.loads(r.read())["usage"]["prompt_tokens"]
    per_tok = probe / n
    chars = {str(t): min(len(text), int(t * per_tok)) for t in targets}
    if any(c >= len(text) for c in chars.values()):
        sys.exit(f"the {kind} text is too short for the longest target")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"chars_per_token": per_tok, "chars": chars}, f, indent=1)
    return chars


def one_run(msg):
    first = last = None
    n = ptoks = 0
    text = []
    t0 = time.perf_counter()
    with post(body(msg, MAX_TOKENS, True)) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                n = ev["usage"]["completion_tokens"]
                ptoks = ev["usage"].get("prompt_tokens", 0)
            for c in ev.get("choices") or []:
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    if not first or last <= first or n < 2:
        raise RuntimeError("no streamed tokens")
    return {"prompt_tokens": ptoks, "tokens": n, "ttft_s": first - t0, "tok_s": (n - 1) / (last - first), "text": "".join(text)}


wait_ready()
text = corpus()
cut = cuts(text)
with post(body("Say hi.", 16, False)) as r:  # warm-up
    r.read()
res = {"label": label, "kind": kind, "commit_of_text": COMMIT, "lengths": []}
for t in targets:
    msg = prompt(text, cut[str(t)])
    runs = []
    for _ in range(RUNS):
        time.sleep(int(os.environ.get("LONGCTX_COOL", "5")))
        runs.append(one_run(msg))
    same = len({r["text"] for r in runs}) == 1
    entry = {"target": t, "prompt_sha256": hashlib.sha256(msg.encode()).hexdigest(), "prompt_tokens": runs[0]["prompt_tokens"],
             "tokens": runs[0]["tokens"], "ttft_s": sorted(r["ttft_s"] for r in runs), "tok_s": sorted(r["tok_s"] for r in runs),
             "same_text_every_run": same, "text": runs[0]["text"], "texts": [r["text"] for r in runs] if not same else None}
    res["lengths"].append(entry)
    print(label, kind, f"~{t}", f"prompt {entry['prompt_tokens']}", f"ttft {min(entry['ttft_s']):.2f} s",
          f"{max(entry['tok_s']):.1f} tok/s", [round(x, 1) for x in entry["tok_s"]], "tokens", entry["tokens"],
          "same" if same else "DIFFERENT", flush=True)
fd = os.open(result_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(res, f, indent=1)
