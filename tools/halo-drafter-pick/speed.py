#!/usr/bin/env python3
"""Short-chat speed per kind of chat against a SquatchServe test server (Halo, 2026-12-20).

usage: speed.py <port> <model folder name> <out dir> <kind...>
  chat     a short friendly reply (sscheck.py's chat prompt)
  prose    a 400-word story (sscheck.py's prose prompt)
  mention  a plain chat question that mentions code (no code asked for)
  mention2 another: a non-programmer asking about a code word
  mixed    an explanation with one small code example in it
  code     writing real code (sscheck.py's code prompt)
Measured as sscheck.py: greedy (temperature 0, penalties 0), thinking off, up to 512 tokens,
streamed, speed = (tokens - 1) / (last piece - first piece), a pause (SPEED_COOL, default 10 s)
before each of 3 runs, median. Writes <out dir>/speed-<label>.json (label from SPEED_LABEL);
never overwrites a file. Only talks to 127.0.0.1:<port> (no proxy).
"""
import json, os, sys, time, urllib.request

PROMPTS = {
    "chat": "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.",
    "prose": "Write a 400-word short story about a lighthouse keeper who finds a message in a bottle.",
    "mention": "My teenager wants to learn to code this summer. Is Python a good first programming language, and how should they get started? Keep it friendly and practical.",
    "mention2": "I'm a project manager, not a developer. The engineers keep talking about a 'code freeze' before each release. What does that mean and why do teams do it?",
    "mixed": "Explain what a Python list comprehension is to someone new to programming, with one small example.",
    "code": "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.",
}
port, model, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
kinds = sys.argv[4:]
if not kinds or any(k not in PROMPTS for k in kinds):
    sys.exit(f"kinds: {list(PROMPTS)}")
label = os.environ.get("SPEED_LABEL", "run")
if not label.replace("-", "").replace("_", "").isalnum():
    sys.exit("bad SPEED_LABEL")
base = f"http://127.0.0.1:{port}"
path = os.path.join(out, f"speed-{label}.json")
if os.path.exists(path):
    sys.exit(f"{path} exists")
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))


def body(msg, max_tokens, stream):
    b = {"model": model, "messages": [{"role": "user", "content": msg}], "max_tokens": max_tokens,
         "temperature": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1.0,
         "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        b.update({"stream": True, "stream_options": {"include_usage": True}})
    return json.dumps(b).encode()


def post(data, timeout=900):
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
        pid = os.environ.get("SPEED_SERVER_PID")
        if pid and not os.path.exists(f"/proc/{pid}"):
            sys.exit("the test server ended before it was ready (see its log)")
        time.sleep(5)
    sys.exit("server not ready")


def one_run(msg):
    first = last = None
    n = 0
    text = []
    with post(body(msg, 512, True)) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                n = ev["usage"]["completion_tokens"]
            for c in ev.get("choices") or []:
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    text.append(piece)
    if not first or last <= first or n < 2:
        raise RuntimeError("no streamed tokens")
    return n, (n - 1) / (last - first), "".join(text)


wait_ready()
with post(body("Say hi.", 16, False)) as r:  # warm-up
    r.read()
res = {"label": label, "kinds": {}}
for k in kinds:
    runs = []
    for _ in range(3):
        time.sleep(int(os.environ.get("SPEED_COOL", "10")))
        runs.append(one_run(PROMPTS[k]))
    runs.sort(key=lambda r: r[1])
    speeds = [s for _, s, _ in runs]
    same = len({t for _, _, t in runs}) == 1
    res["kinds"][k] = {"median_tok_s": speeds[1], "runs": speeds, "tokens": runs[1][0], "same_text_every_run": same, "text": runs[1][2]}
    print(label, k, f"{speeds[1]:.1f} tok/s", [round(x, 1) for x in speeds], "tokens", runs[1][0], "same" if same else "DIFFERENT", flush=True)
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(res, f, indent=1)
