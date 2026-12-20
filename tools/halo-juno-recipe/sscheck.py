#!/usr/bin/env python3
"""Speed and everyday-answer checks against a SquatchServe server (Halo, 2026-12-19).

usage: sscheck.py <port> <model folder name> <out dir> <step...>
  speed-chat  chat prompt, 3 runs (median), decode only
  speed-code  code prompt, 3 runs (median), decode only
  speed-prose a 400-word story (a long reply, so chat-like text is timed over hundreds of tokens), as speed-chat
  answers     10 everyday questions, greedy, thinking off, 256 tokens

Same measuring as tools/juno-recipe-test/vcheck.py on Sparky: greedy (temperature 0 and every
penalty 0), thinking off, up to 512 tokens, stops at the end of the reply, streamed, speed =
(tokens - 1) / (last token time - first token time), a 20 s pause before each run, median of 3.
Only talks to 127.0.0.1:<port> (no proxy). Writes nothing outside <out dir>; never overwrites a file.
With MTP or DFlash2 one streamed piece can hold several tokens and the end-of-reply token is counted but
not streamed, so drafted speeds read a little high, as in vcheck.py; the comparison between builds is
unaffected.
"""
import json, os, sys, time, urllib.request

CHAT = "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply."
PROSE = "Write a 400-word short story about a lighthouse keeper who finds a message in a bottle."  # dflash2 example's
CODE = "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests."
# Sparky's 10 questions (SAIT stage 5) are not on Halo; these are written for this test.
QUESTIONS = [
    "What's a good way to keep cut basil fresh for a week?",
    "How do I politely decline a meeting invitation from my manager?",
    "Explain the difference between a Roth IRA and a traditional IRA in plain terms.",
    "My bike chain keeps slipping when I pedal hard. What could be wrong?",
    "Give me a simple weeknight dinner I can make with chicken thighs, rice and frozen peas.",
    "How long should I boil an egg for a soft, jammy yolk?",
    "What should I pack for a three-day camping trip in the mountains in early autumn?",
    "How can I get my toddler to go to bed without a fight?",
    "Why does my phone battery drain faster in cold weather?",
    "Write a short thank-you note to a neighbour who watered my plants while I was away.",
]

port, model, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
steps = sys.argv[4:]
base = f"http://127.0.0.1:{port}"
os.makedirs(out, mode=0o700, exist_ok=True)
label = os.environ.get("SSCHECK_LABEL", "run")
if not label.replace("-", "").replace("_", "").isalnum():
    sys.exit("bad SSCHECK_LABEL")
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
# refuse before measuring, not after, if a result of this label is already there
wanted = {"speed-prose": f"speed-prose-{label}.json", "speed-chat": f"speed-chat-{label}.json", "speed-code": f"speed-code-{label}.json", "answers": f"answers-{label}.json"}
unknown = [s_ for s_ in steps if s_ not in wanted]
if unknown or not steps:
    sys.exit(f"unknown or no steps: {unknown}")
for s_ in steps:
    if s_ in wanted and os.path.exists(os.path.join(out, wanted[s_])):
        sys.exit(f"{wanted[s_]} exists")


def save(name, obj):
    fd = os.open(os.path.join(out, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)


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
        pid = os.environ.get("SSCHECK_SERVER_PID")
        if pid and not os.path.exists(f"/proc/{pid}"):
            sys.exit("the test server ended before it was ready (see its log)")
        time.sleep(5)
    sys.exit("server not ready")


def one_run(msg, tokens):
    first = last = None
    n = 0
    text = []
    with post(body(msg, tokens, True)) as r:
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


def speed(kind, msg):
    with post(body("Say hi.", 16, False)) as r:  # warm-up
        r.read()
    runs = []
    for _ in range(3):
        time.sleep(int(os.environ.get("SSCHECK_COOL", "20")))
        runs.append(one_run(msg, 512))
    runs.sort(key=lambda r: r[1])
    speeds = [s for _, s, _ in runs]
    same = len({t for _, _, t in runs}) == 1
    med = runs[1]
    res = {"median_tok_s": speeds[1], "runs": speeds, "tokens": med[0], "same_text_every_run": same, "text": med[2]}
    print(label, kind, f"{speeds[1]:.1f} tok/s", [round(x, 1) for x in speeds], "tokens", med[0], "same" if same else "DIFFERENT", flush=True)
    save(f"speed-{kind}-{label}.json", res)


def answers():
    res = []
    for q in QUESTIONS:
        t = time.perf_counter()
        with post(body(q, 256, False)) as r:
            d = json.loads(r.read())
        res.append({"question": q, "answer": d["choices"][0]["message"].get("content"), "tokens": d["usage"]["completion_tokens"],
                    "seconds": time.perf_counter() - t, "finish_reason": d["choices"][0].get("finish_reason")})
        print(f"\n=== {q}\n({res[-1]['tokens']} tokens)\n{res[-1]['answer']}", flush=True)
    save(f"answers-{label}.json", {"model": model, "answers": res})


wait_ready()
for s in steps:
    if s == "speed-chat":
        speed("chat", CHAT)
    elif s == "speed-code":
        speed("code", CODE)
    elif s == "speed-prose":
        speed("prose", PROSE)
    elif s == "answers":
        answers()
    else:
        sys.exit(f"unknown step {s}")
