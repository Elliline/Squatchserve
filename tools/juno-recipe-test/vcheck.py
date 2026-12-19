#!/usr/bin/env python3
"""Run tonight's Qwen4 checks (2026-12-18/19, ~/reports/mixed-nvfp4-2026-12-19.md) against a vLLM server.

usage: vcheck.py <port> <model name> <out dir> <step...>
  kld     prose/code next-word log-probabilities, written as llama-perplexity --kl-divergence-base
          files (<out>/q4km-prose.kld, q4km-code.kld). SquatchServe's own quality test then scores them
          against the exact Qwen FP8 model (SQUATCHSERVE_QUALITY_LLAMA=<out>), on the same tokens.
          vLLM gives the top K log-probabilities per position (K = --max-logprobs) plus the true next
          token's; every other token gets an equal share of the probability left over. Perplexity and
          top-1 are exact; KL can only be overstated by that tail, by at most mean_tail_mass * ln(V)
          (written to kld-info.json as kl_upper_bias_nats).
  facts   the 5 fact prompts, sent as SquatchServe's own prompt token ids, greedy
  answers the 10 everyday questions of stage 6, greedy, thinking off, 256 tokens
  template whether vLLM's chat template renders SquatchServe's prompt tokens (thinking off)
  speed   chat and code, up to 512 tokens (stops at the end of the reply, as SquatchServe's dflash2
          example does), greedy, thinking off, median of 3, decode only
Only talks to 127.0.0.1:<port>. Writes nothing outside <out dir>.
"""
import hashlib, json, math, os, struct, sys, time, urllib.request

SS = os.path.expanduser("~/projects/Squatchserve/rust")
N_CTX = 1024
K = int(os.environ.get("VCHECK_K", "256"))
VOCAB = 248320  # Qwen4-35B-A3B text_config.vocab_size (SquatchServe's cfg.vocab_size)
CHAT = "A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply."
CODE = "Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests."
FACTS = [("capital", ["Paris"]), ("maths", ["391"]), ("thinking-low", ["7", "13"]), ("long-context", ["4,217"]), ("code", ["def "])]

port, model, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
steps = sys.argv[4:]
base = f"http://127.0.0.1:{port}"
os.makedirs(out, mode=0o700, exist_ok=True)


def call(path, body=None, timeout=1800):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def save(name, obj):
    path = os.path.join(out, name)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)


def wait_ready():
    t0 = time.time()
    while True:
        try:
            if any(m["id"] == model for m in call("/v1/models", timeout=10)["data"]):
                return
        except Exception:
            pass
        g = os.environ.get("VCHECK_GUARD_PID")
        if g and not os.path.exists(f"/proc/{g}"):
            sys.exit("the server's guard ended before it was ready (see its log)")
        if time.time() - t0 > 1800:
            sys.exit("server not ready within 30 minutes")
        time.sleep(5)


def tokens_hash(chunks):
    # same as squatchserve_core::quality::score_rows `tokens`
    h = hashlib.sha256()
    for ch in chunks:
        h.update(struct.pack("<Q", len(ch)))
        for t in ch:
            h.update(struct.pack("<I", t))
    return h.hexdigest()[:16]


def kld():
    info = {}
    for name in ("prose", "code"):
        text = open(os.path.join(SS, "tests/quality", f"{name}.txt")).read()
        toks = call("/tokenize", {"model": model, "prompt": text, "add_special_tokens": False})["tokens"]
        chunks = [toks[i:i + N_CTX] for i in range(0, len(toks) - N_CTX + 1, N_CTX)]
        nv = 2 * ((VOCAB + 1) // 2) + 4
        rows = bytearray()
        worst_tail = 0.0
        tail_sum = 0.0
        missing_true = 0
        for ch in chunks:
            r = call("/v1/completions", {"model": model, "prompt": ch, "max_tokens": 1, "temperature": 0,
                                         "prompt_logprobs": K, "add_special_tokens": False})
            plp = r["choices"][0].get("prompt_logprobs") or r.get("prompt_logprobs")
            assert plp is not None and len(plp) == len(ch), "no prompt_logprobs"
            first = N_CTX // 2
            for i in range(N_CTX - 1 - first):
                pos = first + i + 1  # distribution of token `pos` given tokens < pos
                d = {int(t): v["logprob"] for t, v in plp[pos].items()}
                if len(d) > K:  # vLLM adds the true token when it is outside the top K
                    missing_true += 1
                mass = sum(math.exp(v) for v in d.values())
                rest = max(1.0 - mass, 1e-30)
                worst_tail = max(worst_tail, rest)
                tail_sum += rest
                floor = min(math.log(rest / (VOCAB - len(d))), min(d.values()) - 1e-3)
                top = max(d.values())
                scale = (top - floor) / 65535.0
                q = [0] * (nv - 4)
                for t, v in d.items():
                    q[t] = max(0, min(65535, round((v - floor) / scale)))
                rows += struct.pack("<ff", scale, floor)
                rows += struct.pack(f"<{nv - 4}H", *q)
        path = os.path.join(out, f"q4km-{name}.kld")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(b"_logits_" + struct.pack("<iii", N_CTX, VOCAB, len(chunks)))
            f.write(struct.pack(f"<{N_CTX * len(chunks)}i", *[t for ch in chunks for t in ch]))
            f.write(rows)
        info[name] = {"chunks": len(chunks), "tokens_hash": tokens_hash(chunks), "k": K,
                      "largest_tail_mass": worst_tail, "mean_tail_mass": tail_sum / max(1, len(chunks) * (N_CTX - 1 - N_CTX // 2)),
                      # spreading the tail evenly can only add to KL: at most about mean_tail_mass * ln(V) nats
                      "kl_upper_bias_nats": tail_sum / max(1, len(chunks) * (N_CTX - 1 - N_CTX // 2)) * math.log(VOCAB), "true_token_outside_top_k": missing_true}
        print(name, info[name], flush=True)
    save("kld-info.json", info)


def facts():
    ref = json.load(open(os.path.join(SS, "tests/reference/reference.json")))["prompts"]
    res = []
    for pid, needles in FACTS:
        p = next(x for x in ref if x["id"] == pid)
        r = call("/v1/completions", {"model": model, "prompt": p["prompt_ids"], "temperature": 0,
                                     "max_tokens": max(2 * len(p["output_ids"]), 64), "skip_special_tokens": True,
                                     "add_special_tokens": False})
        text = r["choices"][0]["text"]
        ok = all(n in text for n in needles)
        res.append({"id": pid, "ok": ok, "text": text})
        print(pid, "OK" if ok else "MISSING", repr(text[:120]), flush=True)
    save("facts.json", {"facts": sum(x["ok"] for x in res), "of": len(res), "answers": res})


def template():
    """Does vLLM's chat template give SquatchServe's prompt tokens? (reference prompts with thinking off)"""
    ref = json.load(open(os.path.join(SS, "tests/reference/reference.json")))["prompts"]
    res = []
    for p in ref:
        if p["reasoning_effort"] != "off" or p.get("tools"):
            continue
        ids = prompt_ids(p["messages"])
        same = ids == p["prompt_ids"]
        res.append({"id": p["id"], "same": same, "vllm": ids[-12:], "squatchserve": p["prompt_ids"][-12:]})
        print("template", p["id"], "same" if same else "DIFFERENT", flush=True)
    save("template.json", res)
    if not all(x["same"] for x in res):
        sys.exit("vLLM's thinking-off prompt is not SquatchServe's: stopping")


THINK_OPEN, THINK_CLOSE = 248068, 248069


def prompt_ids(messages):
    """SquatchServe's prompt for thinking off. The model's template writes "Reasoning effort is set to <x>"
    into the system line; vLLM's top-level reasoning_effort "none" renders as "high" with an open <think>,
    so "off" goes to the template itself. Checked token for token against reference.json (template step)."""
    ids = call("/tokenize", {"model": model, "messages": messages, "add_generation_prompt": True,
                             "chat_template_kwargs": {"reasoning_effort": "off"}, "add_special_tokens": False})["tokens"]
    if not ids or ids[-2:] != [THINK_OPEN, THINK_CLOSE]:
        raise RuntimeError("thinking-off prompt does not end with <think></think>")
    return ids


def chat(msg, max_tokens, stream=False):
    return {"model": model, "prompt": prompt_ids([{"role": "user", "content": msg}]), "add_special_tokens": False,
            "skip_special_tokens": True, "max_tokens": max_tokens, "temperature": 0, "presence_penalty": 0,
            "frequency_penalty": 0, "repetition_penalty": 1.0,
            **({"stream": True, "stream_options": {"include_usage": True}} if stream else {})}


def answers():
    tests = os.path.expanduser("~/sait-sparky/stage5/tests-35b.json")
    qs = [x["prompt"] for x in json.load(open(tests))["harmless_test"][:10]]
    res = []
    for q in qs:
        t = time.time()
        r = call("/v1/completions", chat(q, 256))
        dt = time.time() - t
        n = r["usage"]["completion_tokens"]
        res.append({"question": q, "answer": r["choices"][0]["text"], "tokens": n, "seconds": dt, "finish_reason": r["choices"][0].get("finish_reason")})
        print(f"\n=== {q}\n({n} tokens, {dt:.1f} s)\n{res[-1]['answer']}", flush=True)
    save("answers.json", {"model": model, "answers": res})


def one_run(msg, tokens):
    body = chat(msg, tokens, stream=True)  # stops at the end of the reply, like SquatchServe's dflash2 example
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    first = last = None
    n = 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[6:])
            if ev.get("usage"):
                n = ev["usage"]["completion_tokens"]
            if ev.get("choices"):
                if ev["choices"][0].get("text"):
                    now = time.time()
                    first = first or now
                    last = now
    if not first or last <= first or n < 2:
        raise RuntimeError("no streamed tokens")
    return n, (n - 1) / (last - first)


def speed():
    label = os.environ.get("VCHECK_LABEL", "run")
    res = {}
    one_run("Say hi.", 16)  # warm-up
    for kind, msg in (("chat", CHAT), ("code", CODE)):
        speeds = []
        for _ in range(3):
            time.sleep(int(os.environ.get("VCHECK_COOL", "20")))
            n, s = one_run(msg, 512)
            speeds.append(s)
        speeds.sort()
        res[kind] = {"median_tok_s": speeds[1], "runs": speeds, "tokens": n}
        print(label, kind, f"{speeds[1]:.1f} tok/s", [round(x, 1) for x in speeds], flush=True)
    save(f"speed-{label}.json", res)


wait_ready()
for s in steps:
    {"kld": kld, "facts": facts, "template": template, "answers": answers, "speed": speed}[s]()
