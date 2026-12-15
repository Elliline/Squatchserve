#!/usr/bin/env python3
"""Load a model exactly as SquatchServe's worker does, logging torch's
allocated vs reserved GPU memory and MemAvailable every 2 s, to tell real
weight size from allocator overhead. Records only (its memory guard was
removed on 2026-12-05).

Usage: load_probe.py MODEL_DIR OUT_CSV
"""
import argparse
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def mem_available_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_csv")
    a = ap.parse_args()

    out = open(a.out_csv, "w", buffering=1)
    out.write("t,phase,allocated_gib,reserved_gib,mem_available_gib\n")
    state = {"phase": "import", "torch": None}
    t0 = time.time()

    def sampler():
        while True:
            avail = mem_available_gib()
            torch = state["torch"]
            alloc = res = 0.0
            if torch is not None and torch.cuda.is_initialized():
                alloc = torch.cuda.memory_allocated() / 2**30
                res = torch.cuda.memory_reserved() / 2**30
            out.write(f"{time.time()-t0:.1f},{state['phase']},{alloc:.2f},{res:.2f},{avail:.2f}\n")
            time.sleep(2.0)

    threading.Thread(target=sampler, daemon=True).start()
    import worker  # noqa: E402  (same env switches as SquatchServe's worker)
    import torch
    state["torch"] = torch
    state["phase"] = "load"
    w = worker.ModelWorker(a.model_dir, trust_remote_code=True)
    w._load_transformers()
    state["phase"] = "loaded"
    time.sleep(4)
    torch.cuda.empty_cache()
    state["phase"] = "after_empty_cache"
    time.sleep(4)
    params = sum(p.numel() * p.element_size() for p in w.model.parameters()) / 2**30
    bufs = sum(b.numel() * b.element_size() for b in w.model.buffers()) / 2**30
    by_dtype = {}
    for p in w.model.parameters():
        by_dtype[str(p.dtype)] = by_dtype.get(str(p.dtype), 0) + p.numel() * p.element_size() / 2**30
    out.write(f"# params {params:.2f} GiB, buffers {bufs:.2f} GiB, by dtype "
              f"{ {k: round(v, 2) for k, v in by_dtype.items()} }\n")
    print(f"loaded: params {params:.2f} GiB buffers {bufs:.2f} GiB by dtype {by_dtype}", flush=True)


if __name__ == "__main__":
    main()
