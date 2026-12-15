#!/usr/bin/env python3
"""Sample Halo's memory / GPU counters every INTERVAL seconds into a CSV.
Records only: it never stops or signals anything (the memory watchdog that
used to live here was removed on 2026-12-05). Reads only /proc and the
amdgpu sysfs files.

Usage: sysmon.py OUT.csv [--interval 0.5]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

def _amdgpu_device():
    for dev in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
        try:
            if (dev / "driver").resolve().name == "amdgpu":
                return dev
        except OSError:
            continue
    return None


DEV = _amdgpu_device() or Path("/nonexistent")


def _read(path, default=None):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def _hwmon():
    for h in sorted((DEV / "hwmon").glob("hwmon*")):
        return h
    return None


def meminfo_gb():
    vals = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        vals[k] = int(v.split()[0]) / 1024**2  # kB -> GiB
    return vals


def sample():
    m = meminfo_gb()
    h = _hwmon()
    def num(path, scale):
        v = _read(path)
        return round(int(v) / scale, 2) if v and v.lstrip("-").isdigit() else ""
    return {
        "t": round(time.time(), 3),
        "mem_total_gib": round(m["MemTotal"], 2),
        "mem_available_gib": round(m["MemAvailable"], 2),
        "mem_used_gib": round(m["MemTotal"] - m["MemAvailable"], 2),
        "gtt_used_gib": num(DEV / "mem_info_gtt_used", 1024**3),
        "vram_used_gib": num(DEV / "mem_info_vram_used", 1024**3),
        "gpu_busy_pct": num(DEV / "gpu_busy_percent", 1),
        "temp_c": num(h / "temp1_input", 1000) if h else "",
        "power_w": num(h / "power1_input", 1e6) if h else "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--interval", type=float, default=0.5)
    a = ap.parse_args()
    if not DEV.exists():
        print("WARNING: no amdgpu device found; GPU columns will be empty", file=sys.stderr)
    first = sample()
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(first) + ["event"])
        w.writeheader()
        while True:
            s = sample()
            s["event"] = ""
            w.writerow(s)
            f.flush()
            time.sleep(a.interval)


if __name__ == "__main__":
    main()
