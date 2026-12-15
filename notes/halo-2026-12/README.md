# Halo notes, December 2026

Working notes and helper scripts from Halo (Strix Halo, Radeon 8060S), kept for reference.
They were in Halo's `reports/` folder and never committed; brought in on 2026-12-14. The
Python scripts are for the old Python worker, which the Rust engine replaces. Nothing here
is built or run by the workspace. The scripts expected the old repo layout (they import
`worker.py` from two folders up), and they load models with `trust_remote_code=True`: don't
point them at a model folder you don't trust.

| File | What it is |
|---|---|
| `halo-layers-night1.md` | Night 1 report: the Vulkan and ROCm backends working, first speed numbers vs llama.cpp |
| `halo-speed-night2.md` | Night 2 report: faster prompt reading, the quality check, the weight cache, the rollback test |
| `llamacpp-halo-qwen4.md` | Measurement of Qwen4-35B-A3B in llama.cpp on Halo, ROCm vs Vulkan (5 Dec) |
| `merge-dec6-halo.md` | Halo's check of `merge-dec6` (6 Dec): clear to merge |
| `merge-dec6-halo-recheck.md` | Halo's recheck of `merge-dec6` after Sparky's fixes (6 Dec) |
| `qwen4-halo-baseline.md` | Qwen4 on Halo with the old Python worker: fixes, baseline, the batched-experts results (4–5 Dec) |
| `qwen4-baseline/decisions.md` | Decision log behind `qwen4-halo-baseline.md` |
| `qwen4-baseline/bench.py` | Times prompts through the Python server's `/api/chat` from the client side |
| `qwen4-baseline/load_probe.py` | Loads a model like the Python worker and logs GPU and system memory while it loads |
| `qwen4-baseline/profile_decode.py` | Profiles one decode step of the Python worker: GPU time per part of the model |
| `qwen4-baseline/sysmon.py` | Samples Halo's memory, GPU busy, temperature and power into a CSV |
| `qwen4-baseline/prompts.json` | The fixed prompts used by `bench.py` |
| `qwen4-experts/check_correctness.py` | Compares the Python worker's expert implementations: logits and text on 5 prompts |
| `wip-gemv-route.patch` | Unfinished, never-applied change (5 Dec) to the Rust engine: routing plus experts in one backend call (`moe_routed`), with Vulkan FP8 matrix-vector kernels and profiling. Kept as a file only |
