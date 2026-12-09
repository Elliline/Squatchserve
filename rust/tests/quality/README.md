# Quality check of the lossy weight formats

`squatchserve_core::quality` scores each lossy format (`fp8`, `q8`, `q4`)
against the exact model on the same backend, and `baselines.json` holds the
recorded scores. A change that makes a format score worse than its line
fails the backend's `quality_against_baselines` test.

- `prose.txt`: an original essay written for this test (so no model has
  memorized it).
- `code.txt`: a frozen copy of `crates/squatchserve-core/src/sampling.rs`.

Both are cut into chunks of 1,024 tokens, and only the second half of each
chunk is scored, as llama.cpp's `llama-perplexity -c 1024` does. The
measures are:
- perplexity;
- mean KL divergence from the exact model's next-token distribution;
- top-1 agreement with the exact model;
- the reference prompts' short fact answers (greedy).

Run (about 3 minutes per backend):

    SQUATCHSERVE_MODEL_DIR=~/models/Qwen4-35B-A3B-FP8 \
      cargo test --release -p squatchserve-rocm quality_against_baselines -- --ignored --nocapture

Optional settings:
- `SQUATCHSERVE_QUALITY_MODES=q4` limits the formats tested.
- `SQUATCHSERVE_QUALITY_OUT=file.json` writes the scores (for new baselines).
- `SQUATCHSERVE_QUALITY_CHECKPOINTS=name=folder[,name=folder...]` also scores
  other checkpoints of the same model (community quantizations such as an
  NVFP4 build), each loaded as stored, against the same exact model; they
  report as `ckpt:<name>`.
- `SQUATCHSERVE_QUALITY_LLAMA=<dir>` also scores llama.cpp's Q4_K_M from its
  own logits. Make them once (about 1.2 GB, not checked in):

      for t in prose code; do
        llama-perplexity -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -f $t.txt \
          -c 1024 -b 1024 -ngl 99 --kl-divergence-base <dir>/q4km-$t.kld
      done

  The tokens then come from those files, so both models see the same text.
