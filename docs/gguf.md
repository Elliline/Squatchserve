# GGUF models (Unsloth's Qwen4-35B-A3B UD-Q4_K_M)

The Rust engine reads a GGUF of Qwen4-35B-A3B (architecture `qwen4exp`)
directly. Written from the GGUF format spec and Unsloth's notes; no code
from another engine.

## Running it

A model folder holds the GGUF parts next to Qwen's `config.json`
(without `quantization_config`) and tokenizer files:

    ~/models/Qwen4-35B-A3B-GGUF-q4run/
        config.json                 (Qwen4-35B-A3B-FP8's, quantization_config removed)
        tokenizer_config.json, tiktoken.model, ...   (links to the FP8 folder)
        Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf  (link)
        Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf  (link)

`Model::load` takes the GGUF when the folder's top level has exactly one
(the first part of a split; `mmproj*` files are skipped; subfolders are not
searched, so link or move the parts up) and checks its sizes against
`config.json`. Download with SquatchServe's own pull (approved orgs, every
file's hash checked against Hugging Face):

    SQUATCHSERVE_APPROVED_ORGS=../approved_orgs.json ./target/release/examples/pullfile \
        unsloth/Qwen4-35B-A3B-GGUF <dest> UD-Q4_K_M/<part 1> UD-Q4_K_M/<part 2>

Backends: Vulkan, ROCm and CPU. CUDA and Metal refuse a GGUF folder at load.
MTP (the file's layer 40, Unsloth's December 7 MTP) and the DFlash2
drafter both work; the drafter's cut output head is cut from the GGUF rows.
With the drafter's folder given and no drafter named, a GGUF file drafts
with `auto` on Vulkan and ROCm: MTP for chat, DFlash2 for greedy code
requests (Halo's measurements: chat 63.0 MTP vs 54.6 DFlash2, code 90.0
DFlash2 vs 71.4 MTP on Vulkan).

MTP drafts with a cut head by default on a GGUF file: the first 65,536
ids plus the last 384 (`GGUF_MTP_VOCAB`; greedy drafts only, the verify
step uses the whole head, so the text is unchanged). On Halo's Vulkan
(2026-12-18) that took MTP chat 63.0 -> 66.9, prose 58.1 -> 62.2 and
code 71.3 -> 76.6 tok/s. `SQUATCHSERVE_MTP_VOCAB=N` sets another cut; 0
keeps the whole head.

## How it maps

- `gguf.rs`: the reader (bounded: header budgets across split parts,
  every part a regular file, every tensor inside its file) and the CPU
  decoders: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS.
- Accepted for matrices: Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS (kept as stored)
  and F32/F16/BF16. IQ4_NL only for the n-gram table. Experts must be one
  of the five block types; Q8_0 rows (anywhere) need an even number of
  32-value blocks for the GPU kernels, else a dense matrix is loaded as
  bf16 and an expert set is refused.
- `gguf_qwen4.rs`: the GGUF as a `Checkpoint` under the official names.
  What the converter changed is undone there (norms stored as `1 + w`,
  DeltaNet value heads in another order, `ssm_a = -exp(A_log)`, fused
  matrices split). Quantized matrices stay as stored
  (`LinearWeight::Gguf`); the token embedding is expanded to bf16 once;
  the n-gram table (IQ4_NL, 11.5 GB) is decoded on the host row by row.
- GPU kernels (Vulkan `kernels.comp`, ROCm `kernels.hip`, "GGUF" sections):
  one matrix-vector kernel per block type for up to 8 rows (prompts: 8
  rows at a time) and one for routed experts.

## Checks

- `examples/ggufcheck <gguf folder> <FP8 folder>`: every official tensor
  against the GGUF's (cosine), plus n-gram table rows.
- `gguf_kernels_match_cpu` (both GPU backends' tests): every block kernel
  against the CPU backend, and rows alone bit-identical.
- Quality: `SQUATCHSERVE_QUALITY_CHECKPOINTS=gguf-q4km=<gguf folder>` with
  the quality test (see `rust/tests/quality/README.md`).

## Known limits

- Prompt reading is slow (about 170 tokens/s on Vulkan for 512 tokens):
  experts run one product per route and dense layers 8 rows at a time.
  A tiled GGUF kernel is the fix.
- Only `qwen4exp`, and only the types accepted above. Another quant mix
  of this model loads if it keeps to them (an IQ4_NL or IQ2/IQ3 mix
  would not).
