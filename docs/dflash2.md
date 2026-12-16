# DFlash2 block drafter

The drafter is RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0). It is a small
model of about 395M parameters that guesses up to 7 tokens at a time for
Qwen4-35B-A3B. The big model then checks all of them in one pass. The code
is in `rust/crates/squatchserve-core/src/dflash.rs`.

## The drafter, in plain English

**Five small layers.** Each layer is ordinary attention plus a SwiGLU
feed-forward block, hidden size 2048.

- Attention has 16 query heads sharing 2 key/value heads (GQA). Each head
  is 128 wide.
- Every layer uses a 2,048-token sliding window. The attention is causal.

**Inputs.** The drafter has no embedding table or output head of its own. It
uses Qwen4's.

**Target layers it reads.** Qwen4 has 40 layers. The drafter reads layers
19, 23, 27, 31 and 35, counting from 0.

- Qwen4 carries four parallel copies of its hidden state ("streams") instead
  of one. Each layer reads a weighted mix of the four.
- The drafter needs one 2048-wide vector per layer. For layer L we take the
  mix that layer L+1 reads (`TapKind::NextMix`). SpecForge's Qwen4 preset
  calls this choice `post_next_hc_mix`.
- The other candidate, the plain average of the four streams after layer L
  (`TapKind::StreamMean`), can be picked with
  `SQUATCHSERVE_DFLASH2_TAP=mean`. Sparky measured both; see the report.

**How the target layers are captured.** We grab them during the target's
normal forward pass, so there is no second pass. A sequence carries a
`Taps` list, and `run_layers` keeps those five vectors for every token it
runs (`model.rs`).

**Context.** For each token kept so far:

1. The five vectors are put side by side (10,240 values).
2. `fc` projects them to 2048, and an RMS norm (`hidden_norm`) follows.
3. Every drafter layer turns the result into its own keys and values. It
   applies its k/v projections, a per-head k norm, then rotary at the
   token's position (theta 10,000,000, full width, neox style).

These keys and values are cached, one row per kept token.

**One drafting pass (a "block").** The block holds the last kept token (the
"anchor"), then B-1 copies of the mask token `<|MASK|>` (248077). They sit at
positions m … m+B-1. Each layer does this:

```
x  = norm(h)
dk = kernel_projection(x)        512 per row = 2 (before/after) x 2 taps x 128 groups
x' = conv(x, before kernels, dk)
a  = attention(x')               queries: the block; keys/values: context, then block
a' = conv(o_proj(a), after kernels, dk)
h  = h + a'
(the same again around the MLP, with post_attention_layernorm and mlp_conv)
```

The convolution `conv` works within one block and has two taps:

- `y[t] = (k0 + d0[t]) ⊙ x[t] + (k1 + d1[t]) ⊙ x[t-1]`.
- `x[-1] = 0`, so it never looks outside the block.
- `k0` and `k1` are the fixed kernels.
- The per-row corrections `d` are shared by each group of 16 channels.

**Choosing the drafts (the "candidate selector").**

1. The last layer is normed, and the drafts are read from slots 1 … B-1.
2. Qwen4's output head gives each slot a score U for every token.
3. Each slot keeps its 16 best tokens (the candidates).
4. A pair term is added: `score(prev, b) = U(b) + Σ A[prev] ⊙ P·h ⊙ B[b]`,
   where A and B are two codebooks of 256 values per token.
5. The walk then goes left to right from the anchor:
   - Greedy requests take the best pair score at each slot.
   - Sampled requests draw from softmax(score / temperature) over the 16
     candidates.

**Checking.**

1. The target runs `[anchor, d1 … d(B-1)]` in one pass.
2. It keeps the drafts up to the first one it disagrees with, then adds its
   own next token.
3. The rest is rolled back. The DeltaNet layers use per-token checkpoints
   on CUDA, and replay on the other backends.
4. The kept tokens' captured layer vectors join the drafter's context.

Greedy output is therefore the plain greedy output, token for token.
Sampled output uses speculative sampling, with the selector's softmax as
the proposal, so it has exactly the plain sampling distribution.

**Block size.** The drafter was trained on blocks of 8. A smaller block B
just uses the first B slots. Attention and the convolution only look back,
so those slots come out the same as in a full block.

## Checked against our Qwen4 code

- **Size and vocabulary.** The target's hidden size (2048) and vocabulary
  (248,320) match the drafter's config. `DFlash2::load` refuses a mismatch.
- **Embedding and output head.** The drafter uses `Model::embed_table` and
  `Model::output_head`, the same tensors plain decoding uses.
- **Layer types.**
  - Layers 19, 23, 27, 31 and 35 are DeltaNet layers.
  - Layers 20, 24, 28, 32 and 36 have no n-gram (PLE) block. Qwen4 has PLE
    only on layer 2.
  - So "the mix layer L+1 reads" is unambiguous: it is `hc_read` of
    `attn_hc` on the stream state after layer L.
- **Rollback.** The verify pass uses the same `forward_verify` and
  `rollback` as MTP, so its rollback is the one the existing tests cover.

## Settings

| Variable | Meaning |
|---|---|
| `SQUATCHSERVE_DRAFTER` | `off`, `mtp`, `dflash2` or `auto` (per request: `dflash2` when the last user message looks like code, else `mtp`); unset, with the drafter's folder given: `dflash2` on CUDA, `auto` on Metal, `auto` on Vulkan and ROCm with a GGUF file, `dflash2` on Vulkan otherwise, `mtp` on ROCm otherwise; no folder: `mtp`. When `dflash2` is the Vulkan default, sampled requests keep MTP unless `SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED` gives a block size; with `dflash2` named, sampled requests draft only with that setting |
| `SQUATCHSERVE_DFLASH2` | the drafter's folder; loads it at start (a drafter that doesn't fit the model is skipped with a warning unless `dflash2` was asked for) |
| `SQUATCHSERVE_DFLASH2_BLOCK` | block size for greedy requests, 2-8 (default 8, the most a step can check on CUDA and Metal; on the Mac Studio block 8 was measured fastest for code in studio-speed-6, but chat with `SQUATCHSERVE_DRAFTER=dflash2` runs slower there at block 8 than at 4, 76.5 against 86.7 tok/s: for chat-heavy use keep `auto`, which sends chat to MTP, or set 4) |
| `SQUATCHSERVE_DFLASH2_VOCAB` | size of the drafter's own output head: the first N token ids plus the last 384 (where the special tokens are); default 65536; 0 = the target's whole head. Cut from BF16, FP8 and (since 2026-12-15) MLX affine and GGUF heads |
| `SQUATCHSERVE_DFLASH2_CUTOFF` | greedy steps check drafts only while the drafter's confidence that all of them are right stays at or above this; 0-1, default 0.1; 0 = always the whole block |
| `SQUATCHSERVE_DFLASH2_BLOCK_SAMPLED` | block size for sampled requests (default off) |
| `SQUATCHSERVE_DFLASH2_TAP` | `mix` (default) or `mean` |

The engine checks at most `invariant_rows()` tokens a step, so blocks are
capped there:

- CUDA and Metal: 8 (Metal since 2026-12-15).
- ROCm and Vulkan: 8.

Drafting runs only while a request is alone, as it does with MTP.

## Backends

There are two new operations: `concat_cols`, which joins columns side by
side, and `block_conv2`, the block convolution.

- **Every backend** gets a correct fallback for both, which goes through
  the host.
- **CUDA** has native kernels for both. The conformance suite checks them
  against the CPU (`ops_match_the_cpu_backend`).
- **Metal** has native kernels for both too (`place_cols`, one copy per
  part, and `block_conv2`), checked the same way; before them every
  drafting pass waited on about 20 trips through the host.
- **Everything else in the drafter** uses operations every backend already
  has: linear, RMS norm, rope, attention, SwiGLU, add and embedding.

## Where each point came from

These sources were used for the design:

- The DFlash paper (arXiv 2602.06036).
- The model card and config.json.
- The inco.ai DFlash2 write-up.
- The SpecForge DFlash2 concepts page.
- The vLLM speculators and NVIDIA NeMo DFlash2 docs.

The docs left some maths open. Ellie approved reading the published
reference implementation for the equations only. Those were z-lab/dflash
`model.py`, SpecForge `candidate_selector.py`, `dflash2.py`,
`target_features.py`, `context.py`, `assembly.py`, `features.py` and the
Qwen4 preset YAML. No code was copied. These points were taken from that
reading:

1. Captured vectors are concatenated in layer-list order. fc has no bias
   and is followed by `hidden_norm`.
2. The context is not normed per layer and does not go through the
   convolution. Each layer's k/v projections read it directly. The k norm
   is applied before rotary, at the token's absolute position.
3. Layer order:
   - input norm, then the before-attention conv, then attention, then the
     after-attention conv, then the residual;
   - post-attention norm, then the MLP's convs around the MLP, then the
     residual.
4. The correction projection reads the normed sublayer input. Its 512
   outputs are ordered (before/after, tap, group). The correction is added
   to the fixed kernel, with no activation.
5. Inside the block the attention is causal. The whole context is visible.
   The sliding window applies to layers marked `sliding_attention` (all five
   here), and a key is visible when `q_pos − k_pos < 2048`.
6. Positions:
   - The anchor sits at m, the number of kept tokens, and slot i at m+i.
   - Drafts come from slots 1 … B-1, after the final norm, through the
     target's output head.
7. After a check, the kept rows of that pass join the context: the anchor
   and the accepted drafts. The bonus token's vectors come with the next
   pass.
8. Selector:
   - top-16 by U;
   - a pair score with no temperature inside;
   - a greedy left-to-right walk from the anchor;
   - for sampling, the proposal is softmax(score / temperature) over the 16
     candidates, and a rejected draft is replaced from max(p − q, 0).
9. Qwen4 target vector: SpecForge's docstring defines `post_next_hc_mix` as
   the mixed vector that layer k+1's stream mix gives, or the final mixer
   for the last layer. The code that computes it was not found, so both
   readings are implemented and measured.

The weight file's own numbers back up point 3's kernel layout. The fixed
kernels' first tap averages about 1.0 and the second about 0.0, as an
identity start would give.

## Sparky results (2026-12-14)

Measured on Sparky (GB10) with Qwen4-35B-A3B FP8. Each figure is greedy,
single user, the middle of 3 runs, with 40 s of cooling before each run. The
GPU was at 42-48 °C. "Tokens a step" counts the target's own token.

| | chat tok/s | chat tokens a step | code tok/s | code tokens a step |
|---|---|---|---|---|
| plain | 34.4 | 1 | 34.3 | 1 |
| MTP, 1 draft | 45.2 | 1.71 | 50.9 | 1.94 |
| MTP, 3 drafts | 36.6 | 2.06 | 45.7 | 2.59 |
| DFlash2 block 3 | 42.5 | 1.94 | 59.9 | 2.72 |
| DFlash2 block 4 | 42.7 | 2.11 | 68.7 | 3.41 |
| DFlash2 block 6 | 39.4 | 2.28 | 74.7 | 4.33 |
| DFlash2 block 8 | 36.6 | 2.37 | 76.1 | 4.96 |

Drafted text was the same as plain in every run.

For 8 users at once (256 tokens each), the total is 99.5-99.6 tok/s in
every mode (remeasured 2026-12-15; the 37.5 first written here came from a
bug in the 8-user test, which read the users one at a time). Drafting
only runs while a request is alone, so a batch decodes plainly whatever the
setting.

## Mac Studio results (2026-12-15)

Measured on the Mac Studio (M5, 64 GB, Metal) with the MLX 4-bit
Qwen4-35B-A3B and the FP8 folder's MTP head. Each figure is greedy, single
user, the middle of 3 runs, with 40 s of cooling before each run.
macOS thermal pressure was nominal before every run. The `chat` prompt
stops by itself after 37 tokens; `prose` is a long essay reply (512
tokens) standing in for long chat answers. "mtp" is the Studio's default
MTP (up to 3 drafts, adaptive).

| | chat | code | prose |
|---|---|---|---|
| plain | 93.1 | 92.2 | 92.2 |
| MTP (default) | 91.5 | 115.7 | 89.7 |
| MTP, 1 draft | 81.9 | 115.6 | 99.9 |
| DFlash2 block 3 | 93.0 | 130.5 | 88.6 |
| DFlash2 block 4 | 98.0 | 146.0 | 89.5 |
| DFlash2 block 6 | 91.0 | 139.6 | 84.6 |
| DFlash2 block 8 | 89.0 | 144.2 | 83.0 |

Drafted text was the same as plain in every run. Before the Metal work
below, DFlash2 block 3 managed 75.5 tok/s on chat and 110.2 on code.

- **Metal kernels for `concat_cols` and `block_conv2`.** Before them, every
  drafting pass made about 20 trips through the host. With them, block 3
  went from 75.5 to 88.3 tok/s on chat and from 110.2 to 123.3 on code.
  Block 4 then ran at 92.4 and 137.0 (its earlier figures, about 74 and
  125, were measured with the cutoff off by a slip in the speed program,
  so they don't isolate the kernels).
- **The smaller head on MLX affine heads.** Before, the 4-bit head couldn't
  be cut, so the drafter scored all 248,320 tokens. Cutting it took chat
  from 92 to 98.5 and code from 137 to 145.
- **Checking more rows a step.** Metal now checks up to 8 rows (it was 4).
  But checking 5 to 8 rows costs about what 8 rows do (22-25 ms, against
  16.9 ms for 4 and 10.6 ms for 1), so blocks 6 and 8 kept more drafts and
  still ran slower (the table above). Metal's default was 4 (applied as 4
  drafts, i.e. block 5, until studio-speed-6 fixed how an unset default
  is read).
- **studio-speed-6 (later the same day, faster checking).** Measured again
  (tok/s, middle of 3): block 4 chat 86.7 / code 160.9, block 8 chat 76.5 /
  code 177.6, MTP chat 98.7 / code 120.5, plain chat 96.5 / code 94.7. So
  block 8 became Metal's default (which `auto` uses for code), and `auto`
  keeps chat on MTP, which beat both blocks measured (4 and 8) on chat.
- **Where the time goes.** On the Studio, the check is most of a step. A
  drafter pass was about 3.3 ms (measured with the whole head, before
  the cut); the check of 4 rows is about 17 ms.

## Speed-up (Sparky, 2026-12-14)

Chat gained less than code because chat drafts are kept less often (about
2.1-2.4 tokens a step against 3.4-5 for code), while every step still paid
for checking the whole block (about 3 ms for each row checked) and for a
drafter pass whose largest part was scoring all 248,320 tokens (4.2 ms of
about 10 ms).  Two changes, measured one at a time (512 tokens, 3 runs,
middle result, through the engine):

- A smaller head for the drafter (first 65,536 ids + the last 384): the
  head part drops from 4.2 to 1.1 ms a pass; slightly fewer drafts kept.
- A confidence cutoff (0.1): a step stops checking drafts once the
  drafter's own confidence that all of them are right falls below 10 %.
  Checks shrink most where they mostly failed, so a big block costs little
  on chat and still pays on code.

| setting | chat tok/s | code tok/s |
|---|---|---|
| plain | 34.1 | 34.0 |
| MTP 1 | 44.8 | 50.5 |
| b8, before | 35.9 | 75.1 |
| b8, small head | 37.0 | 79.4 |
| b8, cutoff only | 44.9 | 77.4 |
| b8, small head + cutoff 0.1 (default) | 47.6 | 82.9 |

Neither changes the output: the target still checks every draft it is
shown, and the cutoff only chooses how many to show.  Sampled drafting is
unchanged (no cutoff there).  See the report
dflash2-sparky-tune-2026-12-15.md for the full grid.

