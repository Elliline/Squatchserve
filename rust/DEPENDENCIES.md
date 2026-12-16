# Dependencies

Rule: few dependencies, exact versions, MIT / Apache-2.0 / BSD licenses only.
No GPL or AGPL code. (hipEngine is AGPL: its documentation may be read for
ideas, no code from it is copied.)

Every crate the workspace uses directly is pinned with `=x.y.z` in
`Cargo.toml`; `Cargo.lock` (committed) pins everything they pull in. To
re-check this list: `cargo metadata --format-version 1` (the list below was
made from it on 2026-12-05).

## Rust crates (19 in total, all "MIT OR Apache-2.0", we use them under MIT)

| Crate | Version | License | Used by | Why |
|---|---|---|---|---|
| regex-syntax | 0.8.12 | MIT OR Apache-2.0 | core | Unicode letter/mark/number/space tables for the tokenizer's pre-split (the same tables Qwen's tiktoken regex engine uses) |
| memmap2 | 0.9.12 | MIT OR Apache-2.0 | core | memory-map the safetensors files (the 20 GB n-gram table stays on disk) |
| libc | 0.2.191 | MIT OR Apache-2.0 | vulkan, rocm, core (O_NONBLOCK when opening GGUF parts) (and via memmap2) | system calls; `dlopen` of the Vulkan loader and of the HIP runtime / rocBLAS |
| ash | 0.38.0+1.3.281 | MIT OR Apache-2.0 | vulkan | Vulkan types and function tables. Used with `default-features = false` (only `std`): its `loaded` feature would pull in `libloading` (ISC), so the backend opens `libvulkan.so.1` itself with `libc::dlopen`. No other dependencies. |
| tiny_http | 0.12.0 | MIT OR Apache-2.0 | server | the HTTP server |
| ascii | 1.1.0 | Apache-2.0 OR MIT | (via tiny_http) | |
| chunked_transfer | 1.5.0 | MIT OR Apache-2.0 | (via tiny_http) | streaming responses |
| httpdate | 1.0.3 | MIT OR Apache-2.0 | (via tiny_http) | |
| log | 0.4.35 | MIT OR Apache-2.0 | (via tiny_http) | |
| sha2 | 0.11.3 | MIT OR Apache-2.0 | server, core | SHA-256 for model fingerprints and download checks; core: tying the converted-weights cache to its source and checking its bytes |
| sha1 | 0.11.0 | MIT OR Apache-2.0 | server | git blob ids (the Hub's hashes for small files) |
| block-buffer | 0.12.1 | MIT OR Apache-2.0 | (via sha1/sha2) | |
| const-oid | 0.10.3 | Apache-2.0 OR MIT | (via sha2) | |
| cpufeatures | 0.3.1 | MIT OR Apache-2.0 | (via sha1/sha2) | uses the CPU's SHA instructions when present |
| crypto-common | 0.2.2 | MIT OR Apache-2.0 | (via sha1/sha2) | |
| digest | 0.11.3 | MIT OR Apache-2.0 | (via sha1/sha2) | |
| hybrid-array | 0.4.15 | MIT OR Apache-2.0 | (via sha1/sha2) | |
| typenum | 1.20.1 | MIT OR Apache-2.0 | (via hybrid-array) | |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 | (via sha1/sha2) | |

Deliberately not used, and why:

- **serde / serde_json**: its ordered-keys feature (needed: Qwen's chat
  format dumps tool schemas in the caller's key order) pulls in `foldhash`,
  which is Zlib-licensed. `core/src/json.rs` is a small reader/writer that
  also writes exactly like Python's `json.dumps`, which the chat format needs.
- **regex / fancy-regex**: Qwen's pre-split pattern needs a look-ahead, so
  the splitter is written out by hand; only the Unicode tables are borrowed.
- **A Rust TLS stack (rustls, native-tls) / HTTP client**: rustls depends on
  `ring` (ISC and OpenSSL-style licenses). Hugging Face downloads run the
  system `curl` instead (https only, no shell; see `server/src/hub.rs`).
- **cudarc and other CUDA binding crates**: cudarc needs `libloading` (ISC).
  The ~25 CUDA driver and cuBLAS functions used are declared by hand in
  `cuda/src/ffi.rs`.
- **vulkano, wgpu, gpu-allocator**: large dependency trees (and wgpu has no
  bf16/8-bit storage or 64-bit device addresses in its shading language);
  `ash` plus a small chunk allocator in `vulkan/src/device.rs` is enough.
- **rayon, tokio**: the CPU backend uses `std::thread::scope`, the server one
  thread per connection.

## Toolchain and system software (not Rust crates; not shipped with SquatchServe)

| What | Version (machine) | License | Used by |
|---|---|---|---|
| Rust (rustup, official) | 1.100.1, pinned in `rust-toolchain.toml` (every machine) | MIT / Apache-2.0 | everything |
| curl | system package (every machine) | curl license (MIT-style) | server: Hugging Face downloads |
| CUDA toolkit: nvcc, cuBLAS | 13.0 on Sparky | NVIDIA CUDA EULA (proprietary; installed separately) | cuda crate only: nvcc builds the kernels, cuBLAS does the bf16 matrix products |
| NVIDIA driver (libcuda) | 580.173 on Sparky | NVIDIA driver license (proprietary; installed separately) | cuda crate only |
| Vulkan loader (libvulkan.so.1) and driver (Mesa RADV on Halo) | Fedora packages on Halo: vulkan-loader 1.4.341, mesa-vulkan-drivers 26.2.5 | Apache-2.0 (loader) / MIT (Mesa) | vulkan crate only, opened at run time |
| glslc (shaderc) | Fedora package glslc 2026.1 on Halo | Apache-2.0 | vulkan crate build only; without it the checked-in SPIR-V in `vulkan/shaders/prebuilt/` is used |
| HIP runtime (libamdhip64.so.7) | Fedora package rocm-hip 7.1.1 on Halo | MIT | rocm crate only, opened at run time |
| rocBLAS (librocblas.so.5) | Fedora package rocblas 7.1.1 on Halo | MIT AND BSD-3-Clause | rocm crate only, opened at run time: bf16 matrix products for prompts |
| hipcc (ROCm clang) | Fedora package hipcc rocm 7.1.1 on Halo | (Apache-2.0 WITH LLVM-exception OR NCSA) AND NCSA AND MIT | rocm crate build only; without it the checked-in code object `rocm/kernels/prebuilt/kernels.gfx1151.hsaco` is used |
| Metal framework, libobjc (macOS system frameworks) | macOS 27.2 on the Studio | Apple system software (part of macOS; nothing installed) | metal crate only: GPU access, kernels compiled from source at start |

The CUDA pieces are linked from the machine's own installation at build
and run time and are not part of the SquatchServe repository. The Vulkan
loader and driver are opened at run time (`dlopen`), so building the
Vulkan crate needs neither. The same goes for ROCm: the HIP runtime and
rocBLAS are opened at run time, nothing is linked. The Metal backend adds
no crates: Metal and the Objective-C runtime are called through
hand-written declarations in `metal/src/ffi.rs`, and the kernels
(`metal/src/kernels.metal`) are our own; nothing from MLX is used.

## Model and test data

- Qwen/Qwen4-35B-A3B-FP8 (Apache-2.0), revision
  4d35041fcd017a5608bd83bb65388757919d029c: weights, `tiktoken.model`,
  `tokenizer_config.json`, `config.json`. Not in the repository.
- Unsloth's MLX 4-bit upload of Qwen4-35B-A3B (Apache-2.0; its
  `README.md` names Unsloth and base model Qwen/Qwen4-35B-A3B), revision
  a24adf00bacd9ff46c46471bc98c6985fca48b9d, in `~/models/Qwen4-35B-A3B-MLX-4bit`
  on the Studio: weights, `tokenizer.json`, `config.json`. Not in the
  repository. It has no MTP head; drafting uses the FP8 checkpoint's.
- `tests/reference/reference.json` was made with transformers 5.26.0
  (Apache-2.0) and PyTorch 2.14 inside the pinned vLLM container image
  `vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`.
  Those are test-time tools only; nothing from them is in the Rust code.
- The Qwen4 graph in `core/src/model.rs` follows transformers'
  `modeling_qwen4_moe.py` (Apache-2.0) and Qwen's `encoding_qwen4.py` /
  `tokenization_qwen4.py` (Apache-2.0, in the model repo). Written anew in
  Rust; the source files say where each part comes from.
