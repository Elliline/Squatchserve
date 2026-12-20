//! SquatchServe core: everything that is the same on every machine.
//!
//! - `config`: the Qwen4 model layout from config.json
//! - `safetensors`: memory-mapped checkpoint reading
//! - `tokenizer`, `chat`: Qwen4's tokenizer and chat format (with the
//!   reasoning_effort levels the model supports: xhigh, high, low, off)
//! - `model`: the Qwen4 graph (Gated DeltaNet + Qwen Sparse Attention hybrid
//!   layers, 256-expert MoE with a shared expert, the n-gram table,
//!   hyper-connections, MTP weights)
//! - `sampling`, `engine`: choosing tokens, generating, scheduling requests
//! - `backend`: the trait each hardware layer implements
//! - `reference`: the shared correctness suite every backend runs

pub mod backend;
pub mod chat;
pub mod config;
pub mod dflash;
pub mod conformance;
pub mod engine;
pub mod error;
pub mod fused;
pub mod gguf;
pub mod gguf_check;
pub mod gguf_qwen4;
pub mod spec;
pub mod spec_check;
pub mod json;
pub mod model;
pub mod numerics;
pub mod pick;
pub mod profiler;
pub mod quality;
pub mod ple;
pub mod reference;
pub mod rollback;
pub mod safetensors;
pub mod sampling;
pub mod speculative;
pub mod tokenizer;
pub mod weight_cache;

pub use error::{Error, ErrorKind, Result};
