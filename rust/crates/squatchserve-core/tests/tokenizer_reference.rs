//! Tokenizer and chat format against Qwen's own tokenizer (ids recorded in
//! tests/reference/reference.json). Needs only the tokenizer files, not the
//! weights: set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder.

use squatchserve_core::chat::{self, ChatOptions};
use squatchserve_core::reference::{reference_dir, Reference};
use squatchserve_core::tokenizer::Tokenizer;

fn model_dir() -> Option<std::path::PathBuf> {
    Some(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder").into())
}

#[test]
#[ignore = "needs the tokenizer files (SQUATCHSERVE_MODEL_DIR)"]
fn tokenizer_matches_qwen() {
    let Some(dir) = model_dir() else { return };
    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.vocab_size(), 248320);
    let r = Reference::load(&reference_dir()).unwrap();
    let mut bad = Vec::new();
    for (text, plain, special) in &r.tokenizer_cases {
        let a = tok.encode(text, false);
        let b = tok.encode(text, true);
        if &a != plain {
            bad.push(format!("plain {text:?}: ours {a:?} qwen {plain:?}"));
        }
        if &b != special {
            bad.push(format!("special {text:?}: ours {b:?} qwen {special:?}"));
        }
        assert_eq!(tok.decode(&a), *text, "decode round trip");
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
#[ignore = "needs the tokenizer files (SQUATCHSERVE_MODEL_DIR)"]
fn chat_prompts_match_qwen() {
    let Some(dir) = model_dir() else { return };
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let r = Reference::load(&reference_dir()).unwrap();
    for p in &r.prompts {
        let (segs, _) = chat::encode(&p.messages, p.tools.as_deref(), &ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() }).unwrap();
        let ids = chat::to_tokens(&tok, &segs);
        assert_eq!(ids, p.prompt_ids, "prompt {}", p.id);
    }
}

/// An MLX folder's tokenizer.json must give exactly the tokenizer of Qwen's
/// tiktoken.model (both folders needed).
#[test]
#[ignore = "needs SQUATCHSERVE_MODEL_DIR (FP8) and SQUATCHSERVE_MLX_DIR"]
fn hf_json_tokenizer_matches_tiktoken() {
    use squatchserve_core::tokenizer::Tokenizer;
    let a = Tokenizer::from_dir(std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("FP8 folder").as_ref()).unwrap();
    let b = Tokenizer::from_dir(std::env::var_os("SQUATCHSERVE_MLX_DIR").expect("MLX folder").as_ref()).unwrap();
    assert_eq!(a.vocab_size(), b.vocab_size());
    let r = squatchserve_core::reference::Reference::load(&squatchserve_core::reference::reference_dir()).unwrap();
    for (text, plain, special) in &r.tokenizer_cases {
        assert_eq!(&b.encode(text, false), plain, "{text:?}");
        assert_eq!(&b.encode(text, true), special, "{text:?}");
    }
    for id in 0..a.vocab_size() as u32 {
        assert_eq!(a.decode(&[id]), b.decode(&[id]), "token {id}");
    }
}
