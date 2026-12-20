//! Token ids of a chat prompt, rendered and encoded as the server does (for
//! feeding another engine exactly the prompt SquatchServe sees), and text of
//! token ids.
//!
//!   tokcli <model_dir> prompt [--thinking]   (user message on stdin, used exactly, so no trailing newline;
//!                                            thinking off unless --thinking, as sscheck.py asks; ids, one line)
//!   tokcli <model_dir> encode                (raw text on stdin, special tokens recognized; ids)
//!   tokcli <model_dir> decode                (ids on stdin, space- or newline-separated; text on stdout)

use squatchserve_core::chat::{self, ChatOptions};
use squatchserve_core::json::Value;
use squatchserve_core::tokenizer::Tokenizer;
use std::io::{Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: tokcli <model_dir> prompt [--thinking] | encode | decode  (input on stdin)");
        std::process::exit(2);
    }
    let tok = Tokenizer::from_dir(std::path::Path::new(&args[1])).unwrap_or_else(|e| {
        eprintln!("tokenizer: {e}");
        std::process::exit(1)
    });
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).expect("stdin");
    let mut out = std::io::stdout().lock();
    match args[2].as_str() {
        "prompt" => {
            let thinking = args.iter().any(|a| a == "--thinking");
            let msg = Value::obj([("role", Value::String("user".into())), ("content", Value::String(input.clone()))]);
            let opts = ChatOptions { enable_thinking: Some(thinking), ..Default::default() };
            let (segs, _) = chat::encode(&[msg], None, &opts).unwrap_or_else(|e| {
                eprintln!("chat template: {e}");
                std::process::exit(1)
            });
            let ids = chat::to_tokens(&tok, &segs);
            let line: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            writeln!(out, "{}", line.join(" ")).unwrap();
        }
        "encode" => {
            let ids = tok.encode(&input, true);
            let line: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            writeln!(out, "{}", line.join(" ")).unwrap();
        }
        "decode" => {
            let ids: Vec<u32> = input
                .split_whitespace()
                .map(|s| {
                    s.parse().unwrap_or_else(|_| {
                        eprintln!("not a token id: {s:?}");
                        std::process::exit(1)
                    })
                })
                .collect();
            write!(out, "{}", tok.decode(&ids)).unwrap();
        }
        other => {
            eprintln!("unknown command {other:?}");
            std::process::exit(2);
        }
    }
}
