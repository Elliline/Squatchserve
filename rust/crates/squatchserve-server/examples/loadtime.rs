//! How long a model takes to load, and what the weight cache did.
//!
//!   cargo run --release -p squatchserve-server --features rocm,vulkan --example loadtime -- \
//!       <model_dir> --backend rocm --weights q4

use squatchserve_core::model::{LoadOptions, Model, WeightFormat};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(args.get(1).expect("usage: loadtime <model_dir> --backend <name> [--weights q4]"));
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let backend = flag("--backend").unwrap_or_else(|| "auto".into());
    let weights = flag("--weights").map(|w| WeightFormat::parse(&w).expect("--weights bf16|fp8|q8|q4")).unwrap_or_default();
    let mtp = args.iter().any(|a| a == "--mtp");
    let t = Instant::now();
    let be = squatchserve_server::backends::create(&backend).unwrap_or_else(|e| panic!("backend {backend}: {e}"));
    let model = Model::load(&dir, be, &LoadOptions { load_mtp: mtp, weights, ..Default::default() }).unwrap();
    println!("{backend} {}: loaded in {:.1} s; {}", weights.name(), t.elapsed().as_secs_f64(), if model.weight_cache.is_empty() { "no cache" } else { &model.weight_cache });
}
