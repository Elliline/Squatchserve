//! Debug helper: run one reference prompt through the CPU backend with
//! SQUATCHSERVE_DUMP_DIR set, to compare against dump_layers.py.
//!   SQUATCHSERVE_DUMP_DIR=/tmp/d cargo run --release -p squatchserve-cpu --example dump -- <model_dir> [prompt_id] [f64]

use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::reference::{reference_dir, Reference};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::PathBuf::from(&args[1]);
    let pid = args.get(2).cloned().unwrap_or_else(|| "capital".into());
    let be: Arc<dyn squatchserve_core::backend::Backend> = if args.get(3).map(|s| s == "f64").unwrap_or(false) {
        Arc::new(squatchserve_cpu::CpuBackend::<f64>::precise())
    } else {
        Arc::new(squatchserve_cpu::CpuBackend::new())
    };
    let r = Reference::load(&reference_dir()).unwrap();
    let p = r.prompts.iter().find(|p| p.id == pid).expect("prompt id");
    let model = Model::load(&dir, be, &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let mut st = model.new_state(p.prompt_ids.len() + 8).unwrap();
    let t = std::time::Instant::now();
    let logits = model.forward(&mut st, &p.prompt_ids, None).unwrap();
    let top = squatchserve_core::sampling::argmax(&logits);
    eprintln!("forward of {} tokens in {:.1} s; top token {top} ({:?})", p.prompt_ids.len(), t.elapsed().as_secs_f64(), logits[top as usize]);
}
