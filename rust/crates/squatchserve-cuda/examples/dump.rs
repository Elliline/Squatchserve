//! Debug: one reference prompt through the CUDA backend with SQUATCHSERVE_DUMP_DIR set.
use squatchserve_core::model::{LoadOptions, Model};
use squatchserve_core::reference::{reference_dir, Reference};
use std::sync::Arc;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let pid = args.get(2).cloned().unwrap_or_else(|| "capital".into());
    let r = Reference::load(&reference_dir()).unwrap();
    let p = r.prompts.iter().find(|p| p.id == pid).expect("prompt id");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).unwrap());
    let model = Model::load(args[1].as_ref(), be, &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    eprintln!("loaded in {:.1} s", model.load_seconds);
    let mut st = model.new_state(p.prompt_ids.len() + 8).unwrap();
    let t = std::time::Instant::now();
    let logits = model.forward(&mut st, &p.prompt_ids, None).unwrap();
    let top = squatchserve_core::sampling::argmax(&logits);
    eprintln!("forward of {} tokens in {:.2} s; top token {top} ({:?})", p.prompt_ids.len(), t.elapsed().as_secs_f64(), logits[top as usize]);
}
