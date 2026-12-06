//! Debug: feed the reference's layer-L MoE input (from dump_layers.py) through
//! our router + experts and compare with the reference's outputs.
use squatchserve_core::backend::{Backend, HostData};
use squatchserve_core::json;
use squatchserve_core::model::{LoadOptions, Model};
use std::sync::Arc;

fn load(dir: &str, name: &str) -> (usize, usize, Vec<f32>) {
    let idx = json::parse(&std::fs::read_to_string(format!("{dir}/dump.json")).unwrap()).unwrap();
    let e = idx.get(name).unwrap();
    let (r, c, o) = (e.get("rows").unwrap().as_i64().unwrap() as usize, e.get("cols").unwrap().as_i64().unwrap() as usize, e.get("offset").unwrap().as_i64().unwrap() as usize);
    let raw = std::fs::read(format!("{dir}/dump.bin")).unwrap();
    (r, c, raw[o..o + r * c * 4].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

fn rel(a: &[f32], b: &[f32]) -> (f64, f64, usize) {
    let mut num = 0.0; let mut den = 0.0; let mut mx: f64 = 0.0; let mut ndiff = 0;
    for (x, y) in a.iter().zip(b) { let d = (*x as f64 - *y as f64).abs(); num += d * d; den += (*y as f64).powi(2); mx = mx.max(d); if d > 0.0 { ndiff += 1; } }
    ((num / den).sqrt(), mx, ndiff)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mdir, ddir, layer) = (&a[1], &a[2], a[3].parse::<usize>().unwrap());
    let be: Arc<dyn Backend> = Arc::new(squatchserve_cpu::CpuBackend::new());
    let model = Model::load(mdir.as_ref(), be.clone(), &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let (r, c, x) = load(ddir, &format!("layer{layer}.mlp_hc.x"));
    let bits: Vec<u16> = x.iter().map(|v| squatchserve_core::numerics::f32_to_bf16_bits(*v)).collect();
    let xt = be.upload(HostData::Bf16(&bits), &[r, c]).unwrap();
    let (routes, routed, full) = model.debug_moe(layer, &xt).unwrap();
    let routed = be.to_host_f32(&routed).unwrap();
    let full = be.to_host_f32(&full).unwrap();
    let (_, _, ref_routed) = load(ddir, &format!("layer{layer}.moe.routed"));
    let (_, _, ref_full) = load(ddir, &format!("layer{layer}.moe"));
    println!("routed: rel {:.3e} max {:.3e} differing {}/{}", rel(&routed, &ref_routed).0, rel(&routed, &ref_routed).1, rel(&routed, &ref_routed).2, routed.len());
    println!("full:   rel {:.3e} max {:.3e}", rel(&full, &ref_full).0, rel(&full, &ref_full).1);
    // our router logits vs the reference's
    let (_, _, ref_logits) = load(ddir, &format!("layer{layer}.router.logits"));
    let (_, _, ref_w) = load(ddir, &format!("layer{layer}.router.weights"));
    let (_, k, ref_e) = load(ddir, &format!("layer{layer}.router.experts"));
    let mut differ = 0;
    for t in 0..r {
        let ours: std::collections::BTreeSet<u32> = routes.iter().filter(|q| q.token as usize == t).map(|q| q.expert).collect();
        let theirs: std::collections::BTreeSet<u32> = ref_e[t * k..(t + 1) * k].iter().map(|v| *v as u32).collect();
        if ours != theirs { differ += 1; println!("  token {t}: experts differ: ours {ours:?} ref {theirs:?}"); }
    }
    println!("tokens with a different expert set: {differ}/{r}");
    let _ = ref_logits;
    // run our experts with the REFERENCE's routing
    let ref_routes: Vec<squatchserve_core::backend::Route> = (0..r * k).map(|i| squatchserve_core::backend::Route {
        token: (i / k) as u32, slot: (i % k) as u32, expert: ref_e[i] as u32, weight: ref_w[i] }).collect();
    let routed2 = be.to_host_f32(&model.debug_experts(layer, &xt, &ref_routes).unwrap()).unwrap();
    let e2 = rel(&routed2, &ref_routed);
    println!("routed with the reference's routing: rel {:.3e} max {:.3e} differing {}/{}", e2.0, e2.1, e2.2, routed2.len());
    // per-token error, to spot routing differences
    for t in 0..r {
        let (e, m, _) = rel(&routed[t * c..(t + 1) * c], &ref_routed[t * c..(t + 1) * c]);
        if e > 0.01 {
            let ex: Vec<u32> = routes.iter().filter(|q| q.token as usize == t).map(|q| q.expert).collect();
            println!("  token {t}: rel {e:.3e} max {m:.3e} experts {ex:?}");
        }
    }
}
