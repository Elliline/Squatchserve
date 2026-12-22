//! Dev benchmark: the routed experts of 1 to 32 decode tokens (routing + gate/up + down) on Qwen4 shapes, back to back (serial).
//!   moebench [tokens] [rows per simdgroup: 1 (default) or 4]
#[cfg(not(target_os = "macos"))]
fn main() {}
#[cfg(target_os = "macos")]
fn main() {
    use squatchserve_core::backend::*;
    use squatchserve_core::numerics::f32_to_bf16_bits;
    let be = squatchserve_metal::MetalBackend::new().expect("Metal GPU");
    be.set_concurrent(false).unwrap();
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    if !(1..=32).contains(&rows) {
        eprintln!("tokens must be 1 to 32 (more leave the decode kernels)");
        std::process::exit(2);
    }
    let per_sg: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    be.set_moe_rows(per_sg);
    let mut seed = 5u64;
    let mut next = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    let (ne, inter, hid, group) = (256usize, 512usize, 2048usize, 64usize);
    let mut aff = |m: usize, k: usize, bits: usize| -> LinearWeight {
        let q: Vec<u8> = (0..m * k * bits / 8).map(|_| next() as u8).collect();
        let sc: Vec<u16> = (0..m * k / group).map(|_| f32_to_bf16_bits(0.004 + (next() % 100) as f32 * 1e-4)).collect();
        let bi: Vec<u16> = (0..m * k / group).map(|_| f32_to_bf16_bits(-0.05 + (next() % 100) as f32 * 1e-3)).collect();
        LinearWeight::Affine { w: be.upload(HostData::U8(&q), &[m, k * bits / 8]).unwrap(), scales: be.upload(HostData::Bf16(&sc), &[m, k / group]).unwrap(), biases: be.upload(HostData::Bf16(&bi), &[m, k / group]).unwrap(), bits, group, out: m, inp: k }
    };
    let sets: Vec<ExpertSet> = (0..4).map(|_| {
        let ex: Vec<Expert> = (0..ne).map(|_| Expert { gate: aff(inter, hid, 4), up: aff(inter, hid, 4), down: aff(hid, inter, 5) }).collect();
        be.prepare_experts(ex).unwrap()
    }).collect();
    let mut seed2 = 9u64;
    let mut nx = move || { seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed2 >> 33 };
    let xs: Vec<Tensor> = (0..16).map(|_| be.upload(HostData::Bf16(&(0..rows * hid).map(|_| f32_to_bf16_bits((nx() % 2000) as f32 / 1000.0 - 1.0)).collect::<Vec<_>>()), &[rows, hid]).unwrap()).collect();
    let ls: Vec<Tensor> = (0..16).map(|_| be.upload(HostData::Bf16(&(0..rows * ne).map(|_| f32_to_bf16_bits((nx() % 4000) as f32 / 1000.0 - 2.0)).collect::<Vec<_>>()), &[rows, ne]).unwrap()).collect();
    let i = std::cell::Cell::new(0usize);
    let one = || { let j = i.get(); i.set(j + 1); let _ = be.moe_routed(&xs[j % 16], &ls[(j / 3) % 16], &sets[j % 4], 8, true).unwrap(); };
    let time = || -> f64 {
        let mut v: Vec<f64> = (0..9).map(|_| { be.synchronize().unwrap(); let _ = be.take_gpu_seconds(); for _ in 0..100 { one(); } be.synchronize().unwrap(); be.take_gpu_seconds() / 100.0 }).collect();
        v.sort_by(f64::total_cmp);
        v[4] * 1e6
    };
    for _ in 0..3 { println!("moe_routed {rows} token(s), {} row(s) per simdgroup: {:.2} µs", if per_sg == 4 { 4 } else { 1 }, time()); }
    if std::env::var_os("SQUATCHSERVE_METAL_PROFILE").is_some() {
        let _ = be.take_profile();
        for _ in 0..200 { one(); }
        be.synchronize().unwrap();
        for (k, t, c) in be.take_profile() { println!("  {k:<22} {:.2} µs", t * 1e6 / c as f64); }
    }
}
