//! Bandwidth of the bf16 GEMV for the model's weight shapes (one row of x).
//!   SQUATCHSERVE_VK_PROFILE=1 cargo run --release -p squatchserve-vulkan --example gemv_bench
use squatchserve_core::backend::*;
fn main() {
    let be = squatchserve_vulkan::VulkanBackend::new().unwrap();
    let shapes = [(8192usize, 2048usize, "q / DeltaNet qkv"), (4096, 2048, "DeltaNet z"), (2048, 4096, "o / DeltaNet out"), (256, 8192, "hyper down"), (8192, 256, "hyper up"), (4, 8192, "hyper inject"), (512, 2048, "shared gate/up"), (2048, 512, "shared down"), (32, 2048, "DeltaNet a/b"), (256, 2048, "router"), (248320, 2048, "lm_head")];
    for &(m, k, what) in &shapes {
        // enough copies (>= 256 MB) that every read comes from memory, as in decoding
        let copies = (256usize << 20).div_ceil(m * k * 2).max(1);
        let ws: Vec<LinearWeight> = (0..copies).map(|_| LinearWeight::Bf16(be.upload(HostData::Bf16(&vec![0x3c00u16; m * k]), &[m, k]).unwrap())).collect();
        let x = be.upload(HostData::Bf16(&vec![0x3f80u16; k]), &[1, k]).unwrap();
        for lw in &ws { be.linear(&x, lw).unwrap(); }
        be.take_profile();
        let reps = copies.max(20);
        for i in 0..reps { be.linear(&x, &ws[i % copies]).unwrap(); }
        let p = be.take_profile();
        let ms: f64 = p.iter().map(|e| e.2).sum::<f64>() / reps as f64;
        println!("{what:<18} {m:>6} x {k:<5} {:>8.1} us  {:>6.0} GB/s", ms * 1e3, (m * k * 2) as f64 / (ms * 1e-3) / 1e9);
    }
}
