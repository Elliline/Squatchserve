//! A check of a backend's GGUF kernels (`LinearWeight::Gguf`) against the
//! CPU backend, on synthetic blocks of every type with GPU kernels: dense
//! products for 1 to 11 rows (past 8 the prompt path), the same rows alone
//! (batch invariance: bit-identical), and routed experts. Used by the
//! GPU backends' tests.

use crate::backend::{Backend, Expert, HostData, LinearWeight, Route};
use crate::gguf::GgmlType;
use crate::numerics::{bf16_to_f32, f32_to_bf16_bits};

/// Block types with GPU kernels.
pub const TYPES: [GgmlType; 5] = [GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Iq4Xs];

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// `m` rows of `k` values of `ty`: random bytes, with every block's f16
/// scales set to small finite values (0.004 .. 0.016).
pub fn weight_bytes(ty: GgmlType, m: usize, k: usize, seed: u64) -> Vec<u8> {
    let (bn, bs) = ty.block();
    let mut r = Lcg(seed);
    let mut b: Vec<u8> = (0..m * k / bn * bs).map(|_| r.next() as u8).collect();
    const SCALES: [u16; 3] = [0x1C1F, 0x211F, 0x2400];
    let scale_at: &[usize] = match ty {
        GgmlType::Q8_0 | GgmlType::Iq4Xs => &[0],
        GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
        GgmlType::Q6K => &[208],
        _ => &[],
    };
    for blk in b.chunks_exact_mut(bs) {
        for &o in scale_at {
            let s = SCALES[r.next() as usize % 3];
            blk[o..o + 2].copy_from_slice(&s.to_le_bytes());
        }
    }
    b
}

fn x_bf16(n: usize, k: usize, seed: u64) -> Vec<u16> {
    let mut r = Lcg(seed);
    (0..n * k).map(|_| f32_to_bf16_bits((r.next() % 2001) as f32 / 1000.0 - 1.0)).collect()
}

fn gguf_weight(be: &dyn Backend, ty: GgmlType, m: usize, k: usize, seed: u64) -> LinearWeight {
    let b = weight_bytes(ty, m, k, seed);
    let rb = b.len() / m;
    LinearWeight::Gguf { w: be.upload(HostData::U8(&b), &[m, rb]).expect("upload"), ty, out: m, inp: k }
}

/// Values agree as two float32 sums rounded to bf16 may: within a few bf16
/// steps of the value, or a small part of the row's size.
fn close(g: &[f32], c: &[f32], cols: usize) -> Result<(), String> {
    for (i, (row_g, row_c)) in g.chunks(cols).zip(c.chunks(cols)).enumerate() {
        let rms = (row_c.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt();
        for (j, (&a, &b)) in row_g.iter().zip(row_c).enumerate() {
            if !((a - b).abs() <= 0.02 * b.abs() + 0.01 * rms) {
                return Err(format!("row {i}, column {j}: {a} against the CPU's {b} (row rms {rms})"));
            }
        }
    }
    Ok(())
}

/// Every type, a few shapes, 1..=11 rows; then routed experts. Err names
/// the first mismatch.
pub fn check(gpu: &dyn Backend, cpu: &dyn Backend) -> Result<(), String> {
    let read = |be: &dyn Backend, t: &crate::backend::Tensor| be.to_host_f32(t).map_err(|e| e.message);
    for (ti, &ty) in TYPES.iter().enumerate() {
        // threads per row 8, 16, 32 (k 768: lanes idle), 64, 128, 256 with
        // several pieces a lane (k 8960); row counts not a multiple of the
        // rows per workgroup
        for &(m, k) in &[(40usize, 256usize), (37, 512), (37, 768), (64, 2048), (13, 4096), (9, 8960)] {
            let seed = 1000 * ti as u64 + k as u64;
            let wg = gguf_weight(gpu, ty, m, k, seed);
            let wc = gguf_weight(cpu, ty, m, k, seed);
            for &n in &[1usize, 2, 3, 5, 8, 11] {
                let x = x_bf16(n, k, seed + n as u64);
                let xg = gpu.upload(HostData::Bf16(&x), &[n, k]).map_err(|e| e.message)?;
                let xc = cpu.upload(HostData::Bf16(&x), &[n, k]).map_err(|e| e.message)?;
                let yg = read(gpu, &gpu.linear(&xg, &wg).map_err(|e| format!("{} {m}x{k} n={n}: {}", ty.name(), e.message))?)?;
                let yc = read(cpu, &cpu.linear(&xc, &wc).map_err(|e| e.message)?)?;
                close(&yg, &yc, m).map_err(|e| format!("{} {m}x{k}, {n} rows: {e}", ty.name()))?;
                // each row alone gives the same bits
                for r in [0, n - 1] {
                    let x1 = gpu.upload(HostData::Bf16(&x[r * k..(r + 1) * k]), &[1, k]).map_err(|e| e.message)?;
                    let y1 = read(gpu, &gpu.linear(&x1, &wg).map_err(|e| e.message)?)?;
                    if y1.iter().map(|v| v.to_bits()).ne(yg[r * m..(r + 1) * m].iter().map(|v| v.to_bits())) {
                        return Err(format!("{} {m}x{k}: row {r} of {n} differs from the same row alone", ty.name()));
                    }
                }
            }
        }
    }
    // routed experts: gate/up of one type, down of another
    // (512, 256): butterfly sums only; (2048, 768): shared-memory sums
    // (64 threads a row) for gate/up, 32 for down
    for (gt, dt, hidden, inter) in [
        (GgmlType::Q4K, GgmlType::Q5K, 512usize, 256usize),
        (GgmlType::Iq4Xs, GgmlType::Q6K, 512, 256),
        (GgmlType::Q5K, GgmlType::Q8_0, 512, 256),
        (GgmlType::Q4K, GgmlType::Q6K, 2048, 768),
        (GgmlType::Iq4Xs, GgmlType::Q5K, 2048, 768),
    ] {
        let ne = 4usize;
        let make = |be: &dyn Backend| -> Vec<Expert> {
            (0..ne)
                .map(|e| Expert {
                    gate: gguf_weight(be, gt, inter, hidden, 10 + e as u64),
                    up: gguf_weight(be, gt, inter, hidden, 20 + e as u64),
                    down: gguf_weight(be, dt, hidden, inter, 30 + e as u64),
                })
                .collect()
        };
        let eg = gpu.prepare_experts(make(gpu)).map_err(|e| e.message)?;
        let ec = cpu.prepare_experts(make(cpu)).map_err(|e| e.message)?;
        let n = 3;
        let x = x_bf16(n, hidden, 7);
        let routes: Vec<Route> = (0..n)
            .flat_map(|t| (0..2).map(move |s| Route { token: t as u32, slot: s as u32, expert: ((t + 2 * s) % ne) as u32, weight: bf16_to_f32(f32_to_bf16_bits(0.5 + 0.1 * s as f32)) }))
            .collect();
        let xg = gpu.upload(HostData::Bf16(&x), &[n, hidden]).map_err(|e| e.message)?;
        let xc = cpu.upload(HostData::Bf16(&x), &[n, hidden]).map_err(|e| e.message)?;
        let yg = read(gpu, &gpu.moe_experts(&xg, &routes, &eg).map_err(|e| format!("experts {}/{}: {}", gt.name(), dt.name(), e.message))?)?;
        let yc = read(cpu, &cpu.moe_experts(&xc, &routes, &ec).map_err(|e| e.message)?)?;
        close(&yg, &yc, hidden).map_err(|e| format!("experts {}/{}: {e}", gt.name(), dt.name()))?;
    }
    Ok(())
}
