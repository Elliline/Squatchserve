//! The CPU reference backend.
//!
//! Plain Rust, written to be read: every op is the formula from the
//! `Backend` docs, in the most direct form. It is slow, and that is fine; it
//! is what the other backends are checked against.
//!
//! Two flavours share this code:
//!  - `CpuBackend::new()` ("cpu"): values stored as float32, rounded to
//!    bfloat16 exactly where the contract says, sums in float32. This is
//!    the reference SquatchServe behaviour.
//!  - `CpuBackend::<f64>::precise()` ("cpu-f64"): float64 everywhere and no
//!    rounding at all (weights are still the model's bf16 values). This is
//!    the "true" answer the rounding-noise check compares everyone against.
//!
//! Weights are read straight from the memory-mapped checkpoint (no copy);
//! FP8 experts are turned into their bf16 values row block by row block as
//! they are used.

use squatchserve_core::backend::*;
use squatchserve_core::error::{Error, Result};
use squatchserve_core::numerics::{bf16_to_f32, fp8_e4m3_to_f32, nvfp4_weight, round_bf16};
use squatchserve_core::safetensors::{MappedFile, StDtype};
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, RwLock};

/// The number type the backend computes in.
pub trait Elem:
    Copy + Send + Sync + 'static + PartialOrd + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    const PRECISE: bool;
    fn of(x: f64) -> Self;
    fn of32(x: f32) -> Self;
    fn f32(self) -> f32;
    fn f64(self) -> f64;
    /// Round to bf16 (identity in precise mode).
    fn rb(self) -> Self;
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
    fn ln_1p(self) -> Self;
    fn abs(self) -> Self;
    fn zero() -> Self {
        Self::of(0.0)
    }
    fn one() -> Self {
        Self::of(1.0)
    }
}

impl Elem for f32 {
    const PRECISE: bool = false;
    fn of(x: f64) -> Self {
        x as f32
    }
    fn of32(x: f32) -> Self {
        x
    }
    fn f32(self) -> f32 {
        self
    }
    fn f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn rb(self) -> Self {
        round_bf16(self)
    }
    fn exp(self) -> Self {
        f32::exp(self)
    }
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    fn ln_1p(self) -> Self {
        f32::ln_1p(self)
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
}

impl Elem for f64 {
    const PRECISE: bool = true;
    fn of(x: f64) -> Self {
        x
    }
    fn of32(x: f32) -> Self {
        x as f64
    }
    fn f32(self) -> f32 {
        self as f32
    }
    fn f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn rb(self) -> Self {
        self
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn ln_1p(self) -> Self {
        f64::ln_1p(self)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

fn sigmoid<E: Elem>(x: E) -> E {
    E::one() / (E::one() + (-x).exp())
}
fn silu<E: Elem>(x: E) -> E {
    x / (E::one() + (-x).exp())
}

/// A CPU tensor's storage.
pub enum CpuBuf<E: Elem> {
    /// Computed values (activations, caches, state, small weights).
    Vals(RwLock<Vec<E>>),
    /// Bytes inside a mapped checkpoint file: bf16 (little-endian) or FP8.
    Mapped { file: Arc<MappedFile>, start: usize, end: usize, dtype: StDtype },
    /// Uploaded raw bytes (FP8).
    Bytes(Vec<u8>),
}

impl<E: Elem> CpuBuf<E> {
    fn bytes(&self) -> Option<&[u8]> {
        match self {
            CpuBuf::Mapped { file, start, end, .. } => Some(&file.map[*start..*end]),
            CpuBuf::Bytes(b) => Some(b),
            CpuBuf::Vals(_) => None,
        }
    }
}

pub struct CpuBackend<E: Elem = f32> {
    threads: usize,
    _e: std::marker::PhantomData<E>,
}

impl CpuBackend<f32> {
    pub fn new() -> Self {
        CpuBackend { threads: default_threads(), _e: std::marker::PhantomData }
    }
}

impl Default for CpuBackend<f32> {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend<f64> {
    pub fn precise() -> Self {
        CpuBackend { threads: default_threads(), _e: std::marker::PhantomData }
    }
}

fn default_threads() -> usize {
    std::env::var("SQUATCHSERVE_CPU_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4))
        .clamp(1, 256)
}

/// Split `0..len` into up to `parts` contiguous ranges.
fn ranges(len: usize, parts: usize) -> Vec<std::ops::Range<usize>> {
    let parts = parts.clamp(1, len.max(1));
    let base = len / parts;
    let extra = len % parts;
    let mut out = Vec::with_capacity(parts);
    let mut s = 0;
    for i in 0..parts {
        let l = base + usize::from(i < extra);
        out.push(s..s + l);
        s += l;
    }
    out
}

impl<E: Elem> CpuBackend<E> {
    fn vals(&self, data: Vec<E>, dtype: DType, shape: &[usize]) -> Tensor {
        Tensor::new(dtype, shape.to_vec(), Arc::new(CpuBuf::Vals(RwLock::new(data))))
    }
    fn act(&self, data: Vec<E>, shape: &[usize]) -> Tensor {
        self.vals(data, DType::BF16, shape)
    }

    fn buf<'a>(&self, t: &'a Tensor) -> Result<&'a CpuBuf<E>> {
        t.downcast::<CpuBuf<E>>()
    }

    /// Values of a tensor (copied out; weights are converted from bf16).
    fn read(&self, t: &Tensor) -> Result<Vec<E>> {
        match self.buf(t)? {
            CpuBuf::Vals(v) => Ok(v.read().map_err(|_| Error::backend("lock poisoned"))?.clone()),
            CpuBuf::Mapped { dtype: StDtype::BF16, .. } => {
                let b = self.buf(t)?.bytes().unwrap();
                Ok(b.chunks_exact(2).map(|c| E::of32(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))).collect())
            }
            CpuBuf::Mapped { dtype: StDtype::F32, .. } => {
                let b = self.buf(t)?.bytes().unwrap();
                Ok(b.chunks_exact(4).map(|c| E::of32(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect())
            }
            _ => Err(Error::backend(format!("tensor {:?} {:?} has no values", t.dtype, t.shape))),
        }
    }

    /// Run `f(range)` over pieces of `0..len` on several threads when the work
    /// is big, concatenating the results in order.
    fn par_map<T: Send, F>(&self, len: usize, work: usize, f: F) -> Vec<T>
    where
        F: Fn(std::ops::Range<usize>) -> Vec<T> + Sync,
    {
        if self.threads <= 1 || work < (1 << 18) || len < 2 {
            return f(0..len);
        }
        let rs = ranges(len, self.threads);
        let parts: Vec<Vec<T>> = std::thread::scope(|s| {
            let hs: Vec<_> = rs.iter().map(|r| {
                let r = r.clone();
                let f = &f;
                s.spawn(move || f(r))
            }).collect();
            hs.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
        });
        parts.into_iter().flatten().collect()
    }

    /// y = x · Wᵀ for a bf16 or FP8 weight. x is `[n, k]` values.
    fn matmul(&self, x: &[E], n: usize, w: &LinearWeight) -> Result<Vec<E>> {
        let (m, k) = (w.out_features(), w.in_features());
        if x.len() != n * k {
            return Err(Error::backend(format!("linear: input has {} values, expected {n} x {k}", x.len())));
        }
        match w {
            LinearWeight::Bf16(t) => {
                let wb = match self.buf(t)? {
                    CpuBuf::Mapped { dtype: StDtype::BF16, .. } => self.buf(t)?.bytes().unwrap(),
                    CpuBuf::Vals(_) => {
                        // uploaded bf16 weight (tests): go through values
                        let wv = self.read(t)?;
                        return Ok(self.matmul_vals(x, n, &wv, m, k));
                    }
                    _ => return Err(Error::backend("bf16 linear weight in an unexpected form")),
                };
                // output columns in parallel; each worker writes its own block
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut out = vec![E::zero(); n * r.len()];
                    let mut wrow = vec![E::zero(); k];
                    for (jj, j) in r.clone().enumerate() {
                        for (i, c) in wb[j * k * 2..(j + 1) * k * 2].chunks_exact(2).enumerate() {
                            wrow[i] = E::of32(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                        }
                        for t in 0..n {
                            out[t * r.len() + jj] = dot(&x[t * k..(t + 1) * k], &wrow).rb();
                        }
                    }
                    // transpose to (column-major per block) -> we return per-column groups
                    let mut by_col = Vec::with_capacity(out.len());
                    for jj in 0..r.len() {
                        for t in 0..n {
                            by_col.push(out[t * r.len() + jj]);
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
            LinearWeight::Fp8Block { w, scale, block } => {
                let wb = self.buf(w)?.bytes().ok_or_else(|| Error::backend("FP8 weight without bytes"))?;
                let sc: Vec<f32> = self.read(scale)?.into_iter().map(|v| v.f32()).collect();
                let (b0, b1) = (block[0], block[1]);
                let scols = k.div_ceil(b1);
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut by_col = Vec::with_capacity(n * r.len());
                    let mut wrow = vec![E::zero(); k];
                    for j in r {
                        let srow = &sc[(j / b0) * scols..(j / b0 + 1) * scols];
                        for (i, &b) in wb[j * k..(j + 1) * k].iter().enumerate() {
                            // the reference's dequantized bf16 weight
                            wrow[i] = E::of32(round_bf16(fp8_e4m3_to_f32(b) * srow[i / b1]));
                        }
                        for t in 0..n {
                            by_col.push(dot(&x[t * k..(t + 1) * k], &wrow).rb());
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
            LinearWeight::Nvfp4 { w, scale, global } => {
                let wb = self.buf(w)?.bytes().ok_or_else(|| Error::backend("NVFP4 weight without bytes"))?;
                let sb = self.buf(scale)?.bytes().ok_or_else(|| Error::backend("NVFP4 scales without bytes"))?;
                let (kh, ks) = (k / 2, k / 16);
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut by_col = Vec::with_capacity(n * r.len());
                    let mut wrow = vec![E::zero(); k];
                    for j in r {
                        let (pr, sr) = (&wb[j * kh..(j + 1) * kh], &sb[j * ks..(j + 1) * ks]);
                        for (i, v) in wrow.iter_mut().enumerate() {
                            *v = E::of32(nvfp4_weight(pr, sr, *global, i));
                        }
                        for t in 0..n {
                            by_col.push(dot(&x[t * k..(t + 1) * k], &wrow).rb());
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
            LinearWeight::Quant { w, scale, bits, group, cols: kc } => {
                if *kc != k || k % group != 0 {
                    return Err(Error::backend("quantized weight doesn't match the input"));
                }
                let wb = self.buf(w)?.bytes().ok_or_else(|| Error::backend("quantized weight without bytes"))?;
                let sc: Vec<f32> = self.read(scale)?.into_iter().map(|v| v.f32()).collect();
                let (bits, gpr) = (*bits, k / group);
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut by_col = Vec::with_capacity(n * r.len());
                    let mut wrow = vec![E::zero(); k];
                    for j in r {
                        // q · scale, not rounded to bf16 (a lossy format of our own)
                        for (i, wv) in wrow.iter_mut().enumerate() {
                            *wv = E::of32(LinearWeight::quant_value(wb, bits, k, j, i) as f32) * E::of32(sc[j * gpr + i / group]);
                        }
                        for t in 0..n {
                            by_col.push(dot(&x[t * k..(t + 1) * k], &wrow).rb());
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
            LinearWeight::Affine { w, scales, biases, bits, group, .. } => {
                let (bits, group) = (*bits, *group);
                if !(2..=8).contains(&bits) || group == 0 || k % group != 0 || (k * bits) % 32 != 0 {
                    return Err(Error::backend("affine weight: unsupported bits or group size"));
                }
                let row_bytes = k * bits / 8;
                let wb = self.buf(w)?.bytes().ok_or_else(|| Error::backend("affine weight without bytes"))?;
                let sc: Vec<f32> = self.read(scales)?.into_iter().map(|v| v.f32()).collect();
                let bi: Vec<f32> = self.read(biases)?.into_iter().map(|v| v.f32()).collect();
                let groups = k / group;
                if wb.len() < m * row_bytes || sc.len() < m * groups || bi.len() < m * groups {
                    return Err(Error::backend("affine weight: sizes don't match its shape"));
                }
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut by_col = Vec::with_capacity(n * r.len());
                    let mut wrow = vec![E::zero(); k];
                    for j in r {
                        let packed = &wb[j * row_bytes..(j + 1) * row_bytes];
                        for (i, wv) in wrow.iter_mut().enumerate() {
                            let g = j * groups + i / group;
                            *wv = E::of32(affine_value(packed, i, bits, sc[g], bi[g]));
                        }
                        for t in 0..n {
                            by_col.push(dot(&x[t * k..(t + 1) * k], &wrow).rb());
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
            LinearWeight::Gguf { w, ty, inp, .. } => {
                let row = ty.row_bytes(*inp as u64).ok_or_else(|| Error::backend("GGUF weight: rows are not whole blocks"))? as usize;
                let wb = self.buf(w)?.bytes().ok_or_else(|| Error::backend("GGUF weight without bytes"))?;
                if *inp != k || wb.len() < m * row {
                    return Err(Error::backend("GGUF weight: sizes don't match its shape"));
                }
                let ty = *ty;
                // a type the decoder doesn't know is an error here, not a
                // panic in a worker
                if m > 0 {
                    squatchserve_core::gguf::dequantize(ty, &wb[..row], &mut vec![0f32; k])?;
                }
                let cols = self.par_map(m, n * m * k, |r| {
                    let mut by_col = Vec::with_capacity(n * r.len());
                    let mut deq = vec![0f32; k];
                    let mut wrow = vec![E::zero(); k];
                    for j in r {
                        // the block's float32 value, not rounded to bf16
                        squatchserve_core::gguf::dequantize(ty, &wb[j * row..(j + 1) * row], &mut deq).expect("type and sizes checked above");
                        for (wv, &d) in wrow.iter_mut().zip(&deq) {
                            *wv = E::of32(d);
                        }
                        for t in 0..n {
                            by_col.push(dot(&x[t * k..(t + 1) * k], &wrow).rb());
                        }
                    }
                    by_col
                });
                Ok(transpose_cols(&cols, n, m))
            }
        }
    }

    fn matmul_vals(&self, x: &[E], n: usize, w: &[E], m: usize, k: usize) -> Vec<E> {
        let mut y = vec![E::zero(); n * m];
        for t in 0..n {
            for j in 0..m {
                y[t * m + j] = dot(&x[t * k..(t + 1) * k], &w[j * k..(j + 1) * k]).rb();
            }
        }
        y
    }

    fn write<'a>(&self, t: &'a Tensor) -> Result<std::sync::RwLockWriteGuard<'a, Vec<E>>> {
        match t.downcast::<CpuBuf<E>>()? {
            CpuBuf::Vals(v) => v.write().map_err(|_| Error::backend("lock poisoned")),
            _ => Err(Error::backend("this tensor can't be written (it is a weight)")),
        }
    }
}

/// Columns came back grouped per column (n values each, in column order);
/// rebuild the row-major `[n, m]` matrix.
fn transpose_cols<E: Elem>(by_col: &[E], n: usize, m: usize) -> Vec<E> {
    let mut y = vec![E::zero(); n * m];
    for j in 0..m {
        for t in 0..n {
            y[t * m + j] = by_col[j * n + t];
        }
    }
    y
}

#[inline]
fn dot<E: Elem>(a: &[E], b: &[E]) -> E {
    // four partial sums: lets the compiler use vector registers
    let mut s = [E::zero(); 4];
    let chunks = a.len() / 4;
    for i in 0..chunks {
        for l in 0..4 {
            s[l] = s[l] + a[4 * i + l] * b[4 * i + l];
        }
    }
    let mut acc = (s[0] + s[1]) + (s[2] + s[3]);
    for i in chunks * 4..a.len() {
        acc = acc + a[i] * b[i];
    }
    acc
}

fn shape2(t: &Tensor) -> (usize, usize) {
    (t.rows(), t.cols())
}

impl<E: Elem> Backend for CpuBackend<E> {
    fn name(&self) -> &'static str {
        if E::PRECISE { "cpu-f64" } else { "cpu" }
    }
    /// NVFP4 experts: the reference implementation (`linear` decodes NVFP4).
    fn supports_nvfp4_experts(&self) -> bool {
        true
    }

    fn info(&self) -> BackendInfo {
        BackendInfo {
            name: self.name().into(),
            device: format!("CPU, {} threads{}", self.threads, if E::PRECISE { ", float64 checking mode" } else { "" }),
            memory_total: None,
            memory_free: None,
        }
    }

    fn upload(&self, data: HostData<'_>, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        Ok(match data {
            HostData::Bf16(v) => {
                check_len(v.len(), numel)?;
                self.act(v.iter().map(|&b| E::of32(bf16_to_f32(b))).collect(), shape)
            }
            HostData::F32(v) => {
                check_len(v.len(), numel)?;
                self.vals(v.iter().map(|&x| E::of32(x)).collect(), DType::F32, shape)
            }
            HostData::U8(v) => {
                check_len(v.len(), numel)?;
                Tensor::new(DType::U8, shape.to_vec(), Arc::new(CpuBuf::<E>::Bytes(v.to_vec())))
            }
        })
    }

    fn load_weight(&self, w: &MappedWeight, dtype: DType) -> Result<Tensor> {
        let v = &w.view;
        let (file, start, end) = v.mapping();
        match (v.dtype, dtype) {
            (StDtype::BF16, DType::BF16) | (StDtype::F8E4M3 | StDtype::U8 | StDtype::U32, DType::U8) | (StDtype::F32, DType::F32) => {
                Ok(Tensor::new(dtype, v.shape.clone(), Arc::new(CpuBuf::<E>::Mapped { file, start, end, dtype: v.dtype })))
            }
            (StDtype::BF16, DType::F32) => self.upload(HostData::F32(&v.to_f32()?), &v.shape),
            (from, to) => Err(Error::model(format!("can't load {} ({from:?}) as {to:?}", v.name))),
        }
    }

    fn zeros(&self, dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        Ok(match dtype {
            DType::U8 => Tensor::new(dtype, shape.to_vec(), Arc::new(CpuBuf::<E>::Bytes(vec![0; numel]))),
            _ => self.vals(vec![E::zero(); numel], dtype, shape),
        })
    }

    fn to_host_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        Ok(self.read(t)?.into_iter().map(|v| v.f32()).collect())
    }

    fn copy_rows(&self, dst: &Tensor, dst_row: usize, src: &Tensor, src_row: usize, n: usize) -> Result<()> {
        let c = dst.cols();
        if src.cols() != c {
            return Err(Error::backend(format!("copy_rows: {} vs {} columns", src.cols(), c)));
        }
        if src_row + n > src.rows() || dst_row + n > dst.rows() {
            return Err(Error::backend("copy_rows: rows out of range"));
        }
        let s = self.read(src)?;
        let mut d = self.write(dst)?;
        d[dst_row * c..(dst_row + n) * c].copy_from_slice(&s[src_row * c..(src_row + n) * c]);
        Ok(())
    }

    fn embedding(&self, table: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let (v, d) = shape2(table);
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= v) {
            return Err(Error::invalid(format!("token {bad} outside the embedding table")));
        }
        let mut out = Vec::with_capacity(ids.len() * d);
        match self.buf(table)?.bytes() {
            // mapped bf16 weight: read rows in place
            Some(b) => {
                for &id in ids {
                    let id = id as usize;
                    for c in b[id * d * 2..(id + 1) * d * 2].chunks_exact(2) {
                        out.push(E::of32(bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))));
                    }
                }
            }
            // uploaded table (tests)
            None => {
                let vals = self.read(table)?;
                for &id in ids {
                    out.extend_from_slice(&vals[id as usize * d..(id as usize + 1) * d]);
                }
            }
        }
        Ok(self.act(out, &[ids.len(), d]))
    }

    fn linear(&self, x: &Tensor, w: &LinearWeight) -> Result<Tensor> {
        let (n, k) = shape2(x);
        if k != w.in_features() {
            return Err(Error::backend(format!("linear: input has {k} columns, weight expects {}", w.in_features())));
        }
        let xv = self.read(x)?;
        let y = self.matmul(&xv, n, w)?;
        Ok(self.act(y, &[n, w.out_features()]))
    }

    fn rms_norm(&self, x: &Tensor, w: &Tensor, group: usize, eps: f32, unit_offset: bool) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if group == 0 || c % group != 0 {
            return Err(Error::backend("rms_norm: columns not a multiple of the group"));
        }
        let xv = self.read(x)?;
        let wv = self.read(w)?;
        let wl = wv.len();
        let eps = E::of32(eps);
        let mut y = vec![E::zero(); n * c];
        for r in 0..n {
            for g in 0..c / group {
                let base = r * c + g * group;
                let seg = &xv[base..base + group];
                let ms = dot(seg, seg) / E::of(group as f64);
                let inv = E::one() / (ms + eps).sqrt();
                for i in 0..group {
                    let col = g * group + i;
                    let wi = if unit_offset { wv[col % wl] + E::one() } else { wv[col % wl] };
                    y[base + i] = (seg[i] * inv * wi).rb();
                }
            }
        }
        Ok(self.act(y, &[n, c]))
    }

    fn gated_rms_norm(&self, x: &Tensor, z: &Tensor, w: &Tensor, group: usize, eps: f32) -> Result<Tensor> {
        check_same_shape(x, z, "gated_rms_norm")?;
        let (n, c) = shape2(x);
        let xv = self.read(x)?;
        let zv = self.read(z)?;
        let wv = self.read(w)?;
        let wl = wv.len();
        let eps = E::of32(eps);
        let mut y = vec![E::zero(); n * c];
        for r in 0..n {
            for g in 0..c / group {
                let base = r * c + g * group;
                let seg = &xv[base..base + group];
                let inv = E::one() / (dot(seg, seg) / E::of(group as f64) + eps).sqrt();
                for i in 0..group {
                    let normed = (seg[i] * inv).rb();
                    let col = g * group + i;
                    let a = (wv[col % wl] * normed).rb();
                    y[base + i] = (a * sigmoid(zv[base + i])).rb();
                }
            }
        }
        Ok(self.act(y, &[n, c]))
    }

    fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        let xv = self.read(x)?;
        let y: Vec<E> = match op {
            Unary::Silu => xv.iter().map(|&v| silu(v).rb()).collect(),
            Unary::Sigmoid => xv.iter().map(|&v| sigmoid(v).rb()).collect(),
            Unary::Scale(c) => {
                let c = E::of32(c);
                xv.iter().map(|&v| (v * c).rb()).collect()
            }
        };
        Ok(self.act(y, &x.shape))
    }

    fn binary(&self, a: &Tensor, b: &Tensor, op: Binary, bc: Broadcast) -> Result<Tensor> {
        let (n, c) = shape2(a);
        let av = self.read(a)?;
        let bv = self.read(b)?;
        let f = |x: E, y: E| match op {
            Binary::Add => (x + y).rb(),
            Binary::Mul => (x * y).rb(),
        };
        let y: Vec<E> = match bc {
            Broadcast::Same => {
                check_same_shape(a, b, "binary")?;
                av.iter().zip(&bv).map(|(&x, &y)| f(x, y)).collect()
            }
            Broadcast::RowScalar => {
                if bv.len() != n {
                    return Err(Error::backend("binary: row-scalar operand has the wrong length"));
                }
                (0..n * c).map(|i| f(av[i], bv[i / c])).collect()
            }
        };
        Ok(self.act(y, &a.shape))
    }

    fn swiglu(&self, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
        check_same_shape(gate, up, "swiglu")?;
        let g = self.read(gate)?;
        let u = self.read(up)?;
        let y = g.iter().zip(&u).map(|(&g, &u)| (silu(g).rb() * u).rb()).collect();
        Ok(self.act(y, &gate.shape))
    }

    fn strided_cols(&self, x: &Tensor, groups: usize, stride: usize, offset: usize, len: usize) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if groups == 0 || (groups - 1) * stride + offset + len > c {
            return Err(Error::backend("strided_cols: out of range"));
        }
        let xv = self.read(x)?;
        let mut y = Vec::with_capacity(n * groups * len);
        for r in 0..n {
            for g in 0..groups {
                let s = r * c + g * stride + offset;
                y.extend_from_slice(&xv[s..s + len]);
            }
        }
        Ok(self.act(y, &[n, groups * len]))
    }

    fn tile_cols(&self, x: &Tensor, times: usize) -> Result<Tensor> {
        let (n, c) = shape2(x);
        let xv = self.read(x)?;
        let mut y = Vec::with_capacity(n * c * times);
        for r in 0..n {
            for _ in 0..times {
                y.extend_from_slice(&xv[r * c..(r + 1) * c]);
            }
        }
        Ok(self.act(y, &[n, c * times]))
    }

    fn hc_mix(&self, x: &Tensor, w: &Tensor, streams: usize) -> Result<Tensor> {
        check_same_shape(x, w, "hc_mix")?;
        let (n, c) = shape2(x);
        let d = c / streams;
        let xv = self.read(x)?;
        let wv = self.read(w)?;
        let s_e = E::of(streams as f64);
        let mut y = vec![E::zero(); n * d];
        for r in 0..n {
            for i in 0..d {
                let mut acc = E::zero();
                for s in 0..streams {
                    let k = r * c + s * d + i;
                    acc = acc + (wv[k] * xv[k]).rb();
                }
                y[r * d + i] = (acc / s_e).rb();
            }
        }
        Ok(self.act(y, &[n, d]))
    }

    fn hc_inject(&self, hyper: &Tensor, h: &Tensor, iw: &Tensor) -> Result<Tensor> {
        let (n, c) = shape2(hyper);
        let d = h.cols();
        let s = iw.cols();
        if s * d != c || h.rows() != n || iw.rows() != n {
            return Err(Error::backend("hc_inject: shapes don't fit"));
        }
        let hy = self.read(hyper)?;
        let hv = self.read(h)?;
        let wv = self.read(iw)?;
        let mut y = vec![E::zero(); n * c];
        for r in 0..n {
            for st in 0..s {
                let wgt = wv[r * s + st];
                for i in 0..d {
                    let k = r * c + st * d + i;
                    y[k] = (hy[k] + (hv[r * d + i] * wgt).rb()).rb();
                }
            }
        }
        Ok(self.act(y, &[n, c]))
    }

    fn conv1d_causal(&self, x: &Tensor, w: &Tensor, state: &Tensor, dilation: usize, silu_on: bool) -> Result<Tensor> {
        let (n, c) = shape2(x);
        let (wc, kk) = shape2(w);
        let hist = (kk - 1) * dilation;
        if wc != c || state.cols() != c || state.rows() != hist {
            return Err(Error::backend("conv1d: shapes don't fit"));
        }
        let xv = self.read(x)?;
        let wv = self.read(w)?;
        let mut st = self.write(state)?;
        // u = state rows then x rows
        let mut u = Vec::with_capacity((hist + n) * c);
        u.extend_from_slice(&st);
        u.extend_from_slice(&xv);
        let mut y = vec![E::zero(); n * c];
        for t in 0..n {
            for ch in 0..c {
                let mut acc = E::zero();
                for j in 0..kk {
                    acc = acc + wv[ch * kk + j] * u[(t + j * dilation) * c + ch];
                }
                let v = acc.rb();
                y[t * c + ch] = if silu_on { silu(v).rb() } else { v };
            }
        }
        let total = hist + n;
        st.copy_from_slice(&u[(total - hist) * c..total * c]);
        Ok(self.act(y, &[n, c]))
    }

    fn deltanet_gates(&self, a: &Tensor, b: &Tensor, a_log: &Tensor, dt_bias: &Tensor) -> Result<(Tensor, Tensor)> {
        check_same_shape(a, b, "deltanet_gates")?;
        let (n, h) = shape2(a);
        let av = self.read(a)?;
        let bv = self.read(b)?;
        let al = self.read(a_log)?;
        let dt = self.read(dt_bias)?;
        let mut g = vec![E::zero(); n * h];
        let mut beta = vec![E::zero(); n * h];
        for r in 0..n {
            for i in 0..h {
                let x = av[r * h + i] + dt[i];
                let sp = if x.f64() > 20.0 { x } else { x.exp().ln_1p() };
                g[r * h + i] = -al[i].exp() * sp;
                beta[r * h + i] = sigmoid(bv[r * h + i]).rb();
            }
        }
        Ok((self.vals(g, DType::F32, &[n, h]), self.act(beta, &[n, h])))
    }

    fn delta_rule(&self, qkv: &Tensor, g: &Tensor, beta: &Tensor, state: &Tensor, hk: usize, hv: usize, dk: usize, dv: usize) -> Result<Tensor> {
        let (n, c) = shape2(qkv);
        if c != 2 * hk * dk + hv * dv || state.numel() != hv * dk * dv {
            return Err(Error::backend("delta_rule: shapes don't fit"));
        }
        let x = self.read(qkv)?;
        let gv = self.read(g)?;
        let bv = self.read(beta)?;
        let mut s = self.write(state)?;
        let ratio = hv / hk;
        let mut out = vec![E::zero(); n * hv * dv];
        let eps = E::of(1e-6);
        let scale = E::one() / E::of(dk as f64).sqrt();
        let mut q = vec![E::zero(); dk];
        let mut k = vec![E::zero(); dk];
        let mut m = vec![E::zero(); dv];
        for t in 0..n {
            let row = &x[t * c..(t + 1) * c];
            for h in 0..hv {
                let kh = h / ratio;
                let qs = &row[kh * dk..(kh + 1) * dk];
                let ks = &row[hk * dk + kh * dk..hk * dk + (kh + 1) * dk];
                let vs = &row[2 * hk * dk + h * dv..2 * hk * dk + (h + 1) * dv];
                let qn = E::one() / (dot(qs, qs) + eps).sqrt();
                let kn = E::one() / (dot(ks, ks) + eps).sqrt();
                for i in 0..dk {
                    q[i] = qs[i] * qn * scale;
                    k[i] = ks[i] * kn;
                }
                let decay = gv[t * hv + h].exp();
                let b = bv[t * hv + h];
                let sh = &mut s[h * dk * dv..(h + 1) * dk * dv];
                for v in sh.iter_mut() {
                    *v = *v * decay;
                }
                m.iter_mut().for_each(|v| *v = E::zero());
                for i in 0..dk {
                    let ki = k[i];
                    for j in 0..dv {
                        m[j] = m[j] + sh[i * dv + j] * ki;
                    }
                }
                for j in 0..dv {
                    m[j] = (vs[j] - m[j]) * b; // delta
                }
                for i in 0..dk {
                    let ki = k[i];
                    for j in 0..dv {
                        sh[i * dv + j] = sh[i * dv + j] + ki * m[j];
                    }
                }
                let o = &mut out[(t * hv + h) * dv..(t * hv + h + 1) * dv];
                for i in 0..dk {
                    let qi = q[i];
                    for j in 0..dv {
                        o[j] = o[j] + sh[i * dv + j] * qi;
                    }
                }
            }
        }
        for v in out.iter_mut() {
            *v = v.rb();
        }
        Ok(self.act(out, &[n, hv * dv]))
    }

    fn rope(&self, x: &Tensor, positions: &[u32], head_dim: usize, rot_dim: usize, inv_freq: &[f32]) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if positions.len() != n || c % head_dim != 0 || rot_dim > head_dim || inv_freq.len() * 2 != rot_dim {
            return Err(Error::backend("rope: shapes don't fit"));
        }
        let mut y = self.read(x)?;
        let half = rot_dim / 2;
        for (r, &p) in positions.iter().enumerate() {
            let (cs, sn): (Vec<E>, Vec<E>) = (0..half)
                .map(|j| {
                    if E::PRECISE {
                        // angle and cos/sin in float64, nothing rounded
                        let a = p as f64 * inv_freq[j] as f64;
                        (E::of(a.cos()), E::of(a.sin()))
                    } else {
                        let a = (p as f32 * inv_freq[j]) as f64;
                        (E::of32(a.cos() as f32).rb(), E::of32(a.sin() as f32).rb())
                    }
                })
                .unzip();
            for h in 0..c / head_dim {
                let base = r * c + h * head_dim;
                for j in 0..half {
                    let x1 = y[base + j];
                    let x2 = y[base + j + half];
                    y[base + j] = ((x1 * cs[j]).rb() + (-x2 * sn[j]).rb()).rb();
                    y[base + j + half] = ((x2 * cs[j]).rb() + (x1 * sn[j]).rb()).rb();
                }
            }
        }
        Ok(self.act(y, &[n, c]))
    }

    fn mean_rows(&self, x: &Tensor, group: usize) -> Result<Tensor> {
        let (n, c) = shape2(x);
        if group == 0 || n % group != 0 {
            return Err(Error::backend("mean_rows: rows not a multiple of the group"));
        }
        let xv = self.read(x)?;
        let g_e = E::of(group as f64);
        let mut y = vec![E::zero(); n / group * c];
        for r in 0..n / group {
            for i in 0..c {
                let mut acc = E::zero();
                for k in 0..group {
                    acc = acc + xv[(r * group + k) * c + i];
                }
                y[r * c + i] = (acc / g_e).rb();
            }
        }
        Ok(self.act(y, &[n / group, c]))
    }

    fn attention(
        &self,
        q: &Tensor,
        k_cache: &Tensor,
        v_cache: &Tensor,
        queries: &[AttnQuery],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        group_size: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || queries.len() != n || k_cache.cols() != kv_heads * head_dim {
            return Err(Error::backend("attention: shapes don't fit"));
        }
        let qv = self.read(q)?;
        let kv = self.read(k_cache)?;
        let vv = self.read(v_cache)?;
        let kc = kv_heads * head_dim;
        let ratio = heads / kv_heads;
        let scale = E::of32(scale);
        let rows: Vec<E> = self.par_map(n, n * heads * head_dim * queries.iter().map(|q| q.pos + 1).max().unwrap_or(1), |range| {
            let mut out = Vec::with_capacity(range.len() * qc);
            for i in range {
                let keys = selected_keys(&queries[i], group_size);
                for h in 0..heads {
                    let kh = h / ratio;
                    let qh = &qv[i * qc + h * head_dim..i * qc + (h + 1) * head_dim];
                    let scores: Vec<E> = keys.iter().map(|&p| dot(qh, &kv[p * kc + kh * head_dim..p * kc + (kh + 1) * head_dim]) * scale).collect();
                    let mx = scores.iter().cloned().fold(scores[0], |a, b| if b > a { b } else { a });
                    let ex: Vec<E> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let sum = ex.iter().fold(E::zero(), |a, &b| a + b);
                    let mut acc = vec![E::zero(); head_dim];
                    for (pi, &p) in keys.iter().enumerate() {
                        let vrow = &vv[p * kc + kh * head_dim..p * kc + (kh + 1) * head_dim];
                        for d in 0..head_dim {
                            acc[d] = acc[d] + ex[pi] * vrow[d];
                        }
                    }
                    out.extend(acc.into_iter().map(|a| (a / sum).rb()));
                }
            }
            out
        });
        Ok(self.act(rows, &[n, qc]))
    }

    fn index_scores(&self, q: &Tensor, keys: &Tensor, num_groups: usize, heads: usize, head_dim: usize) -> Result<Tensor> {
        let (n, qc) = shape2(q);
        if qc != heads * head_dim || keys.cols() != head_dim || num_groups > keys.rows() {
            return Err(Error::backend("index_scores: shapes don't fit"));
        }
        let qv = self.read(q)?;
        let kv = self.read(keys)?;
        let inv = E::one() / E::of(head_dim as f64).sqrt();
        let mut s = vec![E::zero(); n * num_groups];
        for i in 0..n {
            for g in 0..num_groups {
                let kr = &kv[g * head_dim..(g + 1) * head_dim];
                let mut acc = E::zero();
                for h in 0..heads {
                    let d = dot(&qv[i * qc + h * head_dim..i * qc + (h + 1) * head_dim], kr);
                    if d > E::zero() {
                        acc = acc + d;
                    }
                }
                s[i * num_groups + g] = acc * inv;
            }
        }
        Ok(self.vals(s, DType::F32, &[n, num_groups]))
    }

    fn moe_experts(&self, x: &Tensor, routes: &[Route], experts: &ExpertSet) -> Result<Tensor> {
        let (n, d) = shape2(x);
        let xv = self.read(x)?;
        // group routes by expert
        let mut by_expert: Vec<Vec<usize>> = vec![Vec::new(); experts.experts.len()];
        for (ri, r) in routes.iter().enumerate() {
            if r.token as usize >= n || r.expert as usize >= experts.experts.len() {
                return Err(Error::backend("moe: route out of range"));
            }
            by_expert[r.expert as usize].push(ri);
        }
        let active: Vec<usize> = (0..by_expert.len()).filter(|&e| !by_expert[e].is_empty()).collect();
        // one result row per route
        let mut route_rows: Vec<Vec<E>> = vec![Vec::new(); routes.len()];
        let threads = self.threads;
        let results: Vec<(usize, Vec<E>)> = {
            let per = |e: usize| -> Result<Vec<(usize, Vec<E>)>> {
                let rs = &by_expert[e];
                let xe: Vec<E> = rs.iter().flat_map(|&ri| xv[routes[ri].token as usize * d..(routes[ri].token as usize + 1) * d].iter().copied()).collect();
                let ex = &experts.experts[e];
                // single-threaded inside: experts run in parallel with each other
                let inner = CpuBackend::<E> { threads: 1, _e: std::marker::PhantomData };
                let g = inner.matmul(&xe, rs.len(), &ex.gate)?;
                let u = inner.matmul(&xe, rs.len(), &ex.up)?;
                let a: Vec<E> = g.iter().zip(&u).map(|(&g, &u)| (silu(g).rb() * u).rb()).collect();
                let y = inner.matmul(&a, rs.len(), &ex.down)?;
                Ok(rs.iter().enumerate().map(|(k, &ri)| (ri, y[k * d..(k + 1) * d].to_vec())).collect())
            };
            if threads <= 1 || active.len() < 2 {
                let mut all = Vec::new();
                for &e in &active {
                    all.extend(per(e)?);
                }
                all
            } else {
                let chunks = ranges(active.len(), threads);
                let parts: Vec<Result<Vec<(usize, Vec<E>)>>> = std::thread::scope(|s| {
                    let hs: Vec<_> = chunks
                        .iter()
                        .map(|r| {
                            let r = r.clone();
                            let active = &active;
                            let per = &per;
                            s.spawn(move || {
                                let mut all = Vec::new();
                                for &e in &active[r] {
                                    all.extend(per(e)?);
                                }
                                Ok(all)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().expect("expert thread panicked")).collect()
                });
                let mut all = Vec::new();
                for p in parts {
                    all.extend(p?);
                }
                all
            }
        };
        for (ri, row) in results {
            route_rows[ri] = row;
        }
        // combine: per token, sum over its routes in slot order
        let mut per_token: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (ri, r) in routes.iter().enumerate() {
            per_token[r.token as usize].push(ri);
        }
        let mut y = vec![E::zero(); n * d];
        for t in 0..n {
            let mut rs = per_token[t].clone();
            rs.sort_by_key(|&ri| routes[ri].slot);
            for i in 0..d {
                let mut acc = E::zero();
                for &ri in &rs {
                    acc = acc + (route_rows[ri][i] * E::of32(routes[ri].weight)).rb();
                }
                y[t * d + i] = acc.rb();
            }
        }
        Ok(self.act(y, &[n, d]))
    }

    fn ple_gate(&self, k: &Tensor, q: &Tensor, value: &Tensor, streams: usize) -> Result<Tensor> {
        check_same_shape(k, q, "ple_gate")?;
        let (n, c) = shape2(k);
        let d = value.cols();
        if d * streams != c || value.rows() != n {
            return Err(Error::backend("ple_gate: shapes don't fit"));
        }
        let kv = self.read(k)?;
        let qv = self.read(q)?;
        let vv = self.read(value)?;
        let sqrt_d = E::of((d as f64).sqrt());
        let floor = E::of(1e-6);
        let mut y = vec![E::zero(); n * c];
        for r in 0..n {
            for s in 0..streams {
                let base = r * c + s * d;
                let mut acc = E::zero();
                for i in 0..d {
                    acc = acc + (kv[base + i] * qv[base + i]).rb();
                }
                let dd = (acc.rb() / sqrt_d).rb();
                let mag = if dd.abs() > floor { dd.abs() } else { floor.rb() };
                let sign = if dd > E::zero() {
                    E::one()
                } else if dd < E::zero() {
                    -E::one()
                } else {
                    E::zero()
                };
                let a = mag.sqrt().rb() * sign;
                let sg = sigmoid(a).rb();
                for i in 0..d {
                    y[base + i] = (sg * vv[r * d + i]).rb();
                }
            }
        }
        Ok(self.act(y, &[n, c]))
    }
}

fn check_len(got: usize, want: usize) -> Result<()> {
    if got != want {
        return Err(Error::backend(format!("upload: {got} values for a shape of {want}")));
    }
    Ok(())
}
