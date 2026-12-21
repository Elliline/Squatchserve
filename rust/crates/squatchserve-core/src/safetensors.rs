//! Reading safetensors checkpoints.
//!
//! Files are memory-mapped, not read into RAM: a tensor is a view into the
//! file, and only the pages that are touched get loaded. That is what lets the
//! 20 GB n-gram table stay on disk (in the page cache) while only the rows a
//! prompt needs are read.
//!
//! The format: 8-byte little-endian header length, a JSON header naming each
//! tensor's dtype, shape and byte range, then the raw data. We check every
//! range against the file size and the dtype/shape before handing out a view.

use crate::error::{Error, Result};
use crate::json::{self, Value};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Largest header we accept (the biggest real ones are a few MB).
const MAX_HEADER: u64 = 100 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StDtype {
    BF16,
    F16,
    F32,
    F64,
    I64,
    I32,
    U32,
    U8,
    I8,
    F8E4M3,
    Bool,
}

impl StDtype {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "BF16" => StDtype::BF16,
            "F16" => StDtype::F16,
            "F32" => StDtype::F32,
            "F64" => StDtype::F64,
            "I64" => StDtype::I64,
            "I32" => StDtype::I32,
            "U32" => StDtype::U32,
            "U8" => StDtype::U8,
            "I8" => StDtype::I8,
            "F8_E4M3" => StDtype::F8E4M3,
            "BOOL" => StDtype::Bool,
            _ => return None,
        })
    }
    pub fn size(self) -> usize {
        match self {
            StDtype::BF16 | StDtype::F16 => 2,
            StDtype::F32 | StDtype::I32 | StDtype::U32 => 4,
            StDtype::F64 | StDtype::I64 => 8,
            StDtype::U8 | StDtype::I8 | StDtype::F8E4M3 | StDtype::Bool => 1,
        }
    }
}

/// One mapped file.
pub struct MappedFile {
    pub path: PathBuf,
    pub map: Mmap,
}

/// Where one tensor lives.
#[derive(Debug, Clone)]
struct Entry {
    file: usize,
    dtype: StDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A read-only view of one tensor's bytes inside a mapped file.
#[derive(Clone)]
pub struct TensorView {
    pub name: String,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    file: Arc<MappedFile>,
    start: usize,
    end: usize,
}

impl TensorView {
    pub fn bytes(&self) -> &[u8] {
        &self.file.map[self.start..self.end]
    }
    /// Ask the OS to start reading `len` bytes at `off` into the page cache
    /// (MADV_WILLNEED: returns at once, the read happens in the background).
    /// A hint only: errors are ignored.
    pub fn will_need(&self, off: usize, len: usize) {
        let len = len.min((self.end - self.start).saturating_sub(off));
        if len > 0 {
            let _ = self.file.map.advise_range(memmap2::Advice::WillNeed, self.start + off, len);
        }
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// The mapped file and byte range (backends that can read straight from
    /// the mapping, like the CPU one, keep these instead of copying).
    pub fn mapping(&self) -> (Arc<MappedFile>, usize, usize) {
        (self.file.clone(), self.start, self.end)
    }
    /// The `i`-th slice along the first dimension (e.g. one expert of a
    /// stacked `[experts, out, in]` tensor), as a view of the same bytes.
    pub fn index0(&self, i: usize) -> Result<TensorView> {
        let mut v = self.rows(i, i + 1)?;
        v.shape.remove(0);
        v.name = format!("{}[{i}]", self.name);
        Ok(v)
    }

    /// Rows `a..b` along the first dimension, as a view of the same bytes.
    pub fn rows(&self, a: usize, b: usize) -> Result<TensorView> {
        let first = *self.shape.first().ok_or_else(|| Error::model(format!("tensor {} has no rows", self.name)))?;
        if a > b || b > first {
            return Err(Error::model(format!("rows {a}..{b} outside tensor {} with {first} rows", self.name)));
        }
        let row_bytes = (self.end - self.start) / first.max(1);
        let mut shape = self.shape.clone();
        shape[0] = b - a;
        Ok(TensorView {
            name: format!("{}[{a}..{b}]", self.name),
            dtype: self.dtype,
            shape,
            file: self.file.clone(),
            start: self.start + a * row_bytes,
            end: self.start + b * row_bytes,
        })
    }

    /// Copy out as u16 (bf16/f16 bits).
    pub fn to_u16(&self) -> Vec<u16> {
        self.bytes().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            StDtype::F32 => self.bytes().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            StDtype::BF16 => self.to_u16().into_iter().map(crate::numerics::bf16_to_f32).collect(),
            other => return Err(Error::model(format!("tensor {} is {:?}, expected a float type", self.name, other))),
        })
    }
    pub fn to_i64(&self) -> Result<Vec<i64>> {
        if self.dtype != StDtype::I64 {
            return Err(Error::model(format!("tensor {} is {:?}, expected I64", self.name, self.dtype)));
        }
        Ok(self.bytes().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// All tensors of a checkpoint (one or many safetensors files, or a GGUF
/// presented under the official names: `crate::gguf_qwen4`).
pub struct Checkpoint {
    files: Vec<Arc<MappedFile>>,
    entries: HashMap<String, Entry>,
    /// GGUF-quantized matrices (U8 `[out, row bytes]` entries): their type
    /// and input size.
    gguf: HashMap<String, (crate::gguf::GgmlType, usize)>,
}

impl MappedFile {
    /// Bytes made at load (a GGUF tensor rearranged or converted), held in
    /// an anonymous mapping so views work as on a file.
    pub fn owned(label: &str, bytes: &[u8]) -> Result<Arc<MappedFile>> {
        let mut m = memmap2::MmapMut::map_anon(bytes.len().max(1)).map_err(|e| Error::io(format!("{label}: {e}")))?;
        m[..bytes.len()].copy_from_slice(bytes);
        let map = m.make_read_only().map_err(|e| Error::io(format!("{label}: {e}")))?;
        Ok(Arc::new(MappedFile { path: PathBuf::from(label), map }))
    }
}

/// Builds a `Checkpoint` from byte ranges of mapped files (a GGUF's).
#[derive(Default)]
pub struct CheckpointBuilder {
    files: Vec<Arc<MappedFile>>,
    entries: HashMap<String, Entry>,
    gguf: HashMap<String, (crate::gguf::GgmlType, usize)>,
}

impl CheckpointBuilder {
    pub fn add_file(&mut self, f: Arc<MappedFile>) -> usize {
        self.files.push(f);
        self.files.len() - 1
    }
    /// A tensor at bytes `start..end` of file `file`; the length must match
    /// the dtype and shape.
    pub fn view(&mut self, name: &str, file: usize, dtype: StDtype, shape: &[usize], start: usize, end: usize) -> Result<()> {
        let f = self.files.get(file).ok_or_else(|| Error::model(format!("{name}: no such file")))?;
        let numel = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).ok_or_else(|| Error::model(format!("{name}: shape too big")))?;
        if start > end || end > f.map.len() || numel.checked_mul(dtype.size()) != Some(end - start) {
            return Err(Error::model(format!("{name}: bytes {start}..{end} don't fit {dtype:?} {shape:?}")));
        }
        if self.entries.insert(name.to_string(), Entry { file, dtype, shape: shape.to_vec(), start, end }).is_some() {
            return Err(Error::model(format!("{name} added twice")));
        }
        Ok(())
    }
    /// A tensor made at load.
    pub fn owned(&mut self, name: &str, dtype: StDtype, shape: &[usize], bytes: &[u8]) -> Result<()> {
        let f = self.add_file(MappedFile::owned(name, bytes)?);
        self.view(name, f, dtype, shape, 0, bytes.len())
    }
    /// A GGUF-quantized matrix `[out, inp]` of type `ty` at `start..` of
    /// `file` (`out` rows of whole blocks).
    pub fn quant(&mut self, name: &str, file: usize, ty: crate::gguf::GgmlType, out: usize, inp: usize, start: usize) -> Result<()> {
        let row = ty.row_bytes(inp as u64).ok_or_else(|| Error::model(format!("{name}: {inp} inputs are not whole {} blocks", ty.name())))? as usize;
        let end = row.checked_mul(out).and_then(|b| b.checked_add(start)).ok_or_else(|| Error::model(format!("{name}: too big")))?;
        self.view(name, file, StDtype::U8, &[out, row], start, end)?;
        self.gguf.insert(name.to_string(), (ty, inp));
        Ok(())
    }
    /// `quant` for bytes made at load.
    pub fn quant_owned(&mut self, name: &str, ty: crate::gguf::GgmlType, out: usize, inp: usize, bytes: &[u8]) -> Result<()> {
        let f = self.add_file(MappedFile::owned(name, bytes)?);
        self.quant(name, f, ty, out, inp, 0)
    }
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    pub fn build(self) -> Checkpoint {
        Checkpoint { files: self.files, entries: self.entries, gguf: self.gguf }
    }
}

impl Checkpoint {
    /// Open every `*.safetensors` file in a model folder.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| Error::io(format!("can't read model folder {}: {e}", dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::not_found(format!("no .safetensors files in {}", dir.display())));
        }
        let mut ck = Checkpoint { files: Vec::new(), entries: HashMap::new(), gguf: HashMap::new() };
        for p in paths {
            ck.add_file(&p)?;
        }
        Ok(ck)
    }

    fn add_file(&mut self, path: &Path) -> Result<()> {
        let f = File::open(path).map_err(|e| Error::io(format!("can't open {}: {e}", path.display())))?;
        // SAFETY: the file is opened read-only and mapped read-only. If another
        // process truncated it while mapped, reads could fault; model files are
        // not changed while SquatchServe runs (pulls write to new folders).
        let map = unsafe { Mmap::map(&f) }.map_err(|e| Error::io(format!("can't map {}: {e}", path.display())))?;
        let len = map.len() as u64;
        if len < 8 {
            return Err(Error::model(format!("{} is too short to be safetensors", path.display())));
        }
        let hlen = u64::from_le_bytes(map[..8].try_into().unwrap());
        if hlen > MAX_HEADER || 8 + hlen > len {
            return Err(Error::model(format!("{} has a bad header length", path.display())));
        }
        let header = std::str::from_utf8(&map[8..8 + hlen as usize])
            .map_err(|_| Error::model(format!("{}: header is not UTF-8", path.display())))?;
        let header = json::parse(header).map_err(|e| Error::model(format!("{}: {e}", path.display())))?;
        let data_start = 8 + hlen as usize;
        let data_len = map.len() - data_start;
        let file_idx = self.files.len();
        let items = header.as_object().ok_or_else(|| Error::model(format!("{}: header is not an object", path.display())))?;
        for (name, info) in items {
            if name == "__metadata__" {
                continue;
            }
            let bad = |m: &str| Error::model(format!("{}: tensor {name}: {m}", path.display()));
            let dtype = info.get("dtype").and_then(Value::as_str).and_then(StDtype::parse).ok_or_else(|| bad("unknown dtype"))?;
            let shape: Vec<usize> = info
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| bad("no shape"))?
                .iter()
                .map(|d| d.as_i64().filter(|d| *d >= 0).map(|d| d as usize).ok_or_else(|| bad("bad shape")))
                .collect::<Result<_>>()?;
            let offs = info.get("data_offsets").and_then(Value::as_array).ok_or_else(|| bad("no data_offsets"))?;
            if offs.len() != 2 {
                return Err(bad("bad data_offsets"));
            }
            let (a, b) = (
                offs[0].as_i64().ok_or_else(|| bad("bad offset"))?,
                offs[1].as_i64().ok_or_else(|| bad("bad offset"))?,
            );
            if a < 0 || b < a || b as usize > data_len {
                return Err(bad("data range outside the file"));
            }
            let numel = shape.iter().try_fold(1usize, |acc, d| acc.checked_mul(*d)).ok_or_else(|| bad("shape too big"))?;
            if numel.checked_mul(dtype.size()) != Some((b - a) as usize) {
                return Err(bad("byte length doesn't match dtype and shape"));
            }
            if self.entries.contains_key(name) {
                return Err(bad("appears in more than one file"));
            }
            self.entries.insert(
                name.clone(),
                Entry { file: file_idx, dtype, shape, start: data_start + a as usize, end: data_start + b as usize },
            );
        }
        self.files.push(Arc::new(MappedFile { path: path.to_path_buf(), map }));
        Ok(())
    }

    /// A GGUF-quantized matrix's type and input size (its entry holds the
    /// raw blocks as U8 `[out, row bytes]`).
    pub fn gguf_type(&self, name: &str) -> Option<(crate::gguf::GgmlType, usize)> {
        self.gguf.get(name).copied()
    }

    /// Whether this checkpoint was made from a GGUF.
    pub fn is_gguf(&self) -> bool {
        !self.gguf.is_empty()
    }

    /// The mapped files, in name order.
    pub fn files(&self) -> &[Arc<MappedFile>] {
        &self.files
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.entries.keys()
    }

    /// The bytes of the tensors whose names pass `keep`.
    pub fn bytes_where(&self, keep: impl Fn(&str) -> bool) -> u64 {
        self.entries.iter().filter(|(n, _)| keep(n)).map(|(_, e)| (e.end - e.start) as u64).sum()
    }

    pub fn get(&self, name: &str) -> Result<TensorView> {
        let e = self.entries.get(name).ok_or_else(|| Error::model(format!("the checkpoint has no tensor {name}")))?;
        Ok(TensorView {
            name: name.to_string(),
            dtype: e.dtype,
            shape: e.shape.clone(),
            file: self.files[e.file].clone(),
            start: e.start,
            end: e.end,
        })
    }

    /// Like `get`, also checking dtype and shape.
    pub fn get_checked(&self, name: &str, dtype: StDtype, shape: &[usize]) -> Result<TensorView> {
        let v = self.get(name)?;
        if v.dtype != dtype || v.shape != shape {
            return Err(Error::model(format!(
                "tensor {name} is {:?} {:?}, expected {:?} {:?}",
                v.dtype, v.shape, dtype, shape
            )));
        }
        Ok(v)
    }
}
