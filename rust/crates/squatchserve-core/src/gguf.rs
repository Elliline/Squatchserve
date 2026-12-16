//! GGUF files: the header (metadata and the tensor table) and where each
//! tensor's bytes are. Written from the published format description (the
//! GGUF specification, `docs/gguf.md` of the ggml project) and the quant
//! block sizes listed there and on the Hugging Face GGUF documentation page.
//!
//! Layout (little-endian): magic "GGUF", version u32 (3), tensor count u64,
//! metadata count u64, the metadata (key string, value type u32, value),
//! the tensor infos (name string, dimension count u32, dimensions u64
//! (fastest-varying first), type u32, offset u64 from the start of the
//! data), padding to `general.alignment` (default 32), then the data.
//! Strings are a u64 length and UTF-8 bytes.
//!
//! A GGUF holds no code, so the danger in an untrusted one is a header that
//! makes a reader go wrong. Everything here is bounded: every length and
//! count is checked against what is left of the file before anything is
//! allocated, string and array sizes have caps, the dimension product and
//! byte sizes are overflow-checked, every tensor must lie inside the file,
//! aligned, with no two overlapping.

use crate::error::{Error, Result};
use std::collections::BTreeMap;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// The ggml tensor types (the spec's `ggml_type`), with their block shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<GgmlType> {
        use GgmlType::*;
        Some(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            3 => Q4_1,
            6 => Q5_0,
            7 => Q5_1,
            8 => Q8_0,
            9 => Q8_1,
            10 => Q2K,
            11 => Q3K,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            15 => Q8K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            19 => Iq1S,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            24 => I8,
            25 => I16,
            26 => I32,
            27 => I64,
            28 => F64,
            29 => Iq1M,
            30 => Bf16,
            34 => Tq1_0,
            35 => Tq2_0,
            39 => Mxfp4,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        use GgmlType::*;
        match self {
            F32 => "F32",
            F16 => "F16",
            Q4_0 => "Q4_0",
            Q4_1 => "Q4_1",
            Q5_0 => "Q5_0",
            Q5_1 => "Q5_1",
            Q8_0 => "Q8_0",
            Q8_1 => "Q8_1",
            Q2K => "Q2_K",
            Q3K => "Q3_K",
            Q4K => "Q4_K",
            Q5K => "Q5_K",
            Q6K => "Q6_K",
            Q8K => "Q8_K",
            Iq2Xxs => "IQ2_XXS",
            Iq2Xs => "IQ2_XS",
            Iq3Xxs => "IQ3_XXS",
            Iq1S => "IQ1_S",
            Iq4Nl => "IQ4_NL",
            Iq3S => "IQ3_S",
            Iq2S => "IQ2_S",
            Iq4Xs => "IQ4_XS",
            I8 => "I8",
            I16 => "I16",
            I32 => "I32",
            I64 => "I64",
            F64 => "F64",
            Iq1M => "IQ1_M",
            Bf16 => "BF16",
            Tq1_0 => "TQ1_0",
            Tq2_0 => "TQ2_0",
            Mxfp4 => "MXFP4",
        }
    }

    /// (values per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        use GgmlType::*;
        match self {
            F32 | I32 => (1, 4),
            F16 | Bf16 | I16 => (1, 2),
            I8 => (1, 1),
            I64 | F64 => (1, 8),
            Q4_0 => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_1 => (32, 36),
            Iq4Nl => (32, 18),
            Mxfp4 => (32, 17),
            Q2K => (256, 84),
            Q3K => (256, 110),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Q8K => (256, 292),
            Iq2Xxs => (256, 66),
            Iq2Xs => (256, 74),
            Iq3Xxs => (256, 98),
            Iq1S => (256, 50),
            Iq3S => (256, 110),
            Iq2S => (256, 82),
            Iq4Xs => (256, 136),
            Iq1M => (256, 56),
            Tq1_0 => (256, 54),
            Tq2_0 => (256, 66),
        }
    }

    /// Bytes of `n` values along the fastest dimension (None: `n` is not a
    /// whole number of blocks, or it overflows).
    pub fn row_bytes(self, n: u64) -> Option<u64> {
        let (b, s) = self.block();
        if !n.is_multiple_of(b as u64) {
            return None;
        }
        (n / b as u64).checked_mul(s as u64)
    }
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) => u64::try_from(v).ok(),
            MetaValue::I16(v) => u64::try_from(v).ok(),
            MetaValue::I32(v) => u64::try_from(v).ok(),
            MetaValue::I64(v) => u64::try_from(v).ok(),
            MetaValue::Bool(v) => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64),
            MetaValue::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64).or(match *self {
                MetaValue::I8(v) => Some(v as f64),
                MetaValue::I16(v) => Some(v as f64),
                MetaValue::I32(v) => Some(v as f64),
                MetaValue::I64(v) => Some(v as f64),
                _ => None,
            }),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }
    /// A short description (arrays abridged).
    pub fn brief(&self) -> String {
        match self {
            MetaValue::Str(s) if s.chars().count() > 80 => format!("{:?}… ({} bytes)", s.chars().take(60).collect::<String>(), s.len()),
            MetaValue::Str(s) => format!("{s:?}"),
            MetaValue::Array(a) if a.len() > 8 => {
                format!("[{} items: {}, …]", a.len(), a.iter().take(4).map(|v| v.brief()).collect::<Vec<_>>().join(", "))
            }
            MetaValue::Array(a) => format!("[{}]", a.iter().map(|v| v.brief()).collect::<Vec<_>>().join(", ")),
            v => format!("{v:?}"),
        }
    }
}

/// One tensor of the table.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions, fastest-varying first (GGUF order: a `[out, in]` matrix
    /// is `[in, out]` here).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Absolute byte offset of the data in the file.
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }
}

/// A GGUF file's header.
#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub meta: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_start: u64,
    pub file_len: u64,
    /// The file as opened and checked (a regular file); `GgufModel` maps
    /// this handle, never the path again.
    pub handle: Option<std::sync::Arc<std::fs::File>>,
}

/// Caps on what a header may ask for (generous for real files: the
/// tokenizer has ~250k strings, a chat template is tens of kB).
const MAX_STRING: u64 = 64 << 20;
const MAX_ARRAY: u64 = 1 << 26;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_META: u64 = 1 << 20;
const MAX_DIMS: u32 = 4;
/// Budgets for the whole header, so memory stays bounded whatever the file
/// size (a decoded item takes ~32 bytes however small it was in the file):
/// metadata items in all arrays together (a 250k-token vocabulary with its
/// merges and types is under 1M), and string bytes in all.
const MAX_ITEMS_TOTAL: u64 = 1 << 23;
const MAX_STRING_TOTAL: u64 = 512 << 20;
/// Values one `GgufModel::f32` call may decode (4 GB of float32).
const MAX_DECODE: u64 = 1 << 30;

/// Err unless `n` values are within what one decode may produce
/// (MAX_DECODE): for every caller that allocates a decode buffer.
pub fn check_decode(name: &str, n: u64) -> Result<()> {
    if n > MAX_DECODE {
        return Err(Error::model(format!("{name}: {n} values is more than this reader decodes")));
    }
    Ok(())
}

struct Reader<R: Read> {
    r: R,
    pos: u64,
    len: u64,
    /// array items and string bytes decoded so far (see MAX_*_TOTAL)
    items: u64,
    str_bytes: u64,
}

impl<R: Read> Reader<R> {
    fn left(&self) -> u64 {
        self.len - self.pos
    }
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>> {
        if n > self.left() {
            return Err(Error::invalid(format!("GGUF header runs past the end of the file (wants {n} bytes at {})", self.pos)));
        }
        let mut b = vec![0u8; n as usize];
        self.r.read_exact(&mut b).map_err(|e| Error::io(format!("GGUF read: {e}")))?;
        self.pos += n;
        Ok(b)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let b = self.bytes(N as u64)?;
        Ok(b.try_into().expect("length"))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STRING || self.str_bytes + n > MAX_STRING_TOTAL {
            return Err(Error::invalid(format!("GGUF string of {n} bytes (or too many string bytes in all)")));
        }
        self.str_bytes += n;
        String::from_utf8(self.bytes(n)?).map_err(|_| Error::invalid("GGUF string is not UTF-8"))
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U8(self.arr::<1>()?[0]),
            1 => MetaValue::I8(self.arr::<1>()?[0] as i8),
            2 => MetaValue::U16(u16::from_le_bytes(self.arr()?)),
            3 => MetaValue::I16(i16::from_le_bytes(self.arr()?)),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(i32::from_le_bytes(self.arr()?)),
            6 => MetaValue::F32(f32::from_le_bytes(self.arr()?)),
            7 => match self.arr::<1>()?[0] {
                0 => MetaValue::Bool(false),
                1 => MetaValue::Bool(true),
                b => return Err(Error::invalid(format!("GGUF bool of value {b}"))),
            },
            8 => MetaValue::Str(self.string()?),
            9 => {
                if depth >= 2 {
                    return Err(Error::invalid("GGUF arrays nested too deeply"));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // every element takes at least one byte
                if n > MAX_ARRAY || n > self.left() || self.items + n > MAX_ITEMS_TOTAL {
                    return Err(Error::invalid(format!("GGUF array of {n} items (or too many items in all)")));
                }
                self.items += n;
                let mut v = Vec::with_capacity(n.min(1 << 16) as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                MetaValue::Array(v)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(i64::from_le_bytes(self.arr()?)),
            12 => MetaValue::F64(f64::from_le_bytes(self.arr()?)),
            t => return Err(Error::invalid(format!("GGUF metadata type {t}"))),
        })
    }
}

/// What the headers read so far have used of MAX_ITEMS_TOTAL and
/// MAX_STRING_TOTAL (shared by all parts of a split model).
#[derive(Default)]
pub struct Budget {
    items: u64,
    str_bytes: u64,
    tensors: u64,
}

/// Opened without blocking, so a pipe or device in place of a part can't
/// hang the open (it is then refused as not a regular file).
/// (The value where it is known: Linux on x86-64, ARM64 and RISC-V, and
/// macOS; elsewhere none, and the regular-file check still refuses a pipe
/// once it is open.)
#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")))]
const O_NONBLOCK: i32 = 0o4000;
#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x0004;
#[cfg(not(any(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")), target_os = "macos")))]
const O_NONBLOCK: i32 = 0;

impl GgufFile {
    /// Read and check the header of one GGUF file.
    pub fn open(path: &Path) -> Result<GgufFile> {
        Self::open_in(path, &mut Budget::default())
    }

    /// `open`, counting its metadata against `budget`.
    pub fn open_in(path: &Path, budget: &mut Budget) -> Result<GgufFile> {
        // a regular file (or a link to one), checked on the open handle:
        // a pipe or device would block or never end
        let io = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
        #[cfg(unix)]
        let f = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new().read(true).custom_flags(O_NONBLOCK).open(path).map_err(io)?
        };
        #[cfg(not(unix))]
        let f = std::fs::File::open(path).map_err(io)?;
        let md = f.metadata().map_err(io)?;
        if !md.is_file() {
            return Err(Error::invalid(format!("{} is not a regular file", path.display())));
        }
        let len = md.len();
        let mut r = Reader { r: BufReader::with_capacity(1 << 20, f.try_clone().map_err(io)?), pos: 0, len, items: budget.items, str_bytes: budget.str_bytes };
        let g = Self::read_header(path, &mut r);
        budget.items = r.items;
        budget.str_bytes = r.str_bytes;
        let mut g = g?;
        // tensors of all parts together (a real model has a few thousand)
        budget.tensors += g.tensors.len() as u64;
        if budget.tensors > MAX_TENSORS {
            return Err(Error::invalid(format!("{}: more than {MAX_TENSORS} tensors in all parts", path.display())));
        }
        g.handle = Some(std::sync::Arc::new(f));
        Ok(g)
    }

    fn read_header(path: &Path, r: &mut Reader<BufReader<std::fs::File>>) -> Result<GgufFile> {
        let len = r.len;
        let what = |e: Error| Error::invalid(format!("{}: {}", path.display(), e.message));
        if &r.arr::<4>().map_err(what)? != b"GGUF" {
            return Err(Error::invalid(format!("{} is not a GGUF file", path.display())));
        }
        let version = r.u32().map_err(what)?;
        if version != 3 {
            return Err(Error::invalid(format!("{}: GGUF version {version} (only 3 is read)", path.display())));
        }
        let n_tensors = r.u64().map_err(what)?;
        let n_meta = r.u64().map_err(what)?;
        if n_tensors > MAX_TENSORS || n_meta > MAX_META {
            return Err(Error::invalid(format!("{}: {n_tensors} tensors, {n_meta} metadata entries", path.display())));
        }
        let mut meta = BTreeMap::new();
        for _ in 0..n_meta {
            let k = r.string().map_err(what)?;
            let t = r.u32().map_err(what)?;
            let v = r.value(t, 0).map_err(what)?;
            if meta.insert(k.clone(), v).is_some() {
                return Err(Error::invalid(format!("{}: metadata key {k:?} twice", path.display())));
            }
        }
        let alignment = match meta.get("general.alignment") {
            None => 32,
            Some(v) => v.as_u64().filter(|a| a.is_power_of_two() && *a <= (1 << 20)).ok_or_else(|| Error::invalid(format!("{}: bad general.alignment", path.display())))?,
        };
        let mut raw = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string().map_err(what)?;
            let nd = r.u32().map_err(what)?;
            if nd == 0 || nd > MAX_DIMS {
                return Err(Error::invalid(format!("{}: tensor {name:?} has {nd} dimensions", path.display())));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(r.u64().map_err(what)?);
            }
            let tid = r.u32().map_err(what)?;
            let ty = GgmlType::from_id(tid).ok_or_else(|| Error::invalid(format!("{}: tensor {name:?} has unknown type {tid}", path.display())))?;
            let off = r.u64().map_err(what)?;
            raw.push((name, dims, ty, off));
        }
        let data_start = r.pos.div_ceil(alignment).checked_mul(alignment).filter(|&d| d <= len).ok_or_else(|| Error::invalid(format!("{}: no data section", path.display())))?;
        let mut tensors = Vec::with_capacity(raw.len());
        let mut names = std::collections::BTreeSet::new();
        for (name, dims, ty, off) in raw {
            let bad = |why: &str| Error::invalid(format!("{}: tensor {name:?}: {why}", path.display()));
            if !names.insert(name.clone()) {
                return Err(bad("named twice"));
            }
            if dims.contains(&0) {
                return Err(bad("a zero dimension"));
            }
            let mut rest: u64 = 1;
            for &d in &dims[1..] {
                rest = rest.checked_mul(d).ok_or_else(|| bad("size overflows"))?;
            }
            let row = ty.row_bytes(dims[0]).ok_or_else(|| bad("rows are not whole blocks"))?;
            let nbytes = row.checked_mul(rest).ok_or_else(|| bad("size overflows"))?;
            if !off.is_multiple_of(alignment) {
                return Err(bad("offset not aligned"));
            }
            let offset = data_start.checked_add(off).ok_or_else(|| bad("offset overflows"))?;
            if offset.checked_add(nbytes).is_none_or(|end| end > len) {
                return Err(bad("data runs past the end of the file"));
            }
            tensors.push(TensorInfo { name, dims, ty, offset, nbytes });
        }
        let mut by_off: Vec<&TensorInfo> = tensors.iter().collect();
        by_off.sort_by_key(|t| t.offset);
        for w in by_off.windows(2) {
            if w[0].offset + w[0].nbytes > w[1].offset {
                return Err(Error::invalid(format!("{}: tensors {:?} and {:?} overlap", path.display(), w[0].name, w[1].name)));
            }
        }
        Ok(GgufFile { path: path.to_path_buf(), version, meta, tensors, alignment, data_start, file_len: len, handle: None })
    }

    /// The other parts of a split file (`…-00001-of-00003.gguf`), in order,
    /// this one first; one part alone when not split. Each part is opened
    /// and checked; `split.count` / `split.no` must agree.
    pub fn open_split(first: &Path) -> Result<Vec<GgufFile>> {
        let mut budget = Budget::default();
        let f = GgufFile::open_in(first, &mut budget)?;
        let count = f.meta.get("split.count").and_then(MetaValue::as_u64).unwrap_or(1);
        if count <= 1 {
            return Ok(vec![f]);
        }
        if count > 256 {
            return Err(Error::invalid(format!("{}: split.count {count}", first.display())));
        }
        let name = first.file_name().and_then(|n| n.to_str()).ok_or_else(|| Error::invalid("file name is not UTF-8"))?;
        let tail = format!("-00001-of-{count:05}.gguf");
        let stem = name.strip_suffix(&tail).ok_or_else(|| Error::invalid(format!("{name}: a split file must end in {tail}")))?;
        if f.meta.get("split.no").and_then(MetaValue::as_u64).unwrap_or(0) != 0 {
            return Err(Error::invalid(format!("{}: split.no is not 0", first.display())));
        }
        let mut parts = vec![f];
        // (part 0's split.no was checked above)
        for i in 2..=count {
            let p = first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"));
            let g = GgufFile::open_in(&p, &mut budget)?;
            if g.meta.get("split.count").and_then(MetaValue::as_u64) != Some(count) {
                return Err(Error::invalid(format!("{}: split.count is not {count}", p.display())));
            }
            if g.meta.get("split.no").and_then(MetaValue::as_u64) != Some(i - 1) {
                return Err(Error::invalid(format!("{}: split.no is not {}", p.display(), i - 1)));
            }
            parts.push(g);
        }
        let mut seen = std::collections::BTreeSet::new();
        for p in &parts {
            for t in &p.tensors {
                if !seen.insert(t.name.as_str()) {
                    return Err(Error::invalid(format!("tensor {:?} is in two parts", t.name)));
                }
            }
        }
        if let Some(n) = parts[0].meta.get("split.tensors.count").and_then(MetaValue::as_u64)
            && n != seen.len() as u64
        {
            return Err(Error::invalid(format!("split.tensors.count says {n}, the parts hold {}", seen.len())));
        }
        Ok(parts)
    }
}

/// All parts of a (possibly split) GGUF model, memory-mapped, with every
/// tensor findable by name.
pub struct GgufModel {
    pub parts: Vec<GgufFile>,
    pub files: Vec<std::sync::Arc<crate::safetensors::MappedFile>>,
    index: std::collections::HashMap<String, (usize, usize)>,
}

impl GgufModel {
    pub fn open(first: &Path) -> Result<GgufModel> {
        let parts = GgufFile::open_split(first)?;
        let mut files = Vec::new();
        let mut index = std::collections::HashMap::new();
        for (pi, p) in parts.iter().enumerate() {
            let f = p.handle.as_ref().ok_or_else(|| Error::io(format!("{}: not open", p.path.display())))?;
            // SAFETY: read-only mapping of a model file that is not written while loaded
            let map = unsafe { memmap2::Mmap::map(&**f) }.map_err(|e| Error::io(format!("{}: {e}", p.path.display())))?;
            if map.len() as u64 != p.file_len {
                return Err(Error::io(format!("{} changed size while opening", p.path.display())));
            }
            files.push(std::sync::Arc::new(crate::safetensors::MappedFile { path: p.path.clone(), map }));
            for (ti, t) in p.tensors.iter().enumerate() {
                index.insert(t.name.clone(), (pi, ti));
            }
        }
        Ok(GgufModel { parts, files, index })
    }
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&(p, t)| &self.parts[p].tensors[t])
    }
    /// The part a tensor is in, and its info.
    pub fn locate(&self, name: &str) -> Option<(usize, &TensorInfo)> {
        self.index.get(name).map(|&(p, t)| (p, &self.parts[p].tensors[t]))
    }
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let (p, t) = self.locate(name)?;
        Some(&self.files[p].map[t.offset as usize..(t.offset + t.nbytes) as usize])
    }
    /// A tensor dequantized to float32, with its dimensions slowest first
    /// (`[out, in]` for a matrix).
    pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let t = self.info(name).ok_or_else(|| Error::model(format!("the GGUF has no tensor {name}")))?;
        // the largest tensor decoded here is the embedding (508M values)
        if t.numel() > MAX_DECODE {
            return Err(Error::model(format!("{name}: {} values is more than this reader decodes", t.numel())));
        }
        let mut out = vec![0f32; t.numel() as usize];
        dequantize(t.ty, self.bytes(name).expect("indexed"), &mut out)?;
        let mut shape: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
        shape.reverse();
        Ok((shape, out))
    }
    pub fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.parts[0].meta.get(key)
    }
    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }
}

/// The 16 levels of the IQ4 types (IQ4_NL, IQ4_XS), scaled by the block's
/// scale.
pub const IQ4_LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

fn f16(b: &[u8], at: usize) -> f32 {
    crate::numerics::f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

/// The 6-bit scale and min of sub-block `j` (0..8) of a Q4_K / Q5_K block
/// (12 bytes: the low 6 bits of the first 4 scales and mins, then their top
/// 2 bits spread over the bytes of the last 4).
pub fn k_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
    }
}

/// Dequantize whole blocks of `ty` into float32: `out.len()` values (a
/// multiple of the block size) from `bytes`. The value of each weight is
/// computed in float32 exactly as written here, which is what every backend
/// computes too (the GPU kernels use the same formulas).
pub fn dequantize(ty: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let (bn, bs) = ty.block();
    if !out.len().is_multiple_of(bn) || bytes.len() != out.len() / bn * bs {
        return Err(Error::invalid(format!("{}: {} bytes for {} values", ty.name(), bytes.len(), out.len())));
    }
    for (blk, y) in bytes.chunks_exact(bs).zip(out.chunks_exact_mut(bn)) {
        match ty {
            GgmlType::F32 => y[0] = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]),
            GgmlType::F16 => y[0] = f16(blk, 0),
            GgmlType::Bf16 => y[0] = crate::numerics::bf16_to_f32(u16::from_le_bytes([blk[0], blk[1]])),
            GgmlType::Q8_0 => {
                let d = f16(blk, 0);
                for i in 0..32 {
                    y[i] = d * (blk[2 + i] as i8) as f32;
                }
            }
            GgmlType::Iq4Nl => {
                let d = f16(blk, 0);
                for j in 0..16 {
                    let q = blk[2 + j];
                    y[j] = d * IQ4_LEVELS[(q & 15) as usize] as f32;
                    y[j + 16] = d * IQ4_LEVELS[(q >> 4) as usize] as f32;
                }
            }
            GgmlType::Iq4Xs => {
                let d = f16(blk, 0);
                let sh = u16::from_le_bytes([blk[2], blk[3]]);
                for ib in 0..8 {
                    let lo = (blk[4 + ib / 2] >> (4 * (ib % 2))) & 15;
                    let hi = ((sh >> (2 * ib)) & 3) as u8;
                    let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
                    let qs = &blk[8 + 16 * ib..8 + 16 * ib + 16];
                    for j in 0..16 {
                        y[32 * ib + j] = dl * IQ4_LEVELS[(qs[j] & 15) as usize] as f32;
                        y[32 * ib + j + 16] = dl * IQ4_LEVELS[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                let (d, dmin) = (f16(blk, 0), f16(blk, 2));
                let sc = &blk[4..16];
                let (qh, qs) = if ty == GgmlType::Q5K { (Some(&blk[16..48]), &blk[48..176]) } else { (None, &blk[16..144]) };
                for g in 0..4 {
                    let (s0, m0) = k_scale_min(sc, 2 * g);
                    let (s1, m1) = k_scale_min(sc, 2 * g + 1);
                    let (d0, n0, d1, n1) = (d * s0 as f32, dmin * m0 as f32, d * s1 as f32, dmin * m1 as f32);
                    for l in 0..32 {
                        let b = qs[32 * g + l];
                        let (mut lo, mut hi) = ((b & 15) as u32, (b >> 4) as u32);
                        if let Some(qh) = qh {
                            lo |= (((qh[l] >> (2 * g)) & 1) as u32) << 4;
                            hi |= (((qh[l] >> (2 * g + 1)) & 1) as u32) << 4;
                        }
                        y[64 * g + l] = d0 * lo as f32 - n0;
                        y[64 * g + 32 + l] = d1 * hi as f32 - n1;
                    }
                }
            }
            GgmlType::Q6K => {
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                let d = f16(blk, 208);
                for h in 0..2 {
                    let (ql, qh, sc) = (&ql[64 * h..], &qh[32 * h..], &sc[8 * h..]);
                    for l in 0..32 {
                        let is = l / 16;
                        let q = |low: u8, sh: u32| ((low as i32) | ((((qh[l] >> sh) & 3) as i32) << 4)) - 32;
                        let y0 = 128 * h;
                        y[y0 + l] = d * (sc[is] as i8) as f32 * q(ql[l] & 15, 0) as f32;
                        y[y0 + l + 32] = d * (sc[is + 2] as i8) as f32 * q(ql[l + 32] & 15, 2) as f32;
                        y[y0 + l + 64] = d * (sc[is + 4] as i8) as f32 * q(ql[l] >> 4, 4) as f32;
                        y[y0 + l + 96] = d * (sc[is + 6] as i8) as f32 * q(ql[l + 32] >> 4, 6) as f32;
                    }
                }
            }
            other => return Err(Error::invalid(format!("{} weights are not supported", other.name()))),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(out: &mut Vec<u8>, v: &str) {
        out.extend((v.len() as u64).to_le_bytes());
        out.extend(v.as_bytes());
    }

    /// A tiny well-formed file: one metadata string, one F32 [2, 3] tensor.
    fn tiny() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "test");
        s(&mut b, "w");
        b.extend(2u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..6 {
            b.extend((i as f32).to_le_bytes());
        }
        b
    }

    fn open_bytes(b: &[u8], tag: &str) -> Result<GgufFile> {
        let dir = std::env::temp_dir().join(format!("squatchserve-gguf-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.gguf");
        std::fs::write(&p, b).unwrap();
        let r = GgufFile::open(&p);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    #[test]
    fn reads_a_tiny_file() {
        let f = open_bytes(&tiny(), "ok").unwrap();
        assert_eq!(f.meta["general.architecture"].as_str(), Some("test"));
        assert_eq!(f.tensors.len(), 1);
        let t = &f.tensors[0];
        assert_eq!((t.dims.clone(), t.ty, t.nbytes, t.offset), (vec![3, 2], GgmlType::F32, 24, f.data_start));
    }

    #[test]
    fn refuses_broken_headers() {
        let good = tiny();
        // truncated anywhere in the header or data: an error, never a panic
        for cut in 0..good.len() {
            assert!(open_bytes(&good[..cut], &format!("cut{cut}")).is_err(), "cut at {cut}");
        }
        // a huge string length
        let mut b = good.clone();
        b[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(open_bytes(&b, "bigstr").is_err());
        // tensor data past the end: offset pushed out
        let mut b = good.clone();
        // the tensor's offset field: header 24, key 28, type 4, value 12,
        // name 9, dimension count 4, dimensions 16, type 4
        let pos = 4 + 4 + 8 + 8 + (8 + 20) + 4 + (8 + 4) + (8 + 1) + 4 + 16 + 4;
        b[pos..pos + 8].copy_from_slice(&64u64.to_le_bytes());
        assert!(open_bytes(&b, "past").is_err());
        // an unknown tensor type
        let mut b = good.clone();
        b[pos - 4..pos].copy_from_slice(&99u32.to_le_bytes());
        assert!(open_bytes(&b, "type").is_err());
        // a dimension product that overflows
        let mut b = good;
        b[pos - 12..pos - 4].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(open_bytes(&b, "overflow").is_err());
    }

    #[test]
    fn block_sizes() {
        assert_eq!(GgmlType::Q4K.row_bytes(2048), Some(8 * 144));
        assert_eq!(GgmlType::Q6K.row_bytes(512), Some(2 * 210));
        assert_eq!(GgmlType::Q8_0.row_bytes(64), Some(68));
        assert_eq!(GgmlType::Q4K.row_bytes(100), None);
    }
}
