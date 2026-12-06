//! A cache of converted weights, so the lossy formats (fp8, q8, q4) load
//! without converting the checkpoint again.
//!
//! One file per format, next to the model: `<model>/.cache/squatchserve/
//! weights-<format>.sqcache`. (The model folder's fingerprint skips the
//! top-level `.cache` folder, so the cache never changes a pulled model's
//! fingerprint.)
//!
//! Layout: the payload (every entry's weight bytes, then its scale bytes,
//! each 64-byte aligned), then a JSON header, then its length (u64 LE) and
//! the magic `SQWCACH1`.
//!
//! The cache is never trusted blindly. Before any of it is used:
//! - it must be for this format, its converter (`converter()`: bumped
//!   whenever a quantizer's output changes), and this cache version;
//! - it must be tied to the same source: the SHA-256 of `config.json`, and
//!   for every safetensors file its name, size, modification time and the
//!   SHA-256 of its header (the tensor table: names, dtypes, shapes,
//!   offsets); plus a SHA-256 over sampled source bytes of every converted
//!   tensor (the first and last 4 KiB of the weight, and its whole scale
//!   tensor if any), recomputed from the checkpoint;
//! - every entry's offsets, lengths and shapes must be consistent (inside
//!   the payload, not overlapping, sizes matching rows x cols x bits), and
//!   must match what the loader asks for;
//! - every entry's bytes must match its SHA-256 (checked in parallel);
//! - the cache folders must be plain folders and the file a plain file
//!   (no symlinks).
//!
//! What this does not cover: someone with write access to the model folder
//! changing the file between the check and the upload (they could change
//! the model itself just as well).
//!
//! Any failure means the cache is ignored (with a note in the load status)
//! and the weights are converted again; the new cache replaces the old one
//! through a temporary file and a rename. A checked cache that lacks some
//! entries the loader asks for (say, the MTP head's weights, cached by a
//! load without it) is used for what it has, and replaced by one with every
//! entry of this load, so it converges on the superset. `SQUATCHSERVE_WEIGHT_CACHE=0` turns the
//! cache off.

use crate::error::{Error, Result};
use crate::json::{self, Value};
use crate::safetensors::Checkpoint;
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Cache file layout version.
pub const CACHE_VERSION: i64 = 1;
/// What each format's converter produces. Bump a format's version when its
/// quantizer changes (the `converters_unchanged` test fails until the hash
/// there is updated), or when the loader transforms a source tensor before
/// converting it (the test can't see that). Which tensors are converted
/// (say `Q4_FP8_LAYERS`) needs no bump: entries are matched by name and
/// exact kind, so a policy change only causes misses.
pub fn converter(format: &str) -> &'static str {
    match format {
        "q8" => "int8-amax-g128-v1",
        "q4" => "int8-amax-g128-v1+int4-fit-g32-from-fp8-v1",
        "fp8" => "fp8-amax-b128-v1",
        _ => "none",
    }
}

const MAGIC: &[u8; 8] = b"SQWCACH1";
const MAX_HEADER: u64 = 64 << 20;
/// Longest tensor name accepted from a cache header.
const MAX_NAME: usize = 512;
const SAMPLE: usize = 4096;
const ALIGN: u64 = 64;

/// What one entry holds: an integer (`bits` 8 or 4, one f32 scale per
/// `group` columns) or FP8 (`bits` 0, one f32 scale per `block`) matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryKind {
    pub bits: u32,
    pub group: usize,
    pub block: [usize; 2],
    pub rows: usize,
    pub cols: usize,
}

impl EntryKind {
    /// Expected byte lengths of the weights and the scales.
    pub fn lens(&self) -> Option<(usize, usize)> {
        let (r, c) = (self.rows, self.cols);
        if r == 0 || c == 0 {
            return None;
        }
        match self.bits {
            8 | 4 => {
                if self.group == 0 || !c.is_multiple_of(self.group) || (self.bits == 4 && !c.is_multiple_of(2)) {
                    return None;
                }
                Some((r.checked_mul(c)?.checked_mul(self.bits as usize)? / 8, r.checked_mul(c / self.group)?.checked_mul(4)?))
            }
            0 => {
                if self.block[0] == 0 || self.block[1] == 0 {
                    return None;
                }
                Some((r.checked_mul(c)?, r.div_ceil(self.block[0]).checked_mul(c.div_ceil(self.block[1]))?.checked_mul(4)?))
            }
            _ => None,
        }
    }
}

struct Entry {
    kind: EntryKind,
    w: (usize, usize),
    s: (usize, usize),
    sha256: [u8; 32],
}

/// The cache's folders, outermost first: `<model>/.cache`, `<model>/.cache/squatchserve`.
fn cache_dirs(model_dir: &Path) -> [PathBuf; 2] {
    let a = model_dir.join(".cache");
    let b = a.join("squatchserve");
    [a, b]
}

pub fn cache_path(model_dir: &Path, format: &str) -> PathBuf {
    cache_dirs(model_dir)[1].join(format!("weights-{format}.sqcache"))
}

/// Refuse a cache folder that is a symlink or not a folder (so the cache is
/// never read or written somewhere else). `create`: make missing folders.
fn check_dirs(model_dir: &Path, create: bool) -> Result<()> {
    for d in cache_dirs(model_dir) {
        match fs::symlink_metadata(&d) {
            Ok(m) if m.file_type().is_dir() => {}
            Ok(_) => return Err(Error::invalid(format!("{} is not a plain folder", d.display()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => {
                fs::create_dir(&d).map_err(|e| Error::io(format!("{}: {e}", d.display())))?
            }
            Err(e) => return Err(Error::io(format!("{}: {e}", d.display()))),
        }
    }
    Ok(())
}

/// Whether the cache is switched on (`SQUATCHSERVE_WEIGHT_CACHE=0`: off).
pub fn enabled() -> bool {
    std::env::var("SQUATCHSERVE_WEIGHT_CACHE").map_or(true, |v| v != "0")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex32(s: &str) -> Option<[u8; 32]> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

/// A file's size, modification and change times, inode and device. The
/// change time can't be set by copy tools or `touch`, so a cache copied
/// along with a model folder (or kept across an edit of a weights file) no
/// longer matches.
fn file_stamp(m: &fs::Metadata) -> Value {
    use std::os::unix::fs::MetadataExt;
    Value::Array(vec![
        Value::int(m.size() as i64),
        Value::int(m.mtime()),
        Value::int(m.mtime_nsec()),
        Value::int(m.ctime()),
        Value::int(m.ctime_nsec()),
        Value::int(m.ino() as i64),
        Value::int(m.dev() as i64),
    ])
}

/// What ties a cache to its source: the config (hash and file stamp), each
/// safetensors file's name, stamp and header hash, the format and converter.
pub fn identity(model_dir: &Path, ck: &Checkpoint, format: &str) -> Result<Value> {
    let config = fs::read(model_dir.join("config.json")).map_err(|e| Error::io(format!("config.json: {e}")))?;
    let mut files = Vec::new();
    for f in ck.files() {
        let meta = fs::metadata(&f.path).map_err(|e| Error::io(format!("{}: {e}", f.path.display())))?;
        let hlen = u64::from_le_bytes(f.map.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| Error::model("short safetensors file"))?) as usize;
        let header = f.map.get(8..8 + hlen).ok_or_else(|| Error::model("bad safetensors header"))?;
        files.push(Value::obj([
            ("name", Value::str(f.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())),
            ("stat", file_stamp(&meta)),
            ("header_sha256", Value::str(hex(&Sha256::digest(header)))),
        ]));
    }
    let cmeta = fs::metadata(model_dir.join("config.json")).map_err(|e| Error::io(format!("config.json: {e}")))?;
    Ok(Value::obj([
        ("format", Value::str(format)),
        ("converter", Value::str(converter(format))),
        ("config_sha256", Value::str(hex(&Sha256::digest(&config)))),
        ("config_stat", file_stamp(&cmeta)),
        ("files", Value::Array(files)),
    ]))
}

/// Sampled source bytes of one converted tensor (`{name}.weight`, and
/// `{name}.weight_scale_inv` if the checkpoint has one), into `h`.
fn sample_source(ck: &Checkpoint, name: &str, h: &mut Sha256) -> Result<()> {
    let w = ck.get(&format!("{name}.weight"))?;
    let b = w.bytes();
    h.update(name.as_bytes());
    h.update((b.len() as u64).to_le_bytes());
    h.update(&b[..b.len().min(SAMPLE)]);
    h.update(&b[b.len().saturating_sub(SAMPLE)..]);
    let sname = format!("{name}.weight_scale_inv");
    if ck.contains(&sname) {
        h.update(ck.get(&sname)?.bytes());
    }
    Ok(())
}

/// An opened and fully checked cache file.
pub struct CacheFile {
    map: Mmap,
    entries: HashMap<String, Entry>,
}

impl CacheFile {
    /// Open and check the cache for this source (see the module notes).
    /// Err explains why it can't be used.
    pub fn open(model_dir: &Path, format: &str, ident: &Value, ck: &Checkpoint) -> Result<CacheFile> {
        check_dirs(model_dir, false)?;
        let path = &cache_path(model_dir, format);
        let meta = fs::symlink_metadata(path).map_err(|e| Error::io(format!("{e}")))?;
        if !meta.file_type().is_file() {
            return Err(Error::invalid("not a regular file"));
        }
        let f = File::open(path).map_err(|e| Error::io(format!("{e}")))?;
        // SAFETY: mapped read-only; the cache is only replaced by rename, never
        // rewritten in place, so the mapped file doesn't change under us.
        let map = unsafe { Mmap::map(&f) }.map_err(|e| Error::io(format!("map: {e}")))?;
        let len = map.len() as u64;
        if len < 16 || &map[map.len() - 8..] != MAGIC {
            return Err(Error::invalid("bad magic"));
        }
        let hlen = u64::from_le_bytes(map[map.len() - 16..map.len() - 8].try_into().unwrap());
        if hlen == 0 || hlen > MAX_HEADER || hlen > len - 16 {
            return Err(Error::invalid("bad header length"));
        }
        let payload = (len - 16 - hlen) as usize;
        let htext = std::str::from_utf8(&map[payload..payload + hlen as usize]).map_err(|_| Error::invalid("header is not UTF-8"))?;
        let h = json::parse(htext).map_err(|e| Error::invalid(format!("header: {e}")))?;
        if h.get("version").and_then(Value::as_i64) != Some(CACHE_VERSION) {
            return Err(Error::invalid("other cache version"));
        }
        if h.get("identity") != Some(ident) {
            return Err(Error::invalid("made from other source files, another format or another converter"));
        }
        let list = h.get("entries").and_then(Value::as_array).ok_or_else(|| Error::invalid("no entries"))?;
        let mut entries = HashMap::with_capacity(list.len());
        let mut order = Vec::with_capacity(list.len());
        let mut ranges = Vec::with_capacity(2 * list.len());
        for e in list {
            let bad = || Error::invalid("malformed entry");
            let u = |k: &str| e.get(k).and_then(Value::as_i64).filter(|v| *v >= 0).map(|v| v as usize).ok_or_else(bad);
            let pair = |k: &str| -> Result<(usize, usize)> {
                let a = e.get(k).and_then(Value::as_array).filter(|a| a.len() == 2).ok_or_else(bad)?;
                let x = a[0].as_i64().filter(|v| *v >= 0).ok_or_else(bad)? as usize;
                let y = a[1].as_i64().filter(|v| *v >= 0).ok_or_else(bad)? as usize;
                Ok((x, y))
            };
            let name = e.get("name").and_then(Value::as_str).filter(|n| n.len() <= MAX_NAME).ok_or_else(bad)?.to_string();
            let blk = pair("block")?;
            let kind = EntryKind { bits: u("bits")? as u32, group: u("group")?, block: [blk.0, blk.1], rows: u("rows")?, cols: u("cols")? };
            let (w, s) = (pair("w")?, pair("s")?);
            let (wl, sl) = kind.lens().ok_or_else(|| Error::invalid(format!("{name}: impossible shape")))?;
            if w.1 != wl || s.1 != sl {
                return Err(Error::invalid(format!("{name}: byte lengths don't match the shape")));
            }
            for r in [w, s] {
                if r.0.checked_add(r.1).is_none_or(|end| end > payload) || r.0 % ALIGN as usize != 0 {
                    return Err(Error::invalid(format!("{name}: data outside the payload")));
                }
                ranges.push(r);
            }
            let sha256 = e.get("sha256").and_then(Value::as_str).and_then(unhex32).ok_or_else(bad)?;
            if entries.insert(name.clone(), Entry { kind, w, s, sha256 }).is_some() {
                return Err(Error::invalid(format!("{name}: twice")));
            }
            order.push(name);
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|p| p[0].0 + p[0].1 > p[1].0) {
            return Err(Error::invalid("entries overlap"));
        }
        // sampled source bytes
        let mut hs = Sha256::new();
        for name in &order {
            sample_source(ck, name, &mut hs).map_err(|e| Error::invalid(format!("source of {name}: {e}")))?;
        }
        if h.get("source_sample_sha256").and_then(Value::as_str) != Some(hex(&hs.finalize()).as_str()) {
            return Err(Error::invalid("the source tensors' bytes changed"));
        }
        let cf = CacheFile { map, entries };
        cf.verify_all()?;
        Ok(cf)
    }

    /// Every entry's SHA-256, in parallel.
    fn verify_all(&self) -> Result<()> {
        let list: Vec<(&String, &Entry)> = self.entries.iter().collect();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(32);
        let per = list.len().div_ceil(threads).max(1);
        let bad: Vec<String> = std::thread::scope(|sc| {
            let hs: Vec<_> = list
                .chunks(per)
                .map(|part| {
                    sc.spawn(move || {
                        part.iter()
                            .filter(|(_, e)| {
                                let mut h = Sha256::new();
                                h.update(&self.map[e.w.0..e.w.0 + e.w.1]);
                                h.update(&self.map[e.s.0..e.s.0 + e.s.1]);
                                <[u8; 32]>::from(h.finalize()) != e.sha256
                            })
                            .map(|(n, _)| (*n).clone())
                            .collect::<Vec<String>>()
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().unwrap_or_else(|_| vec!["(checker failed)".into()])).collect()
        });
        if let Some(n) = bad.first() {
            return Err(Error::invalid(format!("checksum mismatch in {n} ({} entries)", bad.len())));
        }
        Ok(())
    }

    /// The entry `name` if it holds exactly `kind`: (weight bytes, scales).
    pub fn get(&self, name: &str, kind: &EntryKind) -> Option<(&[u8], Vec<f32>)> {
        let e = self.entries.get(name).filter(|e| e.kind == *kind)?;
        let s = self.map[e.s.0..e.s.0 + e.s.1].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Some((&self.map[e.w.0..e.w.0 + e.w.1], s))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Writes a new cache while the weights are converted: entries go to a
/// background thread that hashes and appends them to a temporary file;
/// `finish` adds the header and renames the file into place.
pub struct CacheWriter {
    tx: Option<mpsc::SyncSender<(String, EntryKind, Vec<u8>, Vec<f32>)>>,
    worker: Option<std::thread::JoinHandle<Result<(Vec<Value>, File)>>>,
    sample: Sha256,
    tmp: PathBuf,
    path: PathBuf,
    /// renamed into place (else Drop removes the temporary file)
    done: bool,
}

/// Remove temporary cache files left by processes that are gone (killed
/// during a load): `.weights-*.sqcache.tmp-<pid>-<nanos>`.
fn remove_stale_tmp(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(".weights-").and_then(|r| r.split_once(".sqcache.tmp-")).map(|(_, r)| r.to_string()) else { continue };
        let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<u32>().ok()) else { continue };
        let is_file = fs::symlink_metadata(e.path()).is_ok_and(|m| m.file_type().is_file());
        if is_file && pid != std::process::id() && !Path::new(&format!("/proc/{pid}")).exists() {
            let _ = fs::remove_file(e.path());
        }
    }
}

impl CacheWriter {
    /// `replace_old`: first remove the format's old cache (one that failed
    /// its checks), so a full disk still has room for the new one.
    pub fn create(model_dir: &Path, format: &str, replace_old: bool) -> Result<CacheWriter> {
        check_dirs(model_dir, true)?;
        let path = &cache_path(model_dir, format);
        let dir = path.parent().ok_or_else(|| Error::invalid("cache path has no folder"))?;
        if replace_old && fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_file()) {
            let _ = fs::remove_file(path);
        }
        remove_stale_tmp(dir);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let tmp = dir.join(format!(".{}.tmp-{}-{nanos}", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), std::process::id()));
        let file = fs::OpenOptions::new().write(true).create_new(true).open(&tmp).map_err(|e| Error::io(format!("{}: {e}", tmp.display())))?;
        let (tx, rx) = mpsc::sync_channel::<(String, EntryKind, Vec<u8>, Vec<f32>)>(8);
        let worker = std::thread::spawn(move || -> Result<(Vec<Value>, File)> {
            let mut out = BufWriter::with_capacity(8 << 20, file);
            let mut off = 0u64;
            let mut list = Vec::new();
            let pad = |out: &mut BufWriter<File>, off: &mut u64| -> std::io::Result<()> {
                let p = off.next_multiple_of(ALIGN) - *off;
                out.write_all(&vec![0u8; p as usize])?;
                *off += p;
                Ok(())
            };
            for (name, kind, w, s) in rx {
                let sb: Vec<u8> = s.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut h = Sha256::new();
                h.update(&w);
                h.update(&sb);
                pad(&mut out, &mut off)?;
                let wo = off;
                out.write_all(&w)?;
                off += w.len() as u64;
                pad(&mut out, &mut off)?;
                let so = off;
                out.write_all(&sb)?;
                off += sb.len() as u64;
                list.push(Value::obj([
                    ("name", Value::str(name)),
                    ("bits", Value::int(kind.bits as i64)),
                    ("group", Value::int(kind.group as i64)),
                    ("block", Value::Array(vec![Value::int(kind.block[0] as i64), Value::int(kind.block[1] as i64)])),
                    ("rows", Value::int(kind.rows as i64)),
                    ("cols", Value::int(kind.cols as i64)),
                    ("w", Value::Array(vec![Value::int(wo as i64), Value::int(w.len() as i64)])),
                    ("s", Value::Array(vec![Value::int(so as i64), Value::int(sb.len() as i64)])),
                    ("sha256", Value::str(hex(&h.finalize()))),
                ]));
            }
            pad(&mut out, &mut off)?;
            let file = out.into_inner().map_err(|e| Error::io(format!("{}", e.error())))?;
            Ok((list, file))
        });
        Ok(CacheWriter { tx: Some(tx), worker: Some(worker), sample: Sha256::new(), tmp, path: path.to_path_buf(), done: false })
    }

    /// Queue one converted matrix (`name` is the source tensor without `.weight`).
    pub fn add(&mut self, ck: &Checkpoint, name: &str, kind: EntryKind, w: Vec<u8>, s: Vec<f32>) -> Result<()> {
        sample_source(ck, name, &mut self.sample)?;
        let tx = self.tx.as_ref().ok_or_else(|| Error::invalid("cache writer closed"))?;
        if tx.send((name.to_string(), kind, w, s)).is_err() {
            // the writer thread stopped: report its error (say, disk full)
            drop(self.tx.take());
            return Err(match self.worker.take().map(|w| w.join()) {
                Some(Ok(Err(e))) => e,
                _ => Error::io("cache writer stopped"),
            });
        }
        Ok(())
    }

    /// Write the header and move the file into place.
    pub fn finish(mut self, ident: Value) -> Result<()> {
        drop(self.tx.take());
        let (list, mut f) = self.worker.take().ok_or_else(|| Error::invalid("cache writer closed"))?.join().map_err(|_| Error::io("cache writer panicked"))??;
        let header = json::to_string(&Value::obj([
            ("format", Value::str("squatchserve-weight-cache")),
            ("version", Value::int(CACHE_VERSION)),
            ("identity", ident),
            ("source_sample_sha256", Value::str(hex(&self.sample.clone().finalize()))),
            ("entries", Value::Array(list)),
        ]));
        // (the same open file: never reopened by path)
        f.write_all(header.as_bytes())?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(MAGIC)?;
        f.sync_all()?;
        fs::rename(&self.tmp, &self.path).map_err(|e| Error::io(format!("{}: {e}", self.path.display())))?;
        self.done = true;
        Ok(())
    }
}

impl Drop for CacheWriter {
    fn drop(&mut self) {
        // not finished (or finishing failed): stop the worker, remove the partial file
        drop(self.tx.take());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
        if !self.done {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model folder with one safetensors file holding `a.weight` (bf16 [4, 64]).
    fn fake_model(tag: &str, fill: u8) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sq-wcache-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
        let data: Vec<u8> = (0..4 * 64 * 2).map(|i| (i as u8).wrapping_mul(fill)).collect();
        let header = format!("{{\"a.weight\":{{\"dtype\":\"BF16\",\"shape\":[4,64],\"data_offsets\":[0,{}]}}}}", data.len());
        let mut f = (header.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(header.as_bytes());
        f.extend_from_slice(&data);
        fs::write(dir.join("model.safetensors"), f).unwrap();
        dir
    }

    fn kind() -> EntryKind {
        EntryKind { bits: 8, group: 32, block: [0, 0], rows: 4, cols: 64 }
    }

    fn write(dir: &Path) {
        let ck = Checkpoint::open_dir(dir).unwrap();
        let mut w = CacheWriter::create(dir, "q8", false).unwrap();
        w.add(&ck, "a", kind(), (0..=255).collect(), vec![1.5; 8]).unwrap();
        w.finish(identity(dir, &ck, "q8").unwrap()).unwrap();
    }

    fn open(dir: &Path, format: &str) -> Result<CacheFile> {
        let ck = Checkpoint::open_dir(dir).unwrap();
        CacheFile::open(dir, format, &identity(dir, &ck, format).unwrap(), &ck)
    }

    #[test]
    fn round_trip() {
        let dir = fake_model("rt", 3);
        write(&dir);
        let c = open(&dir, "q8").unwrap();
        let (w, s) = c.get("a", &kind()).unwrap();
        assert_eq!(w, (0..=255).collect::<Vec<u8>>().as_slice());
        assert_eq!(s, vec![1.5; 8]);
        // another shape or format of the same name is not handed out
        assert!(c.get("a", &EntryKind { group: 64, ..kind() }).is_none());
        assert!(open(&dir, "q4").is_err());
        // no temporary files left
        assert_eq!(fs::read_dir(&cache_dirs(&dir)[1]).unwrap().count(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_changed_bytes_and_truncation() {
        let dir = fake_model("flip", 5);
        write(&dir);
        let p = cache_path(&dir, "q8");
        let good = fs::read(&p).unwrap();
        for at in [0usize, 100, 255, 256 + 64] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            fs::write(&p, &bad).unwrap();
            assert!(open(&dir, "q8").is_err(), "byte {at} flipped");
        }
        for cut in [1usize, 8, 16, good.len() / 2] {
            fs::write(&p, &good[..good.len() - cut]).unwrap();
            assert!(open(&dir, "q8").is_err(), "cut {cut}");
        }
        fs::write(&p, &good).unwrap();
        assert!(open(&dir, "q8").is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rejects_other_source() {
        let dir = fake_model("src", 7);
        write(&dir);
        // same header and size, other weight bytes
        let st = dir.join("model.safetensors");
        let mut b = fs::read(&st).unwrap();
        let n = b.len();
        b[n - 1] ^= 0x40;
        fs::write(&st, &b).unwrap();
        assert!(open(&dir, "q8").is_err());
        // another config
        let dir2 = fake_model("cfg", 7);
        write(&dir2);
        fs::write(dir2.join("config.json"), b"{ }").unwrap();
        assert!(open(&dir2, "q8").is_err());
        fs::remove_dir_all(&dir).unwrap();
        fs::remove_dir_all(&dir2).unwrap();
    }

    #[test]
    fn refuses_symlinked_folders() {
        let dir = fake_model("link", 9);
        let elsewhere = dir.join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, dir.join(".cache")).unwrap();
        assert!(CacheWriter::create(&dir, "q8", false).is_err());
        assert!(open(&dir, "q8").is_err());
        assert_eq!(fs::read_dir(&elsewhere).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unfinished_writer_leaves_nothing() {
        let dir = fake_model("drop", 11);
        let ck = Checkpoint::open_dir(&dir).unwrap();
        let mut w = CacheWriter::create(&dir, "q8", false).unwrap();
        w.add(&ck, "a", kind(), vec![0; 256], vec![1.0; 8]).unwrap();
        drop(w);
        assert_eq!(fs::read_dir(&cache_dirs(&dir)[1]).unwrap().count(), 0);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The converters' output, fingerprinted: when this fails, a quantizer
    /// changed, so bump that format's `converter()` version (old caches must not be reused) and
    /// then update the hash here.
    #[test]
    fn converters_unchanged() {
        let (m, k) = (256, 256);
        let mut x = 0x1234_5678u32;
        let bf16: Vec<u8> = (0..m * k)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let v = ((x >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 0.1;
                crate::numerics::f32_to_bf16_bits(v).to_le_bytes()
            })
            .collect();
        let mut h = Sha256::new();
        let (q, s) = crate::model::quantize_int(&bf16, m, k, 8, 128);
        h.update(&q);
        s.iter().for_each(|v| h.update(v.to_le_bytes()));
        let (q, s) = crate::model::quantize_int(&bf16, m, k, 4, 32);
        h.update(&q);
        s.iter().for_each(|v| h.update(v.to_le_bytes()));
        let (q, s) = crate::model::quantize_fp8_blocks(&bf16, m, k, [128, 128]);
        h.update(&q);
        s.iter().for_each(|v| h.update(v.to_le_bytes()));
        // int4 from FP8 (the q4 experts), with a partial last block
        let (m8, k8): (usize, usize) = (200, 192);
        let fp8: Vec<u8> = (0..m8 * k8)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let b = (x >> 24) as u8;
                if b & 0x7f == 0x7f { b & 0xfe } else { b } // no NaN
            })
            .collect();
        let scales: Vec<f32> = (0..m8.div_ceil(128) * k8.div_ceil(128)).map(|i| 0.001 * (i + 1) as f32).collect();
        let (q, s) = crate::model::quantize_int_fp8(&fp8, &scales, m8, k8, [128, 128], 4, 32);
        h.update(&q);
        s.iter().for_each(|v| h.update(v.to_le_bytes()));
        assert_eq!(hex(&h.finalize()), "7e340bc3ba0c2f701a1c158552f146ae69783ef3b5c4381063555d9f8faf4cd8", "converter output changed: bump converter()");
    }
}
