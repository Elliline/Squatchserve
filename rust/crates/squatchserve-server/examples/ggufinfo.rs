//! What a GGUF file holds: its metadata, and every tensor type grouped by
//! what the tensor is (layer numbers folded):
//!   ggufinfo <first part .gguf> [--tensors] [--meta]
use squatchserve_core::gguf::{GgmlType, GgufFile};
use std::collections::BTreeMap;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: ggufinfo <file.gguf> [--tensors] [--meta]");
    let parts = GgufFile::open_split(std::path::Path::new(path)).unwrap_or_else(|e| panic!("{}", e.message));
    let show_meta = args.iter().any(|a| a == "--meta");
    for (i, p) in parts.iter().enumerate() {
        println!("part {}: {} — GGUF v{}, {} tensors, {} metadata, data at {}, {:.2} GB", i + 1, p.path.display(), p.version, p.tensors.len(), p.meta.len(), p.data_start, p.file_len as f64 / 1e9);
        if show_meta || i == 0 {
            for (k, v) in &p.meta {
                if show_meta || !k.starts_with("tokenizer.") {
                    println!("  {k} = {}", v.brief());
                }
            }
        }
    }
    // by type
    let mut by_type: BTreeMap<GgmlType, (usize, u64, u64)> = BTreeMap::new();
    // by role: name with the layer number replaced by N
    let mut by_role: BTreeMap<String, BTreeMap<GgmlType, (usize, Vec<String>)>> = BTreeMap::new();
    for p in &parts {
        for t in &p.tensors {
            let e = by_type.entry(t.ty).or_default();
            e.0 += 1;
            e.1 += t.nbytes;
            e.2 += t.numel();
            let mut layer = None;
            let role: String = t
                .name
                .split('.')
                .map(|s| {
                    if s.chars().all(|c| c.is_ascii_digit()) && layer.is_none() {
                        layer = Some(s.to_string());
                        "N".to_string()
                    } else {
                        s.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join(".");
            let dims = t.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
            let r = by_role.entry(format!("{role} [{dims}]")).or_default().entry(t.ty).or_default();
            r.0 += 1;
            if let Some(l) = layer {
                r.1.push(l);
            }
            if args.iter().any(|a| a == "--tensors") {
                println!("  {} {:?} {} @{} {}B", t.name, t.dims, t.ty.name(), t.offset, t.nbytes);
            }
        }
    }
    println!("\nby type:");
    let total: u64 = by_type.values().map(|v| v.1).sum();
    let numel: u64 = by_type.values().map(|v| v.2).sum();
    for (t, (n, b, e)) in &by_type {
        println!("  {:8} {:5} tensors {:8.2} GB  {:6.3} bits/value", t.name(), n, *b as f64 / 1e9, *b as f64 * 8.0 / *e as f64);
    }
    println!("  total    {:5} tensors {:8.2} GB  {:6.3} bits/value", by_type.values().map(|v| v.0).sum::<usize>(), total as f64 / 1e9, total as f64 * 8.0 / numel as f64);
    println!("\nby role:");
    for (role, types) in &by_role {
        let s: Vec<String> = types
            .iter()
            .map(|(t, (n, layers))| if layers.is_empty() || types.len() == 1 { format!("{} ×{n}", t.name()) } else { format!("{} ×{n} (layers {})", t.name(), layers.join(",")) })
            .collect();
        println!("  {role}: {}", s.join("; "));
    }
}
