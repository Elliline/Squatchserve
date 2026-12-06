//! Compiles kernels/kernels.hip to an AMD GPU code object with hipcc.
//! Without hipcc it uses the checked-in kernels/prebuilt/kernels.<arch>.hsaco
//! (refresh it with kernels/refresh-prebuilt.sh after changing the kernels).
//! Nothing is linked: the HIP runtime and rocBLAS are opened at run time.
//!
//! Settings:
//!   HIPCC                    hipcc to use (default: hipcc on PATH, then /opt/rocm/bin/hipcc)
//!   SQUATCHSERVE_ROCM_ARCH   GPU target (default gfx1151, Halo's Strix Halo)

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/kernels.hip");
    println!("cargo:rerun-if-changed=kernels/prebuilt");
    for v in ["HIPCC", "SQUATCHSERVE_ROCM_ARCH"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let arch = std::env::var("SQUATCHSERVE_ROCM_ARCH").unwrap_or_else(|_| "gfx1151".into());
    if !arch.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == ':' || c == '+') {
        panic!("SQUATCHSERVE_ROCM_ARCH {arch:?} doesn't look like a GPU target (e.g. gfx1151)");
    }
    // the Rust side turns on the matrix-core (WMMA) kernels only for RDNA3 targets
    println!("cargo:rustc-env=SQUATCHSERVE_ROCM_BUILT_ARCH={arch}");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("kernels.hsaco");
    let candidates: Vec<String> = match std::env::var("HIPCC") {
        Ok(h) => vec![h],
        Err(_) => vec!["hipcc".into(), "/opt/rocm/bin/hipcc".into()],
    };
    for hipcc in &candidates {
        match Command::new(hipcc).args(["--genco", "-O3", &format!("--offload-arch={arch}"), "-o"]).arg(&out).arg("kernels/kernels.hip").status() {
            Ok(s) if s.success() => return,
            Ok(_) => panic!("{hipcc} failed to compile kernels/kernels.hip"),
            Err(_) => continue,
        }
    }
    let pre = Path::new("kernels/prebuilt").join(format!("kernels.{arch}.hsaco"));
    if !pre.exists() {
        panic!("no hipcc found and no prebuilt {}; install ROCm (hipcc) or set HIPCC", pre.display());
    }
    let newer = |a: &Path, b: &Path| -> bool {
        match (a.metadata().and_then(|m| m.modified()), b.metadata().and_then(|m| m.modified())) {
            (Ok(x), Ok(y)) => x > y,
            _ => false,
        }
    };
    if newer(Path::new("kernels/kernels.hip"), &pre) {
        println!("cargo:warning=kernels/kernels.hip is newer than {}; run kernels/refresh-prebuilt.sh on a machine with hipcc", pre.display());
    }
    std::fs::copy(&pre, &out).expect("copy the prebuilt code object");
}
