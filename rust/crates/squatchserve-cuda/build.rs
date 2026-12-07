//! Compiles kernels/kernels.cu with nvcc and links the CUDA driver and
//! cuBLAS (system libraries from the CUDA toolkit / NVIDIA driver).
//!
//! Two kernel images are built:
//!   kernels.fatbin  native code (SASS) for every GPU in SQUATCHSERVE_CUDA_TARGETS,
//!                   plus compute_80 PTX that the driver JIT-compiles on any other
//!                   GPU from Ampere on. The driver picks the matching native code
//!                   at load time; each card runs code built for its own chip.
//!   kernels.ptx     compute_80 PTX only: "today's kernels", the portable build,
//!                   kept so the native kernels can be checked against it bit for
//!                   bit and as a fallback (SQUATCHSERVE_CUDA_KERNELS=portable).
//!
//! Settings:
//!   CUDA_HOME / CUDA_PATH       toolkit folder (default /usr/local/cuda)
//!   NVCC                        nvcc to use (default $CUDA_HOME/bin/nvcc)
//!   SQUATCHSERVE_CUDA_TARGETS   native targets, comma-separated (default
//!                               sm_86,sm_121a: the AI Server's RTX 3090s and
//!                               Sparky's GB10). A target this nvcc can't build
//!                               is skipped with a warning (sm_121a needs CUDA 12.9+).
//!   SQUATCHSERVE_CUDA_ARCH      PTX target of both images (default compute_80)

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/kernels.cu");
    println!("cargo:rerun-if-changed=kernels/fused.cu");
    for v in ["CUDA_HOME", "CUDA_PATH", "NVCC", "SQUATCHSERVE_CUDA_ARCH", "SQUATCHSERVE_CUDA_TARGETS"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let home = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")).unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| format!("{home}/bin/nvcc"));
    let arch = std::env::var("SQUATCHSERVE_CUDA_ARCH").unwrap_or_else(|_| "compute_80".into());
    let targets = std::env::var("SQUATCHSERVE_CUDA_TARGETS").unwrap_or_else(|_| "sm_86,sm_121a".into());
    let ok = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    assert!(ok(&arch) && arch.starts_with("compute_"), "SQUATCHSERVE_CUDA_ARCH {arch:?} doesn't look like a PTX target (e.g. compute_80)");
    // the portable image must stay free of the Blackwell paths (they are
    // guarded by __CUDA_ARCH__ >= 1200), or native_kernels_match_portable
    // would compare that code with itself
    let ptx_num: u32 = arch.trim_start_matches("compute_").trim_end_matches(['a', 'f']).parse().unwrap_or(0);
    assert!((75..120).contains(&ptx_num), "SQUATCHSERVE_CUDA_ARCH {arch:?}: use a PTX target below compute_120 (default compute_80); GB10 gets its own native code");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    // what this nvcc can build natively ("sm_121a" is listed as sm_121)
    // a toolkit upgraded in place changes what can be built
    println!("cargo:rerun-if-changed={nvcc}");
    let listed = Command::new(&nvcc)
        .arg("--list-gpu-code")
        .output()
        .unwrap_or_else(|e| panic!("can't run {nvcc} ({e}); install the CUDA toolkit or set NVCC / CUDA_HOME"));
    if !listed.status.success() {
        println!("cargo:warning={nvcc} --list-gpu-code failed; building only the {arch} PTX (every GPU will JIT-compile it)");
    }
    let listed = String::from_utf8_lossy(&listed.stdout).split_whitespace().map(String::from).collect::<Vec<_>>();
    let mut gencode = Vec::new();
    for t in targets.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        assert!(ok(t) && t.starts_with("sm_"), "SQUATCHSERVE_CUDA_TARGETS entry {t:?} doesn't look like a GPU (e.g. sm_86)");
        let base = t.trim_end_matches(['a', 'f']);
        if !listed.iter().any(|l| l == base) {
            println!("cargo:warning=nvcc at {nvcc} can't build {t}; that GPU will JIT-compile the {arch} PTX instead");
            continue;
        }
        let num = &t[3..];
        gencode.push(format!("-gencode=arch=compute_{num},code={t}"));
    }
    gencode.push(format!("-gencode=arch={arch},code={arch}"));

    let fatbin = out_dir.join("kernels.fatbin");
    let status = Command::new(&nvcc)
        .args(["--fatbin", "-O3"])
        .args(&gencode)
        .arg("-o")
        .arg(&fatbin)
        .arg("kernels/kernels.cu")
        .status()
        .unwrap_or_else(|e| panic!("can't run {nvcc} ({e})"));
    assert!(status.success(), "nvcc failed to build kernels.fatbin from kernels/kernels.cu");

    let ptx = out_dir.join("kernels.ptx");
    let status = Command::new(&nvcc)
        .args(["--ptx", "-O3", &format!("-arch={arch}"), "-o"])
        .arg(&ptx)
        .arg("kernels/kernels.cu")
        .status()
        .unwrap_or_else(|e| panic!("can't run {nvcc} ({e})"));
    assert!(status.success(), "nvcc failed to compile kernels/kernels.cu to PTX");
    // the PTX architecture as a number (compute_80 -> 80), so the backend can
    // tell JIT-compiled PTX from native code
    println!("cargo:rustc-env=SQUATCHSERVE_CUDA_PTX_ARCH={}", arch.trim_start_matches("compute_").trim_end_matches(['a', 'f']));

    for dir in [format!("{home}/lib64"), format!("{home}/lib"), format!("{home}/lib64/stubs"), "/usr/lib/aarch64-linux-gnu".into(), "/usr/lib/x86_64-linux-gnu".into()] {
        if std::path::Path::new(&dir).exists() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    // find libcublas at run time without LD_LIBRARY_PATH
    println!("cargo:rustc-link-arg=-Wl,-rpath,{home}/lib64");
}
