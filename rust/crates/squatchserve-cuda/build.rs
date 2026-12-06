//! Compiles kernels/kernels.cu to PTX with nvcc and links the CUDA driver
//! and cuBLAS (system libraries from the CUDA toolkit / NVIDIA driver).
//!
//! Settings:
//!   CUDA_HOME / CUDA_PATH       toolkit folder (default /usr/local/cuda)
//!   NVCC                        nvcc to use (default $CUDA_HOME/bin/nvcc)
//!   SQUATCHSERVE_CUDA_ARCH      PTX target (default compute_80: runs on every
//!                               GPU from Ampere on, JIT-compiled by the driver;
//!                               Sparky's GB10 can use compute_121)

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels/kernels.cu");
    println!("cargo:rerun-if-changed=kernels/fused.cu");
    for v in ["CUDA_HOME", "CUDA_PATH", "NVCC", "SQUATCHSERVE_CUDA_ARCH"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let home = std::env::var("CUDA_HOME").or_else(|_| std::env::var("CUDA_PATH")).unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| format!("{home}/bin/nvcc"));
    let arch = std::env::var("SQUATCHSERVE_CUDA_ARCH").unwrap_or_else(|_| "compute_80".into());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("kernels.ptx");
    let status = Command::new(&nvcc)
        .args(["--ptx", "-O3", &format!("-arch={arch}"), "-o"])
        .arg(&out)
        .arg("kernels/kernels.cu")
        .status()
        .unwrap_or_else(|e| panic!("can't run {nvcc} ({e}); install the CUDA toolkit or set NVCC / CUDA_HOME"));
    assert!(status.success(), "nvcc failed to compile kernels/kernels.cu");
    for dir in [format!("{home}/lib64"), format!("{home}/lib"), format!("{home}/lib64/stubs"), "/usr/lib/aarch64-linux-gnu".into(), "/usr/lib/x86_64-linux-gnu".into()] {
        if std::path::Path::new(&dir).exists() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    // find libcublas at run time without LD_LIBRARY_PATH
    println!("cargo:rustc-link-arg=-Wl,-rpath,{home}/lib64");
}
