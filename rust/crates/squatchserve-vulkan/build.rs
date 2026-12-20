//! Compiles shaders/kernels.comp to one SPIR-V module per kernel with glslc
//! (from the Vulkan SDK / shaderc). Without glslc the checked-in modules in
//! shaders/prebuilt/ are used, so the Rust build doesn't need the SDK.
//! After changing kernels.comp, refresh them: `shaders/refresh-prebuilt.sh`.
//!
//! Settings: GLSLC (glslc to use; default `glslc` on PATH).

use std::path::{Path, PathBuf};
use std::process::Command;

/// Every kernel in kernels.comp (compiled with -DKERNEL_<name>).
pub const KERNELS: &[&str] = &[
    "embedding", "strided_cols", "tile_cols", "gather_rows", "rms_norm", "gated_rms_norm", "unary", "binary", "swiglu", "hc_mix",
    "hc_inject", "conv1d_causal", "conv_state_next", "deltanet_gates", "delta_rule_128", "rope", "mean_rows", "attention",
    "index_scores", "fp8_route_gemv", "gemm", "moe_combine", "ple_gate", "gemv_n1", "gemv_n2", "gemv_n4", "gemv_n8",
    "fp8_gemv", "attention_combine", "moe_route", "moe_combine_fixed", "gemm_t128", "gemm_t64",
    "qgemv8_n1", "qgemv8_n2", "qgemv8_n4", "qgemv8_n8", "qgemv4_n1", "qgemv4_n2", "qgemv4_n4", "qgemv4_n8", "qgemv4_route",
    "gemm_t64d", "moe_count", "moe_plan", "moe_scatter", "flash_attn",
    "gemm_cm", "gemm_cmq", "gemm_cmg", "gemm_cmd", "row_scale", "block_scale",
    "ggq80_n1", "ggq80_n2", "ggq80_n4", "ggq80_n8", "ggq4k_n1", "ggq4k_n2", "ggq4k_n4", "ggq4k_n8", "ggq5k_n1", "ggq5k_n2", "ggq5k_n4", "ggq5k_n8", "ggq6k_n1", "ggq6k_n2", "ggq6k_n4", "ggq6k_n8", "ggiq4xs_n1", "ggiq4xs_n2", "ggiq4xs_n4", "ggiq4xs_n8", "ggq80_route", "ggq4k_route", "ggq5k_route", "ggq6k_route", "ggiq4xs_route",
    "moe_groups", "ggq80_routeg", "ggq4k_routeg", "ggq5k_routeg", "ggq6k_routeg", "ggiq4xs_routeg",
    "quant_x8", "ggq80x_n1", "ggq80x_n2", "ggq80x_n4", "ggq80x_n8", "ggq80x_route", "ggq80x_routeg", "ggq4kx_n1", "ggq4kx_n2", "ggq4kx_n4", "ggq4kx_n8", "ggq4kx_route", "ggq4kx_routeg", "ggq5kx_n1", "ggq5kx_n2", "ggq5kx_n4", "ggq5kx_n8", "ggq5kx_route", "ggq5kx_routeg", "ggq6kx_n1", "ggq6kx_n2", "ggq6kx_n4", "ggq6kx_n8", "ggq6kx_route", "ggq6kx_routeg", "ggiq4xsx_n1", "ggiq4xsx_n2", "ggiq4xsx_n4", "ggiq4xsx_n8", "ggiq4xsx_route", "ggiq4xsx_routeg",
    "moe_tail", "hc_inject_norm", "dn_prep", "delta_rule_norm_128",
    "ggq80_routesw", "ggq4k_routesw", "ggq5k_routesw", "ggq6k_routesw", "ggiq4xs_routesw",
    "ggq80_n1sw", "ggq4k_n1sw", "ggq5k_n1sw", "ggq6k_n1sw", "ggiq4xs_n1sw",
    "index_select",
    "ggq80_p8",
    "ggq80_routep", "ggq4k_routep", "ggq5k_routep", "ggq6k_routep", "ggiq4xs_routep",
];

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    let have_glslc = Command::new(&glslc).arg("--version").output().is_ok_and(|o| o.status.success());
    let prebuilt = Path::new("shaders/prebuilt");
    let mut table = String::from("pub static SHADERS: &[(&str, &[u8])] = &[\n");
    for k in KERNELS {
        let spv = out.join(format!("{k}.spv"));
        if have_glslc {
            let o = Command::new(&glslc)
                .args(["-fshader-stage=compute", "--target-env=vulkan1.3", "-O", &format!("-DKERNEL_{k}"), "-o"])
                .arg(&spv)
                .arg("shaders/kernels.comp")
                .output()
                .unwrap_or_else(|e| panic!("can't run {glslc}: {e}"));
            if !o.status.success() {
                panic!("glslc failed on kernel {k}:\n{}", String::from_utf8_lossy(&o.stderr));
            }
            let fresh = std::fs::read(&spv).unwrap();
            if std::fs::read(prebuilt.join(format!("{k}.spv"))).ok().as_deref() != Some(&fresh[..]) {
                println!("cargo:warning=shaders/prebuilt/{k}.spv is out of date; run shaders/refresh-prebuilt.sh");
            }
        } else {
            let src = prebuilt.join(format!("{k}.spv"));
            std::fs::copy(&src, &spv).unwrap_or_else(|e| panic!("no glslc and no {}: {e}", src.display()));
        }
        table += &format!("    (\"{k}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{k}.spv\"))),\n");
    }
    table += "];\n";
    std::fs::write(out.join("shaders.rs"), table).unwrap();
}
