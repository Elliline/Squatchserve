//! The Qwen4 model layout, read from the model's config.json.

use crate::error::{Error, Result};
use crate::json::{self, Value};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet (linear attention with a recurrent state).
    LinearAttention,
    /// Qwen Sparse Attention: full attention over the tokens its indexer picks.
    SparseAttention,
}

/// Everything about the text model that the code depends on. Values are read
/// from config.json and checked against what this implementation supports.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,

    // hyper-connections ("gated residual" streams)
    pub hc_count: usize,
    pub hc_lowrank: usize,

    // Qwen Sparse Attention
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub indexer_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_group: usize,

    // Gated DeltaNet
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub lin_conv_kernel: usize,

    // MoE
    pub num_experts: usize,
    pub experts_per_token: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub norm_topk_prob: bool,

    // n-gram table (PLE)
    pub ple_layers: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_base: u64,
    pub ngram_seed: u64,
    pub ngram_vocab_divisor: u64,
    pub split_ngram_parts: usize,

    // MTP heads (loaded, not used for decoding yet)
    pub mtp_layers: usize,

    pub max_position_embeddings: usize,
    /// FP8 block size of the experts, e.g. [128, 128].
    pub fp8_block: Option<[usize; 2]>,
}

fn req<'a>(o: &'a Value, k: &str) -> Result<&'a Value> {
    o.get(k).ok_or_else(|| Error::model(format!("config.json has no text_config.{k}")))
}
fn req_usize(o: &Value, k: &str) -> Result<usize> {
    req(o, k)?.as_i64().filter(|v| *v >= 0).map(|v| v as usize).ok_or_else(|| Error::model(format!("config {k} is not a whole number")))
}
fn req_f64(o: &Value, k: &str) -> Result<f64> {
    req(o, k)?.as_f64().ok_or_else(|| Error::model(format!("config {k} is not a number")))
}

impl Qwen4Config {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| Error::io(format!("can't read {}/config.json: {e}", dir.display())))?;
        Self::from_json(&text)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let root = json::parse(text).map_err(|e| Error::model(format!("config.json: {e}")))?;
        let model_type = root.get("model_type").and_then(Value::as_str).unwrap_or("");
        if model_type != "qwen4_moe" {
            return Err(Error::model(format!(
                "this engine runs Qwen4 MoE models (model_type \"qwen4_moe\"); config.json says {model_type:?}"
            )));
        }
        let t = req(&root, "text_config")?;
        let num_layers = req_usize(t, "num_hidden_layers")?;
        let kinds = req(t, "layer_types")?.as_array().ok_or_else(|| Error::model("layer_types is not a list"))?;
        let layer_kinds = kinds
            .iter()
            .map(|k| match k.as_str() {
                Some("linear_attention") => Ok(LayerKind::LinearAttention),
                Some("full_attention") | Some("indexed_attention") => Ok(LayerKind::SparseAttention),
                other => Err(Error::model(format!("unsupported layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_kinds.len() != num_layers {
            return Err(Error::model("layer_types doesn't list every layer"));
        }
        let rope = req(t, "rope_parameters")?;
        let rope_type = rope.get("rope_type").and_then(Value::as_str).unwrap_or("default");
        if rope_type != "default" {
            return Err(Error::model(format!("unsupported rope_type {rope_type:?}")));
        }
        let head_dim = req_usize(t, "head_dim")?;
        let partial = rope.get("partial_rotary_factor").and_then(Value::as_f64).unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * partial) as usize;
        let eos = match req(t, "eos_token_id")? {
            Value::Array(a) => a.first().and_then(Value::as_i64),
            v => v.as_i64(),
        }
        .ok_or_else(|| Error::model("bad eos_token_id"))? as u32;
        let ple_layers = req(t, "ple_layer_ids")?
            .as_array()
            .ok_or_else(|| Error::model("ple_layer_ids is not a list"))?
            .iter()
            .map(|v| v.as_i64().filter(|v| *v >= 1).map(|v| v as usize - 1).ok_or_else(|| Error::model("bad ple_layer_ids")))
            .collect::<Result<Vec<_>>>()?;
        // the reference indexes the n-gram layers in sorted order
        let mut ple_layers = ple_layers;
        ple_layers.sort_unstable();
        ple_layers.dedup();
        let act = t.get("hidden_act").and_then(Value::as_str).unwrap_or("silu");
        if act != "silu" {
            return Err(Error::model(format!("unsupported hidden_act {act:?}")));
        }
        // The DeltaNet output norm gates with this activation of z
        // (`Qwen4MoeTextRMSNormGated(activation=config.output_gate_type)`).
        // Only "sigmoid" (Qwen4) is implemented and checked against the reference.
        let gate = t.get("output_gate_type").and_then(Value::as_str).unwrap_or("silu");
        if gate != "sigmoid" {
            return Err(Error::model(format!("unsupported output_gate_type {gate:?} (only \"sigmoid\" is implemented)")));
        }
        if t.get("attention_bias").and_then(Value::as_bool).unwrap_or(false) {
            return Err(Error::model("attention_bias is not supported"));
        }

        let q = root.get("quantization_config").or_else(|| t.get("quantization_config"));
        let fp8_block = match q {
            None => None,
            // mlx-lm's own format (no quant_method, mode "affine"): the loader reads
            // bits and group sizes from the tensors themselves
            Some(q) if q.get("quant_method").is_none() && q.get("mode").and_then(Value::as_str) == Some("affine") => None,
            Some(q) => {
                let method = q.get("quant_method").and_then(Value::as_str).unwrap_or("");
                if method == "modelopt" {
                    // NVIDIA ModelOpt: NVFP4 experts (read per tensor, see
                    // LinearWeight::Nvfp4), everything else bf16 or FP8 tables
                    let algo = q.get("quant_algo").and_then(Value::as_str).unwrap_or("");
                    if algo != "MIXED_PRECISION" && algo != "NVFP4" {
                        return Err(Error::model(format!("unsupported ModelOpt quantization {algo:?} (NVFP4 is supported)")));
                    }
                    // a mixed build may also hold FP8 matrices in Qwen's 128 x 128 block layout
                    // (`weight_scale_inv`); then the config gives their block size
                    match q.get("weight_block_size") {
                        None => None,
                        Some(b) => {
                            let b = b.as_array().filter(|b| b.len() == 2).ok_or_else(|| Error::model("bad weight_block_size"))?;
                            let side = |v: &Value| v.as_i64().filter(|&x| x > 0 && x <= 1 << 20).map(|x| x as usize).ok_or_else(|| Error::model("bad weight_block_size"));
                            Some([side(&b[0])?, side(&b[1])?])
                        }
                    }
                } else {
                    if method != "fp8" {
                        return Err(Error::model(format!("unsupported quantization {method:?} (this build reads Qwen's official FP8 checkpoint or a ModelOpt NVFP4 one)")));
                    }
                    let b = q.get("weight_block_size").and_then(Value::as_array).ok_or_else(|| Error::model("fp8 without weight_block_size"))?;
                    if b.len() != 2 {
                        return Err(Error::model("bad weight_block_size"));
                    }
                    Some([
                        b[0].as_i64().filter(|v| *v > 0 && *v <= 1 << 20).ok_or_else(|| Error::model("bad weight_block_size"))? as usize,
                        b[1].as_i64().filter(|v| *v > 0 && *v <= 1 << 20).ok_or_else(|| Error::model("bad weight_block_size"))? as usize,
                    ])
                }
            }
        };

        let cfg = Qwen4Config {
            hidden_size: req_usize(t, "hidden_size")?,
            num_layers,
            layer_kinds,
            vocab_size: req_usize(t, "vocab_size")?,
            rms_norm_eps: req_f64(t, "rms_norm_eps")? as f32,
            eos_token_id: eos,
            hc_count: req_usize(t, "hc_count")?,
            hc_lowrank: req_usize(t, "hc_lowrank")?,
            num_heads: req_usize(t, "num_attention_heads")?,
            num_kv_heads: req_usize(t, "num_key_value_heads")?,
            head_dim,
            rotary_dim,
            rope_theta: rope.get("rope_theta").and_then(Value::as_f64).ok_or_else(|| Error::model("no rope_theta"))?,
            indexer_heads: req_usize(t, "indexer_n_heads")?,
            indexer_kv_heads: req_usize(t, "indexer_kv_heads")?,
            indexer_head_dim: req_usize(t, "indexer_head_dim")?,
            indexer_budget: req_usize(t, "indexer_budget")?,
            indexer_group: req_usize(t, "indexer_compress_ratio")?,
            lin_k_heads: req_usize(t, "linear_num_key_heads")?,
            lin_v_heads: req_usize(t, "linear_num_value_heads")?,
            lin_k_dim: req_usize(t, "linear_key_head_dim")?,
            lin_v_dim: req_usize(t, "linear_value_head_dim")?,
            lin_conv_kernel: req_usize(t, "linear_conv_kernel_dim")?,
            num_experts: req_usize(t, "num_experts")?,
            experts_per_token: req_usize(t, "num_experts_per_tok")?,
            moe_intermediate: req_usize(t, "moe_intermediate_size")?,
            shared_intermediate: req_usize(t, "shared_expert_intermediate_size")?,
            norm_topk_prob: t.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
            ple_layers,
            ple_embed_dim: req_usize(t, "ple_embed_dim")?,
            ple_conv_kernel: req_usize(t, "ple_conv_kernel_size")?,
            ngram_size: req_usize(t, "ngram_size")?,
            heads_per_ngram: req_usize(t, "heads_per_ngram")?,
            ngram_vocab_base: req_usize(t, "ngram_vocab_size_base")? as u64,
            ngram_seed: t.get("seed").and_then(Value::as_i64).unwrap_or(1234) as u64,
            ngram_vocab_divisor: req_usize(t, "make_ngram_vocab_size_divisible_by")? as u64,
            split_ngram_parts: req_usize(t, "split_ngram_parts")?,
            mtp_layers: t.get("mtp_num_hidden_layers").or_else(|| t.get("num_mtp_layers")).and_then(Value::as_i64).unwrap_or(0).max(0) as usize,
            max_position_embeddings: req_usize(t, "max_position_embeddings")?,
            fp8_block,
        };
        cfg.check()?;
        Ok(cfg)
    }

    fn check(&self) -> Result<()> {
        let bad = |m: &str| Err(Error::model(format!("unsupported Qwen4 layout: {m}")));
        // sizes that are divided by, or have 1 subtracted: never zero
        for (name, v) in [
            ("hidden_size", self.hidden_size),
            ("num_attention_heads", self.num_heads),
            ("num_key_value_heads", self.num_kv_heads),
            ("head_dim", self.head_dim),
            ("linear_num_key_heads", self.lin_k_heads),
            ("linear_num_value_heads", self.lin_v_heads),
            ("linear_key_head_dim", self.lin_k_dim),
            ("linear_value_head_dim", self.lin_v_dim),
            ("linear_conv_kernel_dim", self.lin_conv_kernel),
            ("ple_conv_kernel_size", self.ple_conv_kernel),
            ("ngram_size", self.ngram_size),
            ("heads_per_ngram", self.heads_per_ngram),
            ("hc_count", self.hc_count),
            ("num_experts", self.num_experts),
            ("indexer_n_heads", self.indexer_heads),
            ("indexer_head_dim", self.indexer_head_dim),
            ("vocab_size", self.vocab_size),
            ("num_hidden_layers", self.num_layers),
            ("split_ngram_parts", self.split_ngram_parts),
            ("hc_lowrank", self.hc_lowrank),
            ("moe_intermediate_size", self.moe_intermediate),
            ("shared_expert_intermediate_size", self.shared_intermediate),
            ("ple_embed_dim", self.ple_embed_dim),
        ] {
            if v == 0 {
                return Err(Error::model(format!("unsupported Qwen4 layout: {name} is 0")));
            }
        }
        if self.ngram_vocab_base < 2 || self.ngram_vocab_divisor == 0 {
            return bad("n-gram table sizes");
        }
        if self.ngram_size < 2 {
            return bad("ngram_size below 2");
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return bad("attention heads not a multiple of KV heads");
        }
        if self.lin_v_heads % self.lin_k_heads != 0 {
            return bad("DeltaNet value heads not a multiple of key heads");
        }
        if self.rotary_dim % 2 != 0 || self.rotary_dim > self.head_dim || self.rotary_dim > self.indexer_head_dim {
            return bad("rotary dimension");
        }
        if self.indexer_group == 0 || self.indexer_budget < self.indexer_group {
            return bad("indexer budget smaller than one group");
        }
        if self.indexer_kv_heads != 1 {
            return bad("indexer with more than one key head");
        }
        if self.indexer_group == 0 || self.indexer_budget % self.indexer_group != 0 {
            return bad("indexer budget not a multiple of its group size");
        }
        if self.ple_embed_dim % ((self.ngram_size - 1) * self.heads_per_ngram) != 0 {
            return bad("PLE embedding size");
        }
        if self.experts_per_token > self.num_experts || self.experts_per_token == 0 {
            return bad("experts per token");
        }
        if self.hidden_size % 2 != 0 {
            return bad("hidden size");
        }
        Ok(())
    }

    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }
    pub fn ple_head_dim(&self) -> usize {
        self.ple_embed_dim / self.ngram_heads()
    }
    pub fn hc_hidden(&self) -> usize {
        self.hc_count * self.hidden_size
    }
    pub fn lin_key_dim(&self) -> usize {
        self.lin_k_heads * self.lin_k_dim
    }
    pub fn lin_value_dim(&self) -> usize {
        self.lin_v_heads * self.lin_v_dim
    }
    /// Rotary inverse frequencies, computed exactly as the reference does:
    /// `1.0 / theta ** (arange(0, dim, 2) / dim)` with every step in float32
    /// (a float32 power, then a float32 reciprocal). Computing it in float64
    /// and rounding once differs in the last bit for about half the values,
    /// which matters at long positions (the angle is position × frequency).
    pub fn inv_freq(&self) -> Vec<f32> {
        let theta = self.rope_theta as f32;
        (0..self.rotary_dim / 2)
            .map(|i| {
                let e = (2 * i) as f32 / self.rotary_dim as f32;
                1.0f32 / theta.powf(e)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    /// The reference's inv_freq for Qwen4-35B-A3B (theta 1e7, 64 rotary
    /// dims), as float32 bit patterns read from transformers 5.26.
    const REFERENCE_INV_FREQ_BITS: [u32; 32] = [1065353216, 1058714411, 1052440603, 1046607925, 1040747895, 1034226006, 1028093503, 1022431607, 1016180025, 1009782866, 1003801109, 998282877, 991652109, 985388013, 979567074, 973680130, 967166816, 961044673, 955395298, 949115006, 942726994, 936756289, 931212715, 924590020, 918335681, 912526534, 906612554, 900107852, 893996119, 888359325, 882050190, 875671364];

    #[test]
    fn inv_freq_matches_the_reference_bit_for_bit() {
        let theta = 10_000_000f32;
        let got: Vec<u32> = (0..32).map(|i| (1.0f32 / theta.powf((2 * i) as f32 / 64.0)).to_bits()).collect();
        assert_eq!(got, REFERENCE_INV_FREQ_BITS);
    }
}
