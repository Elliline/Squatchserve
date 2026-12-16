//! Check a GGUF of Qwen4-35B-A3B against the official checkpoint, tensor by
//! tensor: each GGUF tensor is dequantized and compared with what it should
//! hold (cosine similarity and relative error), which tests the decoders and
//! the name mapping together.
//!   ggufmatch <first .gguf part> <official checkpoint folder> [layers, default 0,3,32,40]
use squatchserve_core::gguf::GgufModel;
use squatchserve_core::numerics::fp8_e4m3_to_f32;
use squatchserve_core::safetensors::{Checkpoint, StDtype};

struct G(GgufModel);

impl G {
    fn get(&self, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
        self.0.f32(name).ok()
    }
    fn ty(&self, name: &str) -> String {
        self.0.info(name).map(|t| t.ty.name().to_string()).unwrap_or("-".into())
    }
}

fn hf(ck: &Checkpoint, name: &str, block: [usize; 2]) -> Option<(Vec<usize>, Vec<f32>)> {
    let v = ck.get(name).ok()?;
    let vals: Vec<f32> = match v.dtype {
        StDtype::BF16 | StDtype::F32 => v.to_f32().ok()?,
        StDtype::F8E4M3 => {
            let s = ck.get(&name.replace(".weight", ".weight_scale_inv")).ok()?.to_f32().ok()?;
            let (r, c) = (v.shape[0], v.shape[1]);
            let sc = c.div_ceil(block[1]);
            v.bytes().iter().enumerate().map(|(i, &b)| fp8_e4m3_to_f32(b) * s[(i / c / block[0]) * sc + (i % c) / block[1]]).collect::<Vec<_>>()
                .into_iter().take(r * c).collect()
        }
        _ => return None,
    };
    Some((v.shape.clone(), vals))
}

fn cmp(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut ab, mut aa, mut bb, mut d) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
        d += (x as f64 - y as f64).powi(2);
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30), (d / bb.max(1e-30)).sqrt())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let g = G(GgufModel::open(std::path::Path::new(&a[0])).unwrap_or_else(|e| panic!("{}", e.message)));
    let ck = Checkpoint::open_dir(std::path::Path::new(&a[1])).unwrap_or_else(|e| panic!("{}", e.message));
    let layers: Vec<usize> = a.get(2).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![0, 3, 32, 40]);
    let block = [128, 128];
    // (gguf name, official names concatenated along the first dimension)
    let mut pairs: Vec<(String, Vec<String>)> = vec![
        ("output.weight".into(), vec!["lm_head.weight".into()]),
        ("output_hc_up.weight".into(), vec!["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into()]),
        ("output_hc_down.weight".into(), vec!["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into()]),
        ("output_hc_norm.weight".into(), vec!["model.language_model.hyper_connection_mixer.hc_norm.weight".into()]),
    ];
    for &l in &layers {
        let mtp = l == 40;
        let p = if mtp { "mtp.layers.0".to_string() } else { format!("model.language_model.layers.{l}") };
        let b = format!("blk.{l}");
        let s = |x: &str| vec![format!("{p}.{x}")];
        let mut add = |gg: &str, hfn: Vec<String>| pairs.push((format!("{b}.{gg}"), hfn));
        for (side, hc) in [("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")] {
            add(&format!("hc_{side}_up.weight"), s(&format!("{hc}.input_mix_weight_up.weight")));
            add(&format!("hc_{side}_norm.weight"), s(&format!("{hc}.hc_norm.weight")));
            add(&format!("hc_{side}_down_inject.weight"), vec![format!("{p}.{hc}.input_mix_weight_down.weight"), format!("{p}.{hc}.block_inject_weight.weight")]);
        }
        let la = format!("{p}.linear_attn");
        add("attn_qkv_gate.weight", vec![format!("{la}.in_proj_qkv.weight"), format!("{la}.in_proj_z.weight")]);
        add("ssm_beta_alpha.weight", vec![format!("{la}.in_proj_b.weight"), format!("{la}.in_proj_a.weight")]);
        add("ssm_out.weight", vec![format!("{la}.out_proj.weight")]);
        add("ssm_a", vec![format!("{la}.A_log")]);
        add("ssm_dt.bias", vec![format!("{la}.dt_bias")]);
        add("ssm_norm.weight", vec![format!("{la}.norm.weight")]);
        add("ssm_conv1d.weight", vec![format!("{la}.conv1d.weight")]);
        let sa = format!("{p}.self_attn");
        for (gg, h) in [("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj"), ("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm")] {
            add(&format!("{gg}.weight"), vec![format!("{sa}.{h}.weight")]);
        }
        add("indexer.q_norm.weight", vec![format!("{sa}.indexer.q_layernorm.weight")]);
        add("indexer.k_norm.weight", vec![format!("{sa}.indexer.k_layernorm.weight")]);
        let m = format!("{p}.mlp");
        add("ffn_gate_inp.weight", vec![format!("{m}.gate.weight")]);
        add("ffn_gate_inp_shexp.weight", vec![format!("{m}.shared_expert_gate.weight")]);
        for (gg, h) in [("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")] {
            add(&format!("ffn_{gg}_shexp.weight"), vec![format!("{m}.shared_expert.{h}.weight")]);
        }
        if mtp {
            add("nextn.enorm.weight", vec!["mtp.pre_fc_norm_embedding.weight".into()]);
            add("nextn.hnorm.weight", vec!["mtp.pre_fc_norm_hidden.weight".into()]);
            add("nextn.hc_head_up.weight", vec!["mtp.hyper_connection_mixer.input_mix_weight_up.weight".into()]);
            add("nextn.hc_head_down.weight", vec!["mtp.hyper_connection_mixer.input_mix_weight_down.weight".into()]);
            add("nextn.hc_head_norm.weight", vec!["mtp.hyper_connection_mixer.hc_norm.weight".into()]);
        }
    }
    println!("| gguf | type | official | cosine | rel. error | note |\n|---|---|---|---|---|---|");
    for (gname, hnames) in &pairs {
        let Some((gs, gv)) = g.get(gname) else { continue };
        let mut hv = Vec::new();
        let mut ok = true;
        for h in hnames {
            match hf(&ck, h, block) {
                Some((_, v)) => hv.extend(v),
                None => ok = false,
            }
        }
        if !ok {
            continue;
        }
        let mut note = String::new();
        if gv.len() != hv.len() {
            println!("| {gname} | {} | {} | - | - | sizes differ: {gs:?} vs {} values |", g.ty(gname), hnames.join(" + "), hv.len());
            continue;
        }
        let (c, e) = cmp(&gv, &hv);
        // other relations a converter might use
        if c < 0.9 {
            let shifted: Vec<f32> = gv.iter().map(|x| x - 1.0).collect();
            let (c1, e1) = cmp(&shifted, &hv);
            let neg_exp: Vec<f32> = hv.iter().map(|x| -x.exp()).collect();
            let (c2, e2) = cmp(&gv, &neg_exp);
            if hnames.len() == 2 {
                let n0 = hf(&ck, &hnames[0], block).unwrap().1.len();
                let mut sw = gv[gv.len() - n0..].to_vec();
                let _ = &mut sw;
                let mut sw2 = gv[hv.len() - n0..].to_vec();
                sw2.extend_from_slice(&gv[..hv.len() - n0]);
                let (c3, _) = cmp(&sw2, &hv);
                note = format!("minus 1: {c1:.5}/{e1:.4}; vs -exp: {c2:.5}/{e2:.4}; parts swapped: {c3:.5}");
            } else {
                note = format!("minus 1: {c1:.5}/{e1:.4}; vs -exp: {c2:.5}/{e2:.4}");
            }
        }
        println!("| {gname} | {} | {} | {c:.5} | {e:.4} | {note} |", g.ty(gname), hnames.join(" + "));
    }
    // experts: a few of each layer
    for &l in &layers {
        let p = if l == 40 { "mtp.layers.0".to_string() } else { format!("model.language_model.layers.{l}") };
        for (gg, h) in [("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")] {
            let gname = format!("blk.{l}.ffn_{gg}_exps.weight");
            let Some((gs, gv)) = g.get(&gname) else { continue };
            let per = gv.len() / gs[0];
            for e in [0usize, 77, 255] {
                let Some((_, hv)) = hf(&ck, &format!("{p}.mlp.experts.{e}.{h}.weight"), block) else { continue };
                let (c, er) = cmp(&gv[e * per..(e + 1) * per], &hv);
                println!("| {gname}[{e}] | {} | {p}.mlp.experts.{e}.{h} | {c:.5} | {er:.4} | |", g.ty(&gname));
            }
        }
    }
}
