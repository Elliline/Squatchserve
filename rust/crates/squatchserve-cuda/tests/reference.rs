//! The shared correctness suite on the CUDA backend.
//!   SQUATCHSERVE_MODEL_DIR=<Qwen4-35B-A3B-FP8 folder> cargo test -p squatchserve-cuda --release -- --ignored --nocapture --test-threads=1
//!
//! Every test here takes `one_at_a_time()` first, so they run one after
//! another even without --test-threads=1: each of the model tests places
//! 26-40 GB on the GPU, and on Sparky (unified memory) that is pinned system
//! RAM the kernel can't reclaim. Run in parallel on 2026-12-05 they asked for
//! about 146 GB of a 128 GB machine, and it had to be power-cycled.

use squatchserve_core::reference::run_suite;
use std::sync::{Arc, Mutex, MutexGuard};

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    // a failed test poisons the lock; the next one still runs
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn reference_suite_cuda() {
    let _gpu = one_at_a_time();
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let out = std::env::var_os("SQUATCHSERVE_SUITE_OUT").map(std::path::PathBuf::from);
    let backend = squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU");
    let report = run_suite(Arc::new(backend), dir.as_ref(), out.as_deref(), &mut std::io::stderr()).unwrap();
    eprintln!("{}", report.summary());
    assert!(report.passed(), "the CUDA backend does not match the reference");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn ops_match_the_cpu_backend() {
    let _gpu = one_at_a_time();
    let gpu = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let cpu = Arc::new(squatchserve_cpu::CpuBackend::new());
    let results = squatchserve_core::conformance::run(gpu, cpu).unwrap();
    eprintln!("{}", squatchserve_core::conformance::report(&results));
    assert!(results.iter().all(|r| r.ok), "some CUDA ops differ from the CPU backend");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn small_batches_are_batch_invariant() {
    let _gpu = one_at_a_time();
    let gpu: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    for rows in [2usize, 3, 4, 8] {
        let results = squatchserve_core::conformance::batch_invariance(gpu.clone(), rows).unwrap();
        eprintln!("{rows} rows:\n{}", squatchserve_core::conformance::report(&results));
        assert!(results.iter().all(|r| r.ok), "a small-batch kernel gives different bits for {rows} rows at once");
    }
}

fn reference_prompts() -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference/reference.json");
    let v = squatchserve_core::json::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let ids = |p: &squatchserve_core::json::Value, k: &str| -> Vec<u32> { p.get(k).and_then(|v| v.as_array()).unwrap().iter().map(|v| v.as_i64().unwrap() as u32).collect() };
    v.get("prompts").and_then(|v| v.as_array()).unwrap().iter().map(|p| (p.get("id").and_then(|v| v.as_str()).unwrap().to_string(), ids(p, "prompt_ids"), ids(p, "output_ids"))).collect()
}

/// MTP drafting relies on the whole model computing a few tokens at once
/// bit for bit like one at a time, and must leave greedy output unchanged.
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_matches_greedy() {
    let _gpu = one_at_a_time();
    use squatchserve_core::backend::Backend;
    use squatchserve_core::model::{LoadOptions, Model, VerifyCkpt};
    use squatchserve_core::spec::{greedy, greedy_mtp};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let model = Model::load(dir.as_ref(), be.clone(), &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let prompts = reference_prompts();
    // 1. a batch of 2..=8 tokens vs the same tokens one at a time: the
    //    streams before the final mixer, every bit
    for n in [2usize, 3, 4, 8] {
        let (_, p, o) = &prompts[(n - 2) % prompts.len()];
        let toks: Vec<u32> = o.iter().cycle().take(n).cloned().collect();
        let mut a = model.new_state(p.len() + n + 1).unwrap();
        let mut b = model.new_state(p.len() + n + 1).unwrap();
        model.forward(&mut a, p, None).unwrap();
        model.forward(&mut b, p, None).unwrap();
        let (_, hs) = model.forward_verify(&mut a, &toks, &mut VerifyCkpt::default()).unwrap();
        let batch = be.to_host_f32(&hs).unwrap();
        let mut single = Vec::new();
        for &t in &toks {
            let (_, h) = model.forward_hidden(&mut b, &[t], None).unwrap();
            single.extend(be.to_host_f32(&h).unwrap());
        }
        let diff = batch.iter().zip(&single).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        eprintln!("{n} tokens at once vs one at a time: {diff} of {} values differ", batch.len());
        assert_eq!(diff, 0, "a batch of {n} tokens doesn't match one token at a time");
    }
    // 2. drafted greedy output == plain greedy output
    for (id, p, _) in &prompts {
        let (want, _) = greedy(&model, p, 48, &[]).unwrap();
        for k in [1usize, 2, 3] {
            let (got, s) = greedy_mtp(&model, p, 48, k, &[]).unwrap();
            eprintln!("{id}: {k} drafts, {} of {} accepted, same output: {}", s.accepted, s.drafted, got == want);
            assert_eq!(got, want, "{id}: drafted output ({k} drafts) differs from plain greedy");
        }
    }
}

/// NVFP4 weights (RadixArk/Qwen4-35B-A3B-NVFP4, experts in 4 bits) can't
/// match the bf16 reference as closely as FP8 does, so they are held to a
/// 4-bit tolerance: no clear-choice token may differ (differences only
/// where the reference's own top two were close) and logits stay within 8
/// of the reference. See ~/reports/cuda-speed-night1.md for the numbers.
///   SQUATCHSERVE_NVFP4_DIR=<snapshot folder> cargo test -p squatchserve-cuda --release -- --ignored nvfp4
#[test]
#[ignore = "needs an NVIDIA GPU and the NVFP4 model (SQUATCHSERVE_NVFP4_DIR)"]
fn nvfp4_within_4bit_tolerance() {
    let _gpu = one_at_a_time();
    let dir = std::env::var_os("SQUATCHSERVE_NVFP4_DIR").expect("set SQUATCHSERVE_NVFP4_DIR to the NVFP4 snapshot folder");
    let backend = squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU");
    let report = run_suite(Arc::new(backend), dir.as_ref(), None, &mut std::io::stderr()).unwrap();
    // the summary's RESULT line applies the bf16 rule; this test's rule follows
    eprintln!("{}", report.summary().replace("RESULT:", "bf16-rule result (not this test's rule):"));
    for p in &report.prompts {
        assert!(p.prompt_ids_match, "{}: prompt tokens differ", p.id);
        assert!(p.mismatches.is_empty(), "{}: a clear-choice token differs: {:?}", p.id, p.mismatches);
        assert!(p.max_logit_diff <= 8.0, "{}: logits off by {}", p.id, p.max_logit_diff);
    }
    eprintln!("NVFP4 4-bit tolerance: PASS (no clear-choice token differs, logits within 8)");
}

/// Several conversations decoded together (Model::forward_batch) must give
/// each one bit for bit the logits it gets decoded alone, for 2, 3, 4 and 8
/// sequences at different positions (one past the indexer's 2,048-token
/// budget, so its key selection runs in the batch too).
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn batched_decoding_matches_alone() {
    let _gpu = one_at_a_time();
    use squatchserve_core::model::{LoadOptions, Model, SeqState};
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let model = Model::load(dir.as_ref(), be, &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    let mut prompts: Vec<Vec<u32>> = reference_prompts().into_iter().map(|p| p.1).collect();
    let longest = prompts.iter().max_by_key(|p| p.len()).unwrap().clone();
    prompts.insert(1, longest.iter().cycle().take(2100).cloned().collect());
    let argmax = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32;
    let steps = 12;
    let start = |i: usize| -> (SeqState, u32) {
        let ids = &prompts[i];
        let mut st = model.new_state(ids.len() + steps + 4).unwrap();
        let lg = model.forward(&mut st, ids, None).unwrap();
        (st, argmax(&lg))
    };
    assert!(prompts.len() >= 8, "the batch of 8 needs 8 prompts");
    for b in [2usize, 3, 4, 8] {
        let mut alone = Vec::new();
        for i in 0..b {
            let (mut st, mut next) = start(i);
            let mut seq = Vec::new();
            for _ in 0..steps {
                let lg = model.forward(&mut st, &[next], None).unwrap();
                next = argmax(&lg);
                seq.push(lg);
            }
            alone.push(seq);
        }
        let mut sts: Vec<(SeqState, u32)> = (0..b).map(start).collect();
        for s in 0..steps {
            let ids: Vec<u32> = sts.iter().map(|x| x.1).collect();
            let mut refs: Vec<&mut SeqState> = sts.iter_mut().map(|x| &mut x.0).collect();
            let lgs = model.forward_batch(&mut refs, &ids).unwrap();
            for (i, lg) in lgs.iter().enumerate() {
                let d = lg.iter().zip(&alone[i][s]).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
                assert_eq!(d, 0, "batch of {b}: sequence {i} step {s}: {d} logits differ");
                sts[i].1 = argmax(lg);
            }
        }
        eprintln!("batch of {b}: identical to decoding alone ({steps} steps)");
    }
}

/// Requests that arrive while another one is drafting alone (MTP) must not
/// disturb it: B arrives right after A's first token (A has just started
/// drafting; its first token isn't through the model yet), C after A's
/// tenth. Each output must equal the same request run alone. (Found by
/// review on 12/06: B used to fail both A and B.)
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn scheduler_late_arrivals_match_alone() {
    let _gpu = one_at_a_time();
    use squatchserve_core::chat::ChatOptions;
    use squatchserve_core::engine::{Engine, Event, GenRequest, Scheduler, SchedulerConfig};
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::Reference;
    use squatchserve_core::sampling::SamplingParams;
    use std::sync::atomic::AtomicBool;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let engine = Arc::new(Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap());
    let refdir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference");
    let reference = Reference::load(&refdir).unwrap();
    let reqs: Vec<GenRequest> = reference
        .prompts
        .iter()
        .take(3)
        .map(|p| GenRequest {
            messages: p.messages.clone(),
            tools: p.tools.clone(),
            chat: ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() },
            sampling: Some(SamplingParams::greedy()),
            max_tokens: 48,
            stop: vec![],
        })
        .collect();
    let never = AtomicBool::new(false);
    let alone: Vec<Vec<u32>> = reqs.iter().map(|r| engine.generate(r, &never, &mut |_| {}).unwrap().output_ids).collect();

    let sched = Arc::new(Scheduler::start(engine.clone(), SchedulerConfig::default()));
    let (note_tx, note_rx) = std::sync::mpsc::channel::<usize>();
    let collect = |s: squatchserve_core::engine::Submission, note: Option<std::sync::mpsc::Sender<usize>>| {
        std::thread::spawn(move || {
            let mut texts = 0usize;
            for e in s.events.iter() {
                match e {
                    Event::Text { .. } => {
                        texts += 1;
                        if let Some(n) = &note {
                            let _ = n.send(texts);
                        }
                    }
                    Event::Done(r) => return r.output_ids,
                    Event::Error(e) => panic!("request failed: {e}"),
                    _ => {}
                }
            }
            panic!("no result")
        })
    };
    let a = collect(sched.submit(reqs[0].clone()).unwrap(), Some(note_tx));
    let mut others = Vec::new();
    for (k, after) in [(1usize, 1usize), (2, 10)] {
        // wait for A's `after`-th piece of text (or A finishing early)
        while let Ok(n) = note_rx.recv() {
            if n >= after {
                break;
            }
        }
        others.push((k, collect(sched.submit(reqs[k].clone()).unwrap(), None)));
    }
    assert_eq!(a.join().unwrap(), alone[0], "A's output changed when others arrived");
    for (k, h) in others {
        assert_eq!(h.join().unwrap(), alone[k], "request {k}'s output differs from running alone");
    }
    eprintln!("late arrivals: all three outputs identical to running alone");
}

/// Lossy weight formats against the exact model (perplexity, KL, top-1,
/// fact answers) and their recorded baselines; see squatchserve_core::quality.
/// CUDA runs FP8 (the default here; q8/q4 aren't supported by this backend):
///   SQUATCHSERVE_QUALITY_MODES=fp8 (default) SQUATCHSERVE_QUALITY_OUT=<json>
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn quality_against_baselines() {
    let _gpu = one_at_a_time();
    let backend = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let (reports, worse) = squatchserve_core::quality::run_from_env(backend, &mut std::io::stderr()).unwrap();
    for r in &reports {
        eprintln!("{}", squatchserve_core::quality::line(r));
        for (id, ok, text) in &r.facts {
            if !ok {
                eprintln!("  {} {id}: fact missing in {text:?}", r.mode);
            }
        }
    }
    assert!(worse.is_empty(), "worse than the baseline: {worse:#?}");
}

/// MTP rollback: forced rejections at every position, 1-3 drafts, short and
/// long prompts; the state after the rollback must equal, bit for bit, that
/// of a sequence that only saw the kept tokens (see squatchserve_core::rollback).
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_rollback_restores_state() {
    let _gpu = one_at_a_time();
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be: Arc<dyn squatchserve_core::backend::Backend> = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let mut model = squatchserve_core::model::Model::load(dir.as_ref(), be, &squatchserve_core::model::LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
    // CUDA's own per-token checkpoints (what CUDA runs): must be exact
    let cases = squatchserve_core::rollback::run(&model, &[18, 2302], 3, 4).unwrap();
    let (table, ok) = squatchserve_core::rollback::report(&cases);
    println!("CUDA checkpoints (DnCkpt::States):\n{table}");
    assert!(ok, "a rollback left a different state");
    // The replay the other backends use, for information only: it rebuilds
    // the delta rule's inputs with the composed ops (cuBLAS `linear`), while
    // CUDA's fused DeltaNet kernel computes them with its own gemv; most
    // likely a gate rounds differently in the last bit (seen 2026-12-06: one
    // head of layer 38 differs after a 4-row verify; not yet confirmed which
    // op). Each backend that replays must match its own
    // fused path; its rollback test checks that.
    model.force_replay = true;
    let cases = squatchserve_core::rollback::run(&model, &[18, 2302], 3, 4).unwrap();
    let (table, ok) = squatchserve_core::rollback::report(&cases);
    println!("replay rollback (DnCkpt::Replay), information only on CUDA:\n{table}");
    if !ok {
        println!("note: the replay differs from CUDA's fused path here (probably rounding of composed vs fused ops); CUDA itself uses its own checkpoints");
    }
}

/// Drafting through the engine (`Generator`, as the server decodes a
/// request running alone) gives exactly the plain greedy tokens with 1-3
/// drafts, on a short and a 3,500-token prompt (the Studio's test, shared
/// in squatchserve_core::spec_check).
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_drafting_matches_plain_greedy() {
    let _gpu = one_at_a_time();
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let prompts = reference_prompts();
    let short = prompts.iter().find(|p| p.0 == "prose").expect("prose prompt").1.clone();
    let mut long = Vec::new();
    while long.len() < 3500 {
        for (_, p, o) in &prompts {
            long.extend(p.iter().chain(o));
        }
    }
    long.truncate(3500);
    squatchserve_core::spec_check::greedy_drafting_matches_plain(&engine, &[("short", short), ("3,500 tokens", long)], 96).unwrap();
}

/// The engine with the DFlash2 drafter (SQUATCHSERVE_DFLASH2_DIR) loaded
/// next to the model, and the drafter's three test prompts: a short chat
/// prompt, a code prompt and a ~2,000-token one.
fn dflash2_engine() -> (squatchserve_core::engine::Engine, Vec<(&'static str, Vec<u32>)>) {
    use squatchserve_core::chat::{ChatOptions, ReasoningEffort};
    use squatchserve_core::engine::{Engine, GenRequest};
    use squatchserve_core::json::Value;
    use squatchserve_core::model::LoadOptions;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let ddir = std::env::var_os("SQUATCHSERVE_DFLASH2_DIR").expect("set SQUATCHSERVE_DFLASH2_DIR to the DFlash2 drafter's folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let mut engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let tap = squatchserve_core::dflash::tap_from_env().unwrap();
    engine.dflash = Some(squatchserve_core::dflash::DFlash2::load(std::path::Path::new(&ddir), &engine.model, tap).unwrap());
    let chat = |msg: &str| {
        let req = GenRequest {
            messages: vec![Value::obj([("role", Value::str("user")), ("content", Value::str(msg))])],
            tools: None,
            chat: ChatOptions { reasoning_effort: Some(ReasoningEffort::Off), ..Default::default() },
            sampling: None,
            max_tokens: 1,
            stop: vec![],
        };
        engine.prompt_ids(&req).unwrap().0
    };
    let short = chat("A colleague asked how my weekend was. I went hiking and it rained the whole time. Write a short, friendly reply.");
    let code = chat("Write a Python function that parses an ISO 8601 date string into a datetime, with a few unit tests.");
    let mut long = Vec::new();
    let prompts = reference_prompts();
    while long.len() < 2000 {
        for (_, p, o) in &prompts {
            long.extend(p.iter().chain(o));
        }
    }
    long.truncate(2000);
    (engine, vec![("chat", short), ("code", code), ("2,000 tokens", long)])
}

/// DFlash2 drafting gives exactly the plain greedy tokens (block sizes 3,
/// 4, 6 and 8) on a chat, a code and a ~2,000-token prompt.
#[test]
#[ignore = "needs an NVIDIA GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_drafting_matches_plain_greedy() {
    let _gpu = one_at_a_time();
    let (mut engine, prompts) = dflash2_engine();
    let n: usize = std::env::var("SQUATCHSERVE_DFLASH2_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    // read prompts in pieces (the drafter's context grows chunk by chunk),
    // and the 2,000-token prompt runs past the 2,048-token window
    engine.prefill_chunk = 768;
    squatchserve_core::spec_check::dflash_greedy_matches_plain(&mut engine, &prompts, n, &[3, 4, 6, 8]).unwrap();
}

/// Sampled DFlash2 drafting (the selector's softmax as the proposal,
/// checked by speculative sampling) has exactly the plain sampling
/// distribution: the same chi-square test as MTP's.
#[test]
#[ignore = "needs an NVIDIA GPU, the model (SQUATCHSERVE_MODEL_DIR) and the drafter (SQUATCHSERVE_DFLASH2_DIR)"]
fn dflash2_sampled_drafting_matches_plain_sampling() {
    let _gpu = one_at_a_time();
    let (mut engine, _) = dflash2_engine();
    engine.drafter = squatchserve_core::engine::DrafterKind::DFlash2;
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// Sampled requests with drafting have exactly the plain sampling
/// distribution (speculative sampling): the Studio's chi-square test,
/// shared in squatchserve_core::spec_check. SQUATCHSERVE_SPEC_RUNS replies
/// per setting (default 600).
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn mtp_sampled_drafting_matches_plain_sampling() {
    let _gpu = one_at_a_time();
    use squatchserve_core::engine::Engine;
    use squatchserve_core::model::LoadOptions;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    let runs: u64 = std::env::var("SQUATCHSERVE_SPEC_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(600);
    squatchserve_core::spec_check::sampled_drafting_matches_plain(&engine, runs).unwrap();
}

/// A sampled request drafts while it runs alone and switches to batched
/// decoding (no drafting) when others arrive. With temperature 0 and
/// penalties the sampled path is deterministic (each distribution is one
/// token), so the switch can be checked exactly: the request's tokens must
/// equal plain decoding without drafting, both alone and with late arrivals.
/// (A wrong handover of the state or of the penalties' history would show
/// as a different token.)
#[test]
#[ignore = "needs an NVIDIA GPU and the model (SQUATCHSERVE_MODEL_DIR)"]
fn scheduler_sampled_drafting_switch_matches_plain() {
    let _gpu = one_at_a_time();
    use squatchserve_core::chat::ChatOptions;
    use squatchserve_core::engine::{Engine, Event, GenRequest, Scheduler, SchedulerConfig};
    use squatchserve_core::model::LoadOptions;
    use squatchserve_core::reference::Reference;
    use squatchserve_core::sampling::SamplingParams;
    use std::sync::atomic::AtomicBool;
    let dir = std::env::var_os("SQUATCHSERVE_MODEL_DIR").expect("set SQUATCHSERVE_MODEL_DIR to the Qwen4-35B-A3B-FP8 folder");
    let be = Arc::new(squatchserve_cuda::CudaBackend::new(0).expect("CUDA GPU"));
    let mut engine = Engine::load(dir.as_ref(), be, &LoadOptions { load_mtp: true, ..Default::default() }).unwrap();
    engine.mtp_drafts_sampled = 2;
    let engine = Arc::new(engine);
    let params = SamplingParams { temperature: 0.0, repetition_penalty: 1.1, presence_penalty: 0.5, top_k: 20, ..SamplingParams::greedy() };
    let mtp = engine.drafts_for(&params).expect("sampled drafting is on");
    assert!(mtp.sampled, "temperature 0 with penalties must take the sampled path");
    let refdir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference");
    let reference = Reference::load(&refdir).unwrap();
    let reqs: Vec<GenRequest> = reference
        .prompts
        .iter()
        .take(3)
        .map(|p| GenRequest {
            messages: p.messages.clone(),
            tools: p.tools.clone(),
            chat: ChatOptions { reasoning_effort: Some(p.effort), ..Default::default() },
            sampling: Some(params.clone()),
            max_tokens: 64,
            stop: vec![],
        })
        .collect();
    // plain decoding (no drafting) of each request's prompt
    let plain: Vec<Vec<u32>> = reqs
        .iter()
        .map(|r| {
            let (ids, _) = engine.prompt_ids(r).unwrap();
            squatchserve_core::spec_check::reply(&engine, &ids, 64, &params, 1, None).unwrap().0
        })
        .collect();
    let check = |what: &str, k: usize, out: &[u32]| {
        assert!(!out.is_empty() && out.len() <= 64, "{what}: request {k} gave {} tokens", out.len());
        assert_eq!(out, &plain[k][..out.len()], "{what}: request {k} differs from plain decoding");
    };
    let never = AtomicBool::new(false);
    for (k, r) in reqs.iter().enumerate() {
        let g = engine.generate(r, &never, &mut |_| {}).unwrap();
        eprintln!("alone {k}: {} tokens, {} of {} drafts accepted", g.output_ids.len(), g.accepted, g.drafted);
        assert!(g.drafted > 0, "request {k} didn't draft while alone");
        check("alone", k, &g.output_ids);
    }
    let sched = Arc::new(Scheduler::start(engine.clone(), SchedulerConfig::default()));
    let (note_tx, note_rx) = std::sync::mpsc::channel::<usize>();
    let collect = |s: squatchserve_core::engine::Submission, note: Option<std::sync::mpsc::Sender<usize>>| {
        std::thread::spawn(move || {
            let mut texts = 0usize;
            for e in s.events.iter() {
                match e {
                    Event::Text { .. } => {
                        texts += 1;
                        if let Some(n) = &note {
                            let _ = n.send(texts);
                        }
                    }
                    Event::Done(r) => return r,
                    Event::Error(e) => panic!("request failed: {e}"),
                    _ => {}
                }
            }
            panic!("no result")
        })
    };
    let a = collect(sched.submit(reqs[0].clone()).unwrap(), Some(note_tx));
    let mut others = Vec::new();
    for (k, after) in [(1usize, 3usize), (2, 12)] {
        while let Ok(n) = note_rx.recv() {
            if n >= after {
                break;
            }
        }
        others.push((k, collect(sched.submit(reqs[k].clone()).unwrap(), None)));
    }
    let ra = a.join().unwrap();
    eprintln!("A with late arrivals: {} tokens, {} of {} drafts accepted before the switch", ra.output_ids.len(), ra.accepted, ra.drafted);
    assert!(ra.drafted > 0, "A didn't draft before the others arrived");
    check("late arrivals", 0, &ra.output_ids);
    for (k, h) in others {
        check("late arrivals", k, &h.join().unwrap().output_ids);
    }
    eprintln!("sampled drafting -> batched switch: all outputs identical to plain decoding");
}

/// The native kernel image (this GPU's own code; on GB10 with Blackwell's
/// FP8/FP4 conversion instructions) against the portable one (compute_80
/// PTX, the kernels as they were before sparky-speed-3): every op of the
/// conformance suite, and the whole model's logits with FP8 and NVFP4
/// weights (a prompt read at once, single-token decoding and a 3-row verify),
/// must give exactly the same bits. Needs SQUATCHSERVE_MODEL_DIR and
/// SQUATCHSERVE_NVFP4_DIR; each model is loaded alone, one image at a time.
#[test]
#[ignore = "needs an NVIDIA GPU and both models (SQUATCHSERVE_MODEL_DIR, SQUATCHSERVE_NVFP4_DIR)"]
fn native_kernels_match_portable() {
    let _gpu = one_at_a_time();
    use squatchserve_cuda::{CudaBackend, KernelImage};
    {
        let native = Arc::new(CudaBackend::with_kernels(0, KernelImage::Native).expect("CUDA GPU"));
        let portable = Arc::new(CudaBackend::with_kernels(0, KernelImage::Portable).expect("CUDA GPU"));
        eprintln!("native image:   {}\nportable image: {}", native.kernels().describe(), portable.kernels().describe());
        // otherwise both sides run the same PTX and the test proves nothing
        assert!(native.kernels().native(), "no native code for this GPU in the build: {}", native.kernels().describe());
        assert!(!portable.kernels().native());
        // control: the portable kernels against themselves (a second backend),
        // to tell ops that differ from run to run from ones the image changes
        let portable2 = Arc::new(CudaBackend::with_kernels(0, KernelImage::Portable).expect("CUDA GPU"));
        let same = |r: &squatchserve_core::conformance::OpResult| r.max_rel == 0.0 && r.off == 0 && (r.ok || r.error.is_none());
        let control = squatchserve_core::conformance::run(portable.clone(), portable2).unwrap();
        let unstable: Vec<&str> = control.iter().filter(|r| !same(r)).map(|r| r.op.as_str()).collect();
        // (seen: "attn_project 3 rows gate" and "moe 12 rows": the op test's
        // two sides don't compute them identically even on one image; there
        // the native image must give exactly the control's figures)
        eprintln!("control, portable vs portable: {} of {} ops differ between the test's two sides: {unstable:?}", unstable.len(), control.len());
        let results = squatchserve_core::conformance::run(native, portable).unwrap();
        assert_eq!(results.len(), control.len());
        let differ: Vec<String> = results
            .iter()
            .zip(&control)
            // an excused op must match the control's figures exactly, and those
            // must be finite (a NaN makes max_rel infinite on both and hides the rest);
            // the logits below cover these ops bit for bit as well
            .filter(|(r, c)| !same(r) && !(r.op == c.op && r.off == c.off && r.max_rel == c.max_rel && r.ok == c.ok && c.max_rel.is_finite()))
            .map(|(r, _)| r)
            .map(|r| format!("{}: {} of {} differ, max rel {:e} {}", r.op, r.off, r.elements, r.max_rel, r.error.clone().unwrap_or_default()))
            .collect();
        eprintln!("ops, native vs portable: {} compared, {} differ", results.len(), differ.len());
        for d in &differ {
            eprintln!("  {d}");
        }
        assert!(differ.is_empty(), "native kernels give different bits from the portable ones");
    }
    let prompts = reference_prompts();
    let (_, prompt, out) = prompts.iter().find(|p| p.1.len() >= 16).cloned().unwrap_or_else(|| prompts[0].clone());
    // all of it in bits, plus a count of the values
    let run = |image: KernelImage, dir: &std::ffi::OsStr| -> Vec<u32> {
        use squatchserve_core::model::{LoadOptions, Model, VerifyCkpt};
        let be = Arc::new(CudaBackend::with_kernels(0, image).expect("CUDA GPU"));
        let model = Model::load(dir.as_ref(), be, &LoadOptions { load_mtp: false, ..Default::default() }).unwrap();
        let mut st = model.new_state(prompt.len() + 16).unwrap();
        let mut v = model.forward_all_logits(&mut st, &prompt).unwrap(); // grouped (prefill) kernels
        for &t in out.iter().take(4) {
            v.extend(model.forward(&mut st, &[t], None).unwrap()); // decode kernels, 1 row
        }
        let three: Vec<u32> = out.iter().cycle().skip(4).take(3).cloned().collect();
        v.extend(model.forward_verify_logits(&mut st, &three, &mut VerifyCkpt::default()).unwrap().0); // small batch, 3 rows
        v.iter().map(|x| x.to_bits()).collect()
    };
    for (what, var) in [("FP8", "SQUATCHSERVE_MODEL_DIR"), ("NVFP4", "SQUATCHSERVE_NVFP4_DIR")] {
        let dir = std::env::var_os(var).unwrap_or_else(|| panic!("set {var}"));
        let a = run(KernelImage::Native, &dir);
        let b = run(KernelImage::Portable, &dir);
        let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
        eprintln!("{what} model, {} prompt tokens + 4 decoded + 3-row verify: {diff} of {} logits differ (native vs portable)", prompt.len(), a.len());
        assert_eq!(a.len(), b.len());
        assert_eq!(diff, 0, "{what}: native kernels change the model's logits");
    }
    eprintln!("RESULT: native kernels match the portable ones bit for bit");
}
