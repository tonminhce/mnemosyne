//! End-to-end `PyTorch` parity, KV-cache equivalence, tied-embedding accounting,
//! and budget-enforcement tests for Phase 4 (`mnemosyne-nn`).

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, KvCache, Linear, ModelArchitecture, RmsNorm,
    SwiGluMlp, TransformerConfig, TransformerModel,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Phase4OracleFixture {
    models: Vec<ModelCase>,
}

#[derive(Debug, Deserialize)]
struct ModelCase {
    name: String,
    config: ConfigSpec,
    weights: WeightsSpec,
    prompt: Vec<i32>,
    trace: TraceSpec,
    prefill_logits: Vec<f32>,
    decode_steps: Vec<DecodeStepSpec>,
}

#[derive(Debug, Deserialize)]
struct ConfigSpec {
    architecture: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: usize,
    tie_word_embeddings: bool,
    attention_bias: bool,
}

#[derive(Debug, Deserialize)]
struct WeightsSpec {
    embed_tokens: Vec<f32>,
    norm: Vec<f32>,
    lm_head: Option<Vec<f32>>,
    layers: Vec<LayerSpec>,
}

#[derive(Debug, Deserialize)]
struct LayerSpec {
    input_layernorm: Vec<f32>,
    post_attention_layernorm: Vec<f32>,
    q_proj_w: Vec<f32>,
    k_proj_w: Vec<f32>,
    v_proj_w: Vec<f32>,
    o_proj_w: Vec<f32>,
    gate_proj_w: Vec<f32>,
    up_proj_w: Vec<f32>,
    down_proj_w: Vec<f32>,
    q_proj_b: Option<Vec<f32>>,
    k_proj_b: Option<Vec<f32>>,
    v_proj_b: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct TraceSpec {
    embed_out: Vec<f32>,
    layer_outputs: Vec<Vec<f32>>,
    final_norm_out: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct DecodeStepSpec {
    input_token: i32,
    logits: Vec<f32>,
    next_token: usize,
}

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("phase4_tiny_transformer_oracle.json")
}

fn build_model(case: &ModelCase, ledger: &Arc<MemoryLedger>) -> TransformerModel {
    let arch = match case.config.architecture.as_str() {
        "llama" => ModelArchitecture::Llama,
        "qwen2" => ModelArchitecture::Qwen2,
        other => panic!("unknown arch: {other}"),
    };
    let cfg = TransformerConfig {
        architecture: arch,
        vocab_size: case.config.vocab_size,
        hidden_size: case.config.hidden_size,
        intermediate_size: case.config.intermediate_size,
        num_hidden_layers: case.config.num_hidden_layers,
        num_attention_heads: case.config.num_attention_heads,
        num_key_value_heads: case.config.num_key_value_heads,
        head_dim: case.config.head_dim,
        rms_norm_eps: case.config.rms_norm_eps,
        rope_theta: case.config.rope_theta,
        max_position_embeddings: case.config.max_position_embeddings,
        tie_word_embeddings: case.config.tie_word_embeddings,
        attention_bias: case.config.attention_bias,
        bos_token_id: None,
        eos_token_ids: Vec::new(),
    };

    let w_vec = |data: &[f32], shape: Vec<usize>| {
        Tensor::from_vec(data.to_vec(), shape, MemoryCategory::Weights, ledger).expect("w")
    };

    let embed_w = w_vec(
        &case.weights.embed_tokens,
        vec![cfg.vocab_size, cfg.hidden_size],
    );
    let embed = Embedding::new(embed_w.clone()).expect("embed");
    let norm = RmsNorm::new(
        w_vec(&case.weights.norm, vec![cfg.hidden_size]),
        cfg.rms_norm_eps,
    )
    .expect("norm");
    let lm_head_w = if cfg.tie_word_embeddings {
        embed_w
    } else {
        w_vec(
            case.weights.lm_head.as_ref().expect("untied lm_head"),
            vec![cfg.vocab_size, cfg.hidden_size],
        )
    };
    let lm_head = Linear::new(lm_head_w, None).expect("lm_head");

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in &case.weights.layers {
        let q_b = l.q_proj_b.as_ref().map(|v| w_vec(v, vec![q_dim]));
        let k_b = l.k_proj_b.as_ref().map(|v| w_vec(v, vec![kv_dim]));
        let v_b = l.v_proj_b.as_ref().map(|v| w_vec(v, vec![kv_dim]));
        layers.push(DecoderLayer {
            input_layernorm: RmsNorm::new(
                w_vec(&l.input_layernorm, vec![cfg.hidden_size]),
                cfg.rms_norm_eps,
            )
            .expect("in_norm"),
            self_attn: GroupedQueryAttention {
                q_proj: Linear::new(w_vec(&l.q_proj_w, vec![q_dim, cfg.hidden_size]), q_b)
                    .expect("q"),
                k_proj: Linear::new(w_vec(&l.k_proj_w, vec![kv_dim, cfg.hidden_size]), k_b)
                    .expect("k"),
                v_proj: Linear::new(w_vec(&l.v_proj_w, vec![kv_dim, cfg.hidden_size]), v_b)
                    .expect("v"),
                o_proj: Linear::new(w_vec(&l.o_proj_w, vec![cfg.hidden_size, q_dim]), None)
                    .expect("o"),
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config: RopeConfig::split_half(cfg.head_dim, cfg.rope_theta),
            },
            post_attention_layernorm: RmsNorm::new(
                w_vec(&l.post_attention_layernorm, vec![cfg.hidden_size]),
                cfg.rms_norm_eps,
            )
            .expect("post_norm"),
            mlp: SwiGluMlp {
                gate_proj: Linear::new(
                    w_vec(&l.gate_proj_w, vec![cfg.intermediate_size, cfg.hidden_size]),
                    None,
                )
                .expect("gate"),
                up_proj: Linear::new(
                    w_vec(&l.up_proj_w, vec![cfg.intermediate_size, cfg.hidden_size]),
                    None,
                )
                .expect("up"),
                down_proj: Linear::new(
                    w_vec(&l.down_proj_w, vec![cfg.hidden_size, cfg.intermediate_size]),
                    None,
                )
                .expect("down"),
            },
        });
    }

    TransformerModel::new(cfg, embed, layers, norm, lm_head).expect("model")
}

fn assert_tensor_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    let mut max_abs = 0.0_f32;
    let mut max_rel = 0.0_f32;
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite(), "{label} [{idx}] non-finite {a}");
        let abs = (a - e).abs();
        let rel = abs / e.abs().max(1e-12);
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(rel);
        assert!(
            abs <= atol || rel <= rtol,
            "{label} [{idx}]: actual={a} vs expected={e} (abs={abs:e}, rel={rel:e})"
        );
    }
    println!("[phase4_parity] {label:<32} max_abs={max_abs:e}  max_rel={max_rel:e}");
}

fn argmax(slice: &[f32]) -> usize {
    slice
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx)
}

fn kl_divergence_from_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let softmax_f64 = |logits: &[f32]| -> Vec<f64> {
        let m = logits
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &x| acc.max(f64::from(x)));
        let exps: Vec<f64> = logits.iter().map(|&x| (f64::from(x) - m).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.into_iter().map(|e| e / sum).collect()
    };
    let p = softmax_f64(p_logits);
    let q = softmax_f64(q_logits);
    p.iter()
        .zip(&q)
        .filter(|(pv, _)| **pv > 0.0)
        .map(|(&pv, &qv)| pv * (pv / qv.max(1e-30)).ln())
        .sum()
}

#[test]
#[allow(clippy::too_many_lines)]
fn pytorch_phase4_tiny_llama_and_qwen2_parity() {
    let raw = fs::read_to_string(fixture_path()).expect("read phase4 fixture");
    let fixture: Phase4OracleFixture = serde_json::from_str(&raw).expect("parse JSON");
    assert_eq!(fixture.models.len(), 2);

    for case in &fixture.models {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let model = build_model(case, &ledger);
        assert_eq!(model.has_tied_embeddings(), case.config.tie_word_embeddings);

        let weight_bytes_before_kv = ledger.snapshot().expect("snap").weights_bytes;
        if case.config.tie_word_embeddings {
            // 128*64*4 = 32_768 B not duplicated for lm_head!
            assert_eq!(model.embed_tokens.weight.storage_ref_count(), 2);
        }

        let mut kv = KvCache::new(&model.config, model.config.max_position_embeddings, &ledger)
            .expect("kv cache");
        assert_eq!(
            ledger.snapshot().expect("snap").weights_bytes,
            weight_bytes_before_kv
        );

        let (prefill_logits, trace_opt) = model
            .forward_tokens(&case.prompt, &mut kv, true, false, &ledger)
            .expect("prefill");
        let trace = trace_opt.expect("trace");
        assert_eq!(kv.current_len(), case.prompt.len());

        assert_tensor_close(
            &trace.embed_out.to_vec_f32().expect("e"),
            &case.trace.embed_out,
            1e-5,
            1e-4,
            &format!("{}/embed_out", case.name),
        );
        for (idx, layer_t) in trace.layer_outputs.iter().enumerate() {
            assert_tensor_close(
                &layer_t.to_vec_f32().expect("l"),
                &case.trace.layer_outputs[idx],
                5e-4,
                5e-4,
                &format!("{}/layer_{idx}_out", case.name),
            );
        }
        assert_tensor_close(
            &trace.final_norm_out.to_vec_f32().expect("fn"),
            &case.trace.final_norm_out,
            5e-4,
            5e-4,
            &format!("{}/final_norm", case.name),
        );

        let prefill_vec = prefill_logits.to_vec_f32().expect("prefill");
        assert_tensor_close(
            &prefill_vec,
            &case.prefill_logits,
            5e-4,
            5e-4,
            &format!("{}/prefill_logits", case.name),
        );

        let vocab = model.config.vocab_size;
        let last_prefill_actual = &prefill_vec[(case.prompt.len() - 1) * vocab..];
        let last_prefill_expected = &case.prefill_logits[(case.prompt.len() - 1) * vocab..];
        assert_eq!(
            argmax(last_prefill_actual),
            argmax(last_prefill_expected),
            "[{}] prefill top-1 mismatch",
            case.name
        );
        let kl = kl_divergence_from_logits(last_prefill_expected, last_prefill_actual);
        assert!(kl < 1e-6, "[{}] prefill KL={kl:e} >= 1e-6", case.name);

        // Compare 4 greedy decode steps against PyTorch AND full-recompute forward!
        let mut seq_so_far = case.prompt.clone();
        for (step_idx, step) in case.decode_steps.iter().enumerate() {
            let step_logits = model
                .forward_next_token_logits(&[step.input_token], &mut kv, &ledger)
                .expect("decode")
                .to_vec_f32()
                .expect("vec");
            assert_tensor_close(
                &step_logits,
                &step.logits,
                5e-4,
                5e-4,
                &format!("{}/decode_{step_idx}", case.name),
            );
            assert_eq!(
                argmax(&step_logits),
                step.next_token,
                "[{}] decode step {step_idx} greedy token mismatch",
                case.name
            );
            let step_kl = kl_divergence_from_logits(&step.logits, &step_logits);
            assert!(
                step_kl < 1e-6,
                "[{}] step {step_idx} KL={step_kl:e}",
                case.name
            );

            // Full-recompute equivalence check against cached decode logits!
            seq_so_far.push(step.input_token);
            let mut fresh_kv =
                KvCache::new(&model.config, model.config.max_position_embeddings, &ledger)
                    .expect("fresh kv");
            let recompute_logits = model
                .forward_next_token_logits(&seq_so_far, &mut fresh_kv, &ledger)
                .expect("recompute")
                .to_vec_f32()
                .expect("rvec");
            assert_tensor_close(
                &step_logits,
                &recompute_logits,
                1e-4,
                1e-4,
                &format!("{}/kv_vs_recompute_{step_idx}", case.name),
            );
        }

        drop(kv);
        drop(prefill_logits);
        drop(trace);
        drop(model);
        assert_eq!(ledger.snapshot().expect("zero").total_bytes, 0);
    }
}

#[test]
fn kv_cache_budget_enforcement_prevents_overcommit() {
    let raw = fs::read_to_string(fixture_path()).expect("read");
    let fixture: Phase4OracleFixture = serde_json::from_str(&raw).expect("parse");
    let case = &fixture.models[0];

    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let model = build_model(case, &ledger);
    let weights_bytes = ledger.snapshot().expect("snap").total_bytes;
    let kv_needed = model.config.kv_cache_bytes(64).expect("kv bytes");
    drop(model);

    // Budget just below weights + kv_needed must reject KvCache allocation without leaking weights.
    let tight_ledger = MemoryLedger::new_shared(MemoryBudget::new(weights_bytes + kv_needed - 4));
    let tight_model = build_model(case, &tight_ledger);
    let err = KvCache::new(&tight_model.config, 64, &tight_ledger)
        .expect_err("KvCache exceeds hard ceiling");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(
        tight_ledger.snapshot().expect("unchanged").total_bytes,
        weights_bytes
    );
}
