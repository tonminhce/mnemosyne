//! Offline integration tests for Phase 5 (`mnemosyne-models`):
//! safetensors streaming (`F32`/`BF16`/`F16`, multi-shard index),
//! Hugging Face `config.json` + Llama/Qwen2 loading, BPE tokenizer roundtrip,
//! deterministic greedy and seeded sampling generation, and `MemoryBudget` RAII cleanup.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError};
use mnemosyne_models::generate::{GenerationConfig, generate_tokens, select_next_token};
use mnemosyne_models::hf_loader::{load_hf_llama_or_qwen2, parse_hf_config};
use mnemosyne_models::safetensors::{SafetensorsArchive, SafetensorsDType};
use mnemosyne_models::tokenizer::TextTokenizer;
use mnemosyne_nn::KvCache;
use serde_json::json;

static DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mnemosyne_phase5_{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let top = (v.to_bits() >> 16) as u16;
        out.extend_from_slice(&top.to_le_bytes());
    }
    out
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn write_safetensors_file(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
    let mut offset = 0_usize;
    let mut header = serde_json::Map::new();
    let mut body = Vec::new();
    for &(name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            name.to_string(),
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, end],
            }),
        );
        body.extend_from_slice(data);
        offset = end;
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let len_le = u64::try_from(header_bytes.len()).unwrap().to_le_bytes();
    let mut full = Vec::with_capacity(8 + header_bytes.len() + body.len());
    full.extend_from_slice(&len_le);
    full.extend_from_slice(&header_bytes);
    full.extend_from_slice(&body);
    fs::write(path, full).expect("write safetensors file");
}

#[test]
fn safetensors_streams_f32_bf16_f16_and_multishard_index() {
    let tmp = TempDir::new("shards");
    // F16 bit patterns: 1.0 = 0x3C00, -2.5 = 0xC100, 0.5 = 0x3800, 0.0 = 0x0000
    let f16_bits: [u16; 4] = [0x3C00, 0xC100, 0x3800, 0x0000];
    let mut f16_raw = Vec::with_capacity(8);
    for bits in f16_bits {
        f16_raw.extend_from_slice(&bits.to_le_bytes());
    }

    let bf16_src = [1.5_f32, -3.25, 0.125, 42.0];
    let f32_src = [0.25_f32, -0.75, 1.25];

    write_safetensors_file(
        &tmp.path().join("model-00001-of-00002.safetensors"),
        &[
            ("tensor_f16", "F16", &[2, 2], &f16_raw),
            ("tensor_bf16", "BF16", &[4], &bf16_bytes(&bf16_src)),
        ],
    );
    write_safetensors_file(
        &tmp.path().join("model-00002-of-00002.safetensors"),
        &[("tensor_f32", "F32", &[3], &f32_bytes(&f32_src))],
    );
    let mut weight_map = BTreeMap::new();
    weight_map.insert("tensor_f16", "model-00001-of-00002.safetensors");
    weight_map.insert("tensor_bf16", "model-00001-of-00002.safetensors");
    weight_map.insert("tensor_f32", "model-00002-of-00002.safetensors");
    fs::write(
        tmp.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let archive = SafetensorsArchive::open_dir(tmp.path()).expect("open sharded safetensors");
    assert_eq!(archive.shard_count(), 2);
    assert_eq!(archive.len(), 3);
    assert_eq!(
        archive.entry("tensor_f16").unwrap().dtype,
        SafetensorsDType::F16
    );
    assert_eq!(
        archive.entry("tensor_bf16").unwrap().dtype,
        SafetensorsDType::BF16
    );
    assert_eq!(
        archive.entry("tensor_f32").unwrap().dtype,
        SafetensorsDType::F32
    );

    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let t16 = archive
        .load_f32_tensor("tensor_f16", MemoryCategory::Weights, &ledger)
        .unwrap();
    let tbf = archive
        .load_f32_tensor("tensor_bf16", MemoryCategory::Weights, &ledger)
        .unwrap();
    let t32 = archive
        .load_f32_tensor("tensor_f32", MemoryCategory::Weights, &ledger)
        .unwrap();

    assert_eq!(t16.to_vec_f32().unwrap(), vec![1.0, -2.5, 0.5, 0.0]);
    assert_eq!(tbf.to_vec_f32().unwrap(), bf16_src);
    assert_eq!(t32.to_vec_f32().unwrap(), f32_src);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, (4 + 4 + 3) * 4);

    drop(t16);
    drop(tbf);
    drop(t32);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn write_synthetic_llama_dir(dir: &Path) -> usize {
    let vocab = 12_usize;
    let hidden = 8_usize;
    let inter = 16_usize;
    let heads = 2_usize;
    let kv_heads = 1_usize;
    let head_dim = 4_usize;
    let layers = 2_usize;

    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "model_type": "llama",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "max_position_embeddings": 32,
            "tie_word_embeddings": true,
            "attention_bias": false,
            "bos_token_id": 1,
            "eos_token_id": [2]
        }))
        .unwrap(),
    )
    .unwrap();

    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec_pretty(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "<s>": 1,
                    "</s>": 2,
                    "the": 3,
                    "capital": 4,
                    "of": 5,
                    "france": 6,
                    "is": 7,
                    "paris": 8,
                    "city": 9,
                    "yes": 10,
                    "no": 11
                }
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let det = |len: usize, salt: usize| -> Vec<u8> {
        let vals: Vec<f32> = (0..len)
            .map(|i| ((((i * 17 + salt) % 73) as f32) - 36.0) * 0.01)
            .collect();
        bf16_bytes(&vals)
    };
    let ones = |len: usize| -> Vec<u8> { bf16_bytes(&vec![1.0_f32; len]) };

    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut total_elems = 0_usize;
    let mut push = |name: String, shape: Vec<usize>, data: Vec<u8>| {
        total_elems += shape.iter().product::<usize>();
        owned.push((name, shape, data));
    };

    push(
        "model.embed_tokens.weight".to_string(),
        vec![vocab, hidden],
        det(vocab * hidden, 3),
    );
    push("model.norm.weight".to_string(), vec![hidden], ones(hidden));
    for l in 0..layers {
        let s = (l + 1) * 19;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        push(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden],
            ones(hidden),
        );
        push(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            vec![q_dim, hidden],
            det(q_dim * hidden, s + 1),
        );
        push(
            format!("model.layers.{l}.self_attn.k_proj.weight"),
            vec![kv_dim, hidden],
            det(kv_dim * hidden, s + 2),
        );
        push(
            format!("model.layers.{l}.self_attn.v_proj.weight"),
            vec![kv_dim, hidden],
            det(kv_dim * hidden, s + 3),
        );
        push(
            format!("model.layers.{l}.self_attn.o_proj.weight"),
            vec![hidden, q_dim],
            det(hidden * q_dim, s + 4),
        );
        push(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
            ones(hidden),
        );
        push(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            vec![inter, hidden],
            det(inter * hidden, s + 5),
        );
        push(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            vec![inter, hidden],
            det(inter * hidden, s + 6),
        );
        push(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            vec![hidden, inter],
            det(hidden * inter, s + 7),
        );
    }

    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, s, d)| (n.as_str(), "BF16", s.as_slice(), d.as_slice()))
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &refs);
    total_elems * 4
}

#[test]
fn synthetic_hf_llama_load_tokenize_generate_and_budget() {
    let tmp = TempDir::new("llama_tiny");
    let expected_weight_bytes = write_synthetic_llama_dir(tmp.path());

    let cfg = parse_hf_config(tmp.path()).expect("parse synthetic config.json");
    assert!(cfg.tie_word_embeddings);
    assert_eq!(cfg.num_hidden_layers, 2);

    // Budget smaller than weights fails cleanly without leaking reservations.
    let tight_ledger = Arc::new(MemoryLedger::new(MemoryBudget::new(
        expected_weight_bytes / 2,
    )));
    let err = load_hf_llama_or_qwen2(tmp.path(), &tight_ledger).unwrap_err();
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(tight_ledger.snapshot().unwrap().total_bytes, 0);

    // Full budget loads cleanly and ties embed_tokens with lm_head without double accounting.
    let ledger = Arc::new(MemoryLedger::new(MemoryBudget::unlimited()));
    let loaded = load_hf_llama_or_qwen2(tmp.path(), &ledger).expect("load synthetic HF model");
    assert!(loaded.stats.tied_embeddings);
    assert_eq!(loaded.stats.weights_bytes, expected_weight_bytes);

    let tok = TextTokenizer::from_model_dir(tmp.path()).expect("load synthetic tokenizer.json");
    let ids = tok.encode("the capital of france is", false).unwrap();
    assert_eq!(ids, vec![3, 4, 5, 6, 7]);
    assert_eq!(tok.decode(&ids, true).unwrap(), "the capital of france is");

    // Greedy generation determinism & KV parity.
    let mut kv1 = KvCache::new(&loaded.model.config, 16, &ledger).unwrap();
    let greedy_cfg = GenerationConfig {
        max_new_tokens: 5,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
        stop_tokens: vec![2],
    };
    let (out1, metrics1) = generate_tokens(
        &loaded.model,
        &tok,
        &mut kv1,
        &ids,
        &greedy_cfg,
        &ledger,
        |_| {},
    )
    .unwrap();
    assert_eq!(metrics1.prompt_tokens, 5);
    assert!(!out1.is_empty() && out1.len() <= 5);

    kv1.reset();
    let (out2, _) = generate_tokens(
        &loaded.model,
        &tok,
        &mut kv1,
        &ids,
        &greedy_cfg,
        &ledger,
        |_| {},
    )
    .unwrap();
    assert_eq!(out1, out2);

    // Stochastic seeded top-k/top-p sampling determinism + token validity.
    kv1.reset();
    let samp_cfg = GenerationConfig {
        max_new_tokens: 4,
        temperature: 0.8,
        top_k: 4,
        top_p: 0.9,
        seed: 777,
        stop_tokens: vec![2],
    };
    let (s1, _) = generate_tokens(
        &loaded.model,
        &tok,
        &mut kv1,
        &ids,
        &samp_cfg,
        &ledger,
        |_| {},
    )
    .unwrap();
    kv1.reset();
    let (s2, _) = generate_tokens(
        &loaded.model,
        &tok,
        &mut kv1,
        &ids,
        &samp_cfg,
        &ledger,
        |_| {},
    )
    .unwrap();
    assert_eq!(s1, s2);
    for &t in &s1 {
        assert!((0..12).contains(&t));
    }

    // Direct select_next_token NaN rejection check.
    let mut state = 1_u64;
    let nan_err = select_next_token(&[0.0, f32::NAN], &greedy_cfg, &mut state).unwrap_err();
    assert!(matches!(nan_err, MnemosyneError::InvalidParameter { .. }));

    drop(kv1);
    drop(loaded);
    assert_eq!(ledger.snapshot().unwrap().total_bytes, 0);
}

#[test]
fn bpe_tokenizer_merges_roundtrip() {
    let tmp = TempDir::new("bpe_merges");
    let tok_path = tmp.path().join("tokenizer.json");
    fs::write(
        &tok_path,
        serde_json::to_vec_pretty(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "vocab": {
                    "<unk>": 0,
                    "t": 1,
                    "h": 2,
                    "e": 3,
                    "th": 4,
                    "the": 5
                },
                "merges": ["t h", "th e"]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let tok = TextTokenizer::from_file(&tok_path).expect("load BPE tokenizer");
    let ids = tok.encode("the", false).unwrap();
    assert_eq!(ids, vec![5]);
    assert_eq!(tok.decode(&ids, true).unwrap(), "the");
}
