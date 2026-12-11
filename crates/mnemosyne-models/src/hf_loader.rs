//! Hugging Face `config.json` parser and `TransformerModel` weight loader.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::RopeConfig;
use mnemosyne_nn::{
    DecoderLayer, Embedding, GroupedQueryAttention, Linear, ModelArchitecture, RmsNorm, SwiGluMlp,
    TransformerConfig, TransformerModel,
};
use serde::Deserialize;

use crate::safetensors::SafetensorsArchive;

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosTokenSpec {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenSpec {
    fn into_vec(self) -> Vec<i32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multiple(ids) => ids,
        }
    }
}

#[derive(Debug, Deserialize)]
struct HfConfigJson {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    rope_theta: Option<f32>,
    max_position_embeddings: usize,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    bos_token_id: Option<i32>,
    eos_token_id: Option<EosTokenSpec>,
}

#[derive(Debug, Deserialize)]
struct HfGenerationConfigJson {
    bos_token_id: Option<i32>,
    eos_token_id: Option<EosTokenSpec>,
}

/// Telemetry returned when loading a pretrained model from disk.
#[derive(Debug, Clone)]
pub struct ModelLoadStats {
    /// Elapsed wall-clock load time (header parsing + weight streaming + `BF16`/`F16` upcast).
    pub elapsed: Duration,
    /// Number of distinct weight tensors loaded.
    pub tensors_loaded: usize,
    /// Total `MemoryCategory::Weights` bytes reserved in `MemoryLedger`.
    pub weights_bytes: usize,
    /// Whether `lm_head` shared storage with `embed_tokens`.
    pub tied_embeddings: bool,
}

/// Loaded pretrained model together with load diagnostics.
#[derive(Debug)]
pub struct LoadedModel {
    /// Ready-to-run explicit Rust Transformer.
    pub model: TransformerModel,
    /// Load timing and memory diagnostics.
    pub stats: ModelLoadStats,
}

/// Parses `config.json` (and optional `generation_config.json`) in `model_dir`
/// into a validated [`TransformerConfig`].
pub fn parse_hf_config(model_dir: &Path) -> Result<TransformerConfig> {
    let cfg_path = model_dir.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path).map_err(|e| MnemosyneError::InvalidParameter {
        name: "config_json",
        reason: format!("failed to read {}: {e}", cfg_path.display()),
    })?;
    let parsed: HfConfigJson =
        serde_json::from_str(&raw).map_err(|e| MnemosyneError::InvalidParameter {
            name: "config_json",
            reason: format!("failed to parse {}: {e}", cfg_path.display()),
        })?;

    let architecture = match parsed.model_type.as_str() {
        "llama" => ModelArchitecture::Llama,
        "qwen2" => ModelArchitecture::Qwen2,
        other => {
            return Err(MnemosyneError::InvalidParameter {
                name: "model_type",
                reason: format!(
                    "unsupported Hugging Face model_type `{other}` (expected llama or qwen2)"
                ),
            });
        }
    };

    let n_kv_heads = parsed
        .num_key_value_heads
        .unwrap_or(parsed.num_attention_heads);
    let head_dim = parsed.head_dim.unwrap_or_else(|| {
        parsed
            .hidden_size
            .checked_div(parsed.num_attention_heads)
            .unwrap_or(0)
    });

    let mut bos_token_id = parsed.bos_token_id;
    let mut eos_token_ids = parsed
        .eos_token_id
        .map_or_else(Vec::new, EosTokenSpec::into_vec);

    let gen_cfg_path = model_dir.join("generation_config.json");
    if gen_cfg_path.is_file()
        && let Ok(gen_raw) = std::fs::read_to_string(&gen_cfg_path)
        && let Ok(gen_parsed) = serde_json::from_str::<HfGenerationConfigJson>(&gen_raw)
    {
        if bos_token_id.is_none() {
            bos_token_id = gen_parsed.bos_token_id;
        }
        if let Some(eos) = gen_parsed.eos_token_id {
            for id in eos.into_vec() {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
    }

    let attention_bias = parsed
        .attention_bias
        .unwrap_or(matches!(architecture, ModelArchitecture::Qwen2));

    let cfg = TransformerConfig {
        architecture,
        vocab_size: parsed.vocab_size,
        hidden_size: parsed.hidden_size,
        intermediate_size: parsed.intermediate_size,
        num_hidden_layers: parsed.num_hidden_layers,
        num_attention_heads: parsed.num_attention_heads,
        num_key_value_heads: n_kv_heads,
        head_dim,
        rms_norm_eps: parsed.rms_norm_eps,
        rope_theta: parsed.rope_theta.unwrap_or(10_000.0),
        max_position_embeddings: parsed.max_position_embeddings,
        tie_word_embeddings: parsed.tie_word_embeddings.unwrap_or(false),
        attention_bias,
        bos_token_id,
        eos_token_ids,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn load_checked(
    archive: &SafetensorsArchive,
    name: &str,
    expected_shape: &[usize],
    ledger: &Arc<MemoryLedger>,
    count: &mut usize,
) -> Result<Tensor> {
    let t = archive.load_f32_tensor(name, MemoryCategory::Weights, ledger)?;
    if t.shape().dims() != expected_shape {
        return Err(MnemosyneError::IncompatibleShape {
            from: t.shape().dims().to_vec(),
            to: expected_shape.to_vec(),
            reason: format!("weight `{name}` shape mismatch"),
        });
    }
    *count += 1;
    Ok(t)
}

fn load_optional_bias(
    archive: &SafetensorsArchive,
    name: &str,
    len: usize,
    ledger: &Arc<MemoryLedger>,
    count: &mut usize,
) -> Result<Option<Tensor>> {
    if !archive.contains(name) {
        return Ok(None);
    }
    Ok(Some(load_checked(archive, name, &[len], ledger, count)?))
}

/// Loads `config.json` and `.safetensors` weights from `model_dir` into
/// [`TransformerModel`], tracking all weights in `ledger`.
#[allow(clippy::too_many_lines)]
pub fn load_hf_llama_or_qwen2(model_dir: &Path, ledger: &Arc<MemoryLedger>) -> Result<LoadedModel> {
    let t0 = Instant::now();
    let cfg = parse_hf_config(model_dir)?;
    let archive = SafetensorsArchive::open_dir(model_dir)?;
    let mut tensors_loaded = 0_usize;

    let embed_w = load_checked(
        &archive,
        "model.embed_tokens.weight",
        &[cfg.vocab_size, cfg.hidden_size],
        ledger,
        &mut tensors_loaded,
    )?;
    let embed_tokens = Embedding::new(embed_w.clone())?;
    let norm = RmsNorm::new(
        load_checked(
            &archive,
            "model.norm.weight",
            &[cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?,
        cfg.rms_norm_eps,
    )?;

    let lm_head_w = if cfg.tie_word_embeddings && !archive.contains("lm_head.weight") {
        embed_w
    } else if archive.contains("lm_head.weight") {
        load_checked(
            &archive,
            "lm_head.weight",
            &[cfg.vocab_size, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?
    } else {
        embed_w
    };
    let lm_head = Linear::new(lm_head_w, None)?;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let rope_config = RopeConfig::split_half(cfg.head_dim, cfg.rope_theta);

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for idx in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{idx}");
        let in_norm = RmsNorm::new(
            load_checked(
                &archive,
                &format!("{p}.input_layernorm.weight"),
                &[cfg.hidden_size],
                ledger,
                &mut tensors_loaded,
            )?,
            cfg.rms_norm_eps,
        )?;

        let q_w = load_checked(
            &archive,
            &format!("{p}.self_attn.q_proj.weight"),
            &[q_dim, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?;
        let q_b = load_optional_bias(
            &archive,
            &format!("{p}.self_attn.q_proj.bias"),
            q_dim,
            ledger,
            &mut tensors_loaded,
        )?;
        let k_w = load_checked(
            &archive,
            &format!("{p}.self_attn.k_proj.weight"),
            &[kv_dim, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?;
        let k_b = load_optional_bias(
            &archive,
            &format!("{p}.self_attn.k_proj.bias"),
            kv_dim,
            ledger,
            &mut tensors_loaded,
        )?;
        let v_w = load_checked(
            &archive,
            &format!("{p}.self_attn.v_proj.weight"),
            &[kv_dim, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?;
        let v_b = load_optional_bias(
            &archive,
            &format!("{p}.self_attn.v_proj.bias"),
            kv_dim,
            ledger,
            &mut tensors_loaded,
        )?;
        let o_w = load_checked(
            &archive,
            &format!("{p}.self_attn.o_proj.weight"),
            &[cfg.hidden_size, q_dim],
            ledger,
            &mut tensors_loaded,
        )?;
        let o_b = load_optional_bias(
            &archive,
            &format!("{p}.self_attn.o_proj.bias"),
            cfg.hidden_size,
            ledger,
            &mut tensors_loaded,
        )?;

        let post_norm = RmsNorm::new(
            load_checked(
                &archive,
                &format!("{p}.post_attention_layernorm.weight"),
                &[cfg.hidden_size],
                ledger,
                &mut tensors_loaded,
            )?,
            cfg.rms_norm_eps,
        )?;

        let gate_w = load_checked(
            &archive,
            &format!("{p}.mlp.gate_proj.weight"),
            &[cfg.intermediate_size, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?;
        let up_w = load_checked(
            &archive,
            &format!("{p}.mlp.up_proj.weight"),
            &[cfg.intermediate_size, cfg.hidden_size],
            ledger,
            &mut tensors_loaded,
        )?;
        let down_w = load_checked(
            &archive,
            &format!("{p}.mlp.down_proj.weight"),
            &[cfg.hidden_size, cfg.intermediate_size],
            ledger,
            &mut tensors_loaded,
        )?;

        layers.push(DecoderLayer {
            input_layernorm: in_norm,
            self_attn: GroupedQueryAttention {
                q_proj: Linear::new(q_w, q_b)?,
                k_proj: Linear::new(k_w, k_b)?,
                v_proj: Linear::new(v_w, v_b)?,
                o_proj: Linear::new(o_w, o_b)?,
                n_heads: cfg.num_attention_heads,
                n_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                rope_config,
            },
            post_attention_layernorm: post_norm,
            mlp: SwiGluMlp {
                gate_proj: Linear::new(gate_w, None)?,
                up_proj: Linear::new(up_w, None)?,
                down_proj: Linear::new(down_w, None)?,
            },
        });
    }

    let model = TransformerModel::new(cfg, embed_tokens, layers, norm, lm_head)?;
    let tied_embeddings = model.has_tied_embeddings();
    let weights_bytes = ledger.snapshot()?.weights_bytes;
    let stats = ModelLoadStats {
        elapsed: t0.elapsed(),
        tensors_loaded,
        weights_bytes,
        tied_embeddings,
    };
    Ok(LoadedModel { model, stats })
}
