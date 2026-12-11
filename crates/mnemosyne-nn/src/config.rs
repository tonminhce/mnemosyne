//! Transformer architecture metadata and validated hyperparameters.

use std::fmt;

use mnemosyne_core::{MnemosyneError, Result};

/// Supported decoder-only Transformer model families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelArchitecture {
    /// Llama / `SmolLM2` family (`tie_word_embeddings` optional, `attention_bias = false`).
    Llama,
    /// Qwen2 / Qwen2.5 family (typically `attention_bias = true` on QKV projections).
    Qwen2,
}

impl fmt::Display for ModelArchitecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Llama => f.write_str("llama"),
            Self::Qwen2 => f.write_str("qwen2"),
        }
    }
}

/// Complete structural hyperparameters for a decoder-only Transformer model.
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    /// Architecture family (`Llama` or `Qwen2`).
    pub architecture: ModelArchitecture,
    /// Vocabulary size (`embed_tokens.shape()[0]`).
    pub vocab_size: usize,
    /// Residual stream dimensionality.
    pub hidden_size: usize,
    /// `SwiGLU` MLP intermediate projection dimensionality.
    pub intermediate_size: usize,
    /// Number of Transformer decoder layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (supports MHA and GQA).
    pub num_key_value_heads: usize,
    /// Dimensionality per attention head (must be even and `>= 2` for `RoPE`).
    pub head_dim: usize,
    /// Epsilon stabilizer for all `RmsNorm` layers.
    pub rms_norm_eps: f32,
    /// Base frequency $\theta$ for `RoPE` (`SplitHalf` convention).
    pub rope_theta: f32,
    /// Maximum supported context window length.
    pub max_position_embeddings: usize,
    /// Whether `lm_head` shares storage with `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Whether Q, K, and V linear projections include additive biases.
    pub attention_bias: bool,
    /// Optional Beginning-Of-Sequence token ID.
    pub bos_token_id: Option<i32>,
    /// Stop / End-Of-Sequence token IDs.
    pub eos_token_ids: Vec<i32>,
}

impl TransformerConfig {
    /// Validates structural invariants before model construction or inference.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("max_position_embeddings", self.max_position_embeddings),
        ] {
            if val == 0 {
                return Err(MnemosyneError::InvalidParameter {
                    name,
                    reason: format!("{name} must be > 0"),
                });
            }
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "num_attention_heads",
                reason: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.head_dim % 2 != 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "head_dim",
                reason: format!("head_dim ({}) must be even for RoPE", self.head_dim),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "rms_norm_eps",
                reason: format!(
                    "rms_norm_eps must be finite and > 0, got {}",
                    self.rms_norm_eps
                ),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "rope_theta",
                reason: format!("rope_theta must be finite and > 0, got {}", self.rope_theta),
            });
        }
        Ok(())
    }

    /// Number of query heads sharing each KV head (`num_attention_heads / num_key_value_heads`).
    pub const fn num_key_value_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Exact byte size required to pre-allocate an FP32 `KvCache` for `max_seq_len` tokens.
    pub fn kv_cache_bytes(&self, max_seq_len: usize) -> Result<usize> {
        let per_layer_kv = self
            .num_key_value_heads
            .checked_mul(max_seq_len)
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(MnemosyneError::SizeOverflow {
                context: "kv_cache_bytes per layer",
            })?;
        per_layer_kv
            .checked_mul(self.num_hidden_layers)
            .ok_or(MnemosyneError::SizeOverflow {
                context: "kv_cache_bytes total",
            })
    }
}
