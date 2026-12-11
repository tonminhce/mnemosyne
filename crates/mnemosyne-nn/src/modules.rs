//! Explicit decoder-only Transformer neural network modules.

use std::sync::Arc;

use mnemosyne_core::{MemoryCategory, MemoryLedger, MnemosyneError, Result, Tensor};
use mnemosyne_cpu::{
    RopeConfig, RopePositions, ScratchWorkspace, add, embedding_lookup, linear, mul, rmsnorm, rope,
    silu,
};

use crate::config::TransformerConfig;
use crate::kv_cache::{KvCache, LayerKvCache};

/// Token embedding table `[vocab_size, hidden_size]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    /// Embedding weight matrix of shape `[vocab_size, hidden_size]`.
    pub weight: Tensor,
}

impl Embedding {
    /// Creates a new `Embedding` layer wrapping `weight` (`[vocab_size, hidden_size]`).
    pub fn new(weight: Tensor) -> Result<Self> {
        if weight.rank() != 2 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 2,
                actual: weight.rank(),
            });
        }
        Ok(Self { weight })
    }

    /// Performs integer token embedding lookup returning `[..., hidden_size]`.
    pub fn forward(
        &self,
        indices: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        embedding_lookup(&self.weight, indices, category, ledger)
    }
}

/// Root-Mean-Square Layer Normalization (`x * rsqrt(mean(x^2) + eps) * weight`).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    /// Scale vector `[hidden_size]`.
    pub weight: Tensor,
    /// Stability constant $\epsilon > 0$.
    pub eps: f32,
}

impl RmsNorm {
    /// Creates an `RmsNorm` layer.
    pub fn new(weight: Tensor, eps: f32) -> Result<Self> {
        if weight.rank() != 1 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 1,
                actual: weight.rank(),
            });
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "eps",
                reason: format!("RmsNorm eps must be finite and > 0, got {eps}"),
            });
        }
        Ok(Self { weight, eps })
    }

    /// Normalizes `x` over its trailing dimension.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        rmsnorm(x, Some(&self.weight), self.eps, category, ledger)
    }
}

/// Linear projection `x @ weight^T (+ bias)` with `[out_features, in_features]` weights.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight tensor `[out_features, in_features]`.
    pub weight: Tensor,
    /// Optional bias vector `[out_features]`.
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Creates a `Linear` layer validating 2D weight and optional 1D bias.
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        if weight.rank() != 2 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 2,
                actual: weight.rank(),
            });
        }
        let out_features = weight.shape().dims()[0];
        if let Some(ref b) = bias {
            if b.rank() != 1 {
                return Err(MnemosyneError::ShapeRankMismatch {
                    expected: 1,
                    actual: b.rank(),
                });
            }
            if b.shape().dims()[0] != out_features {
                return Err(MnemosyneError::IncompatibleShape {
                    from: b.shape().dims().to_vec(),
                    to: vec![out_features],
                    reason: "linear bias length must match weight out_features".to_string(),
                });
            }
        }
        Ok(Self { weight, bias })
    }

    /// Applies `linear(x, weight, bias)`.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        linear(x, &self.weight, self.bias.as_ref(), category, ledger)
    }
}

/// Gated `SwiGLU` feed-forward network: `down(silu(gate(x)) * up(x))`.
#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    /// Gate projection `[intermediate_size, hidden_size]`.
    pub gate_proj: Linear,
    /// Up projection `[intermediate_size, hidden_size]`.
    pub up_proj: Linear,
    /// Down projection `[hidden_size, intermediate_size]`.
    pub down_proj: Linear,
}

impl SwiGluMlp {
    /// Forward pass through `SwiGLU`.
    pub fn forward(
        &self,
        x: &Tensor,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let gate = self.gate_proj.forward(x, category, ledger)?;
        let gate_act = silu(&gate, category, ledger)?;
        drop(gate);
        let up = self.up_proj.forward(x, category, ledger)?;
        let hidden = mul(&gate_act, &up, category, ledger)?;
        drop(gate_act);
        drop(up);
        self.down_proj.forward(&hidden, category, ledger)
    }
}

/// Multi-head / Grouped-Query Attention with `SplitHalf` `RoPE` and KV cache.
#[derive(Debug, Clone)]
pub struct GroupedQueryAttention {
    /// Query projection `[n_heads * head_dim, hidden_size]`.
    pub q_proj: Linear,
    /// Key projection `[n_kv_heads * head_dim, hidden_size]`.
    pub k_proj: Linear,
    /// Value projection `[n_kv_heads * head_dim, hidden_size]`.
    pub v_proj: Linear,
    /// Output projection `[hidden_size, n_heads * head_dim]`.
    pub o_proj: Linear,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads.
    pub n_kv_heads: usize,
    /// Per-head feature width.
    pub head_dim: usize,
    /// Rotary embedding hyperparameters.
    pub rope_config: RopeConfig,
}

impl GroupedQueryAttention {
    /// Forward pass updating `kv_cache` with newly projected keys/values.
    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let dims = x.shape().dims();
        if dims.len() != 3 || dims[0] != 1 {
            return Err(MnemosyneError::IncompatibleShape {
                from: dims.to_vec(),
                to: vec![
                    1,
                    dims.get(1).copied().unwrap_or(0),
                    dims.get(2).copied().unwrap_or(0),
                ],
                reason: "GroupedQueryAttention expects [1, seq_len, hidden_size]".to_string(),
            });
        }
        let seq_len = dims[1];

        let q_raw = self.q_proj.forward(x, category, ledger)?;
        let k_raw = self.k_proj.forward(x, category, ledger)?;
        let v_raw = self.v_proj.forward(x, category, ledger)?;

        let q_4d = q_raw
            .reshape([1, seq_len, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k_4d = k_raw
            .reshape([1, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v_4d = v_raw
            .reshape([1, seq_len, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?;
        drop(q_raw);
        drop(k_raw);
        drop(v_raw);

        let past_len = kv_cache.seq_len();
        let q_rot = rope(
            &q_4d,
            RopePositions::Offset(past_len),
            self.rope_config,
            category,
            ledger,
        )?;
        let k_rot = rope(
            &k_4d,
            RopePositions::Offset(past_len),
            self.rope_config,
            category,
            ledger,
        )?;
        drop(q_4d);
        drop(k_4d);

        let _ = kv_cache.append(&k_rot, &v_4d)?;
        drop(k_rot);
        drop(v_4d);

        let attn = kv_cache.sdpa_with_scratch(&q_rot, past_len, None, scratch, category, ledger)?;
        drop(q_rot);

        let merged = attn
            .transpose(1, 2)?
            .reshape([1, seq_len, self.n_heads * self.head_dim])?;
        drop(attn);
        self.o_proj.forward(&merged, category, ledger)
    }
}

/// Pre-norm decoder block (`RMSNorm -> GQA + Residual -> RMSNorm -> SwiGLU + Residual`).
#[derive(Debug, Clone)]
pub struct DecoderLayer {
    /// Pre-attention normalization.
    pub input_layernorm: RmsNorm,
    /// Self-attention block.
    pub self_attn: GroupedQueryAttention,
    /// Post-attention / pre-MLP normalization.
    pub post_attention_layernorm: RmsNorm,
    /// Feed-forward MLP block.
    pub mlp: SwiGluMlp,
}

impl DecoderLayer {
    /// Forward pass through one decoder layer.
    pub fn forward(
        &self,
        x: &Tensor,
        kv_cache: &mut LayerKvCache,
        scratch: &mut ScratchWorkspace,
        category: MemoryCategory,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let normed = self.input_layernorm.forward(x, category, ledger)?;
        let attn_out = self
            .self_attn
            .forward(&normed, kv_cache, scratch, category, ledger)?;
        drop(normed);
        let h = add(x, &attn_out, category, ledger)?;
        drop(attn_out);

        let post_norm = self
            .post_attention_layernorm
            .forward(&h, category, ledger)?;
        let mlp_out = self.mlp.forward(&post_norm, category, ledger)?;
        drop(post_norm);
        add(&h, &mlp_out, category, ledger)
    }
}

/// Recorded intermediate tensors for layer-by-layer PyTorch/HF parity checks.
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    /// Output of `embed_tokens` `[1, seq_len, hidden_size]`.
    pub embed_out: Tensor,
    /// Output of each decoder layer `[1, seq_len, hidden_size]`.
    pub layer_outputs: Vec<Tensor>,
    /// Output of final `norm` before `lm_head` `[1, seq_len, hidden_size]`.
    pub final_norm_out: Tensor,
}

/// Complete decoder-only Transformer model.
#[derive(Debug, Clone)]
pub struct TransformerModel {
    /// Model configuration.
    pub config: TransformerConfig,
    /// Token embedding table.
    pub embed_tokens: Embedding,
    /// Stack of `config.num_hidden_layers` decoder layers.
    pub layers: Vec<DecoderLayer>,
    /// Final `RmsNorm` applied prior to `lm_head`.
    pub norm: RmsNorm,
    /// Language model output projection (`lm_head`). May share storage with `embed_tokens`.
    pub lm_head: Linear,
}

impl TransformerModel {
    /// Constructs a `TransformerModel` after validating configuration and layer counts.
    pub fn new(
        config: TransformerConfig,
        embed_tokens: Embedding,
        layers: Vec<DecoderLayer>,
        norm: RmsNorm,
        lm_head: Linear,
    ) -> Result<Self> {
        config.validate()?;
        if layers.len() != config.num_hidden_layers {
            return Err(MnemosyneError::InvalidParameter {
                name: "num_hidden_layers",
                reason: format!(
                    "expected {} decoder layers, got {}",
                    config.num_hidden_layers,
                    layers.len()
                ),
            });
        }
        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    /// Returns `true` when `lm_head` and `embed_tokens` share the exact same `Arc` storage.
    pub fn has_tied_embeddings(&self) -> bool {
        self.embed_tokens
            .weight
            .shares_storage_with(&self.lm_head.weight)
    }

    /// Executes forward pass for `token_ids`, updating `kv_cache`.
    ///
    /// When `last_token_only` is `true`, only the final token position is projected
    /// through `lm_head` (returning `[1, 1, vocab_size]`), avoiding unnecessary
    /// `[seq_len, vocab_size]` compute during autoregressive prompt prefill.
    pub fn forward_tokens(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        record_trace: bool,
        last_token_only: bool,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<(Tensor, Option<ForwardTrace>)> {
        if token_ids.is_empty() {
            return Err(MnemosyneError::InvalidShape {
                reason: "TransformerModel::forward_tokens requires at least 1 token".to_string(),
            });
        }
        if kv_cache.num_layers() != self.layers.len() {
            return Err(MnemosyneError::InvalidParameter {
                name: "kv_cache",
                reason: format!(
                    "KvCache layer count {} does not match model {}",
                    kv_cache.num_layers(),
                    self.layers.len()
                ),
            });
        }

        let seq_len = token_ids.len();
        let ids_tensor = Tensor::from_vec_i32(
            token_ids.to_vec(),
            [1, seq_len],
            MemoryCategory::Activations,
            ledger,
        )?;
        let mut hidden =
            self.embed_tokens
                .forward(&ids_tensor, MemoryCategory::Activations, ledger)?;
        drop(ids_tensor);

        let embed_out = if record_trace {
            Some(hidden.clone())
        } else {
            None
        };
        let mut layer_outputs = if record_trace {
            Vec::with_capacity(self.layers.len())
        } else {
            Vec::new()
        };

        let mut scratch = ScratchWorkspace::new(ledger)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let layer_cache =
                kv_cache
                    .layer_mut(layer_idx)
                    .ok_or(MnemosyneError::InvalidParameter {
                        name: "layer_idx",
                        reason: "missing KvCache layer".to_string(),
                    })?;
            hidden = layer.forward(
                &hidden,
                layer_cache,
                &mut scratch,
                MemoryCategory::Activations,
                ledger,
            )?;
            if record_trace {
                layer_outputs.push(hidden.clone());
            }
        }
        drop(scratch);

        let final_norm = self
            .norm
            .forward(&hidden, MemoryCategory::Activations, ledger)?;
        drop(hidden);

        let trace = embed_out.map(|e| ForwardTrace {
            embed_out: e,
            layer_outputs,
            final_norm_out: final_norm.clone(),
        });

        let head_in = if last_token_only && seq_len > 1 {
            final_norm.narrow(1, seq_len - 1, 1)?
        } else {
            final_norm
        };
        let logits = self
            .lm_head
            .forward(&head_in, MemoryCategory::Activations, ledger)?;
        Ok((logits, trace))
    }

    /// Prefill / forward returning logits `[1, seq_len, vocab_size]` across all prompt positions.
    pub fn forward_prefill_all_logits(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let (logits, _) = self.forward_tokens(token_ids, kv_cache, false, false, ledger)?;
        Ok(logits)
    }

    /// Prefill / decode step returning only the next-token logits vector `[vocab_size]`.
    pub fn forward_next_token_logits(
        &self,
        token_ids: &[i32],
        kv_cache: &mut KvCache,
        ledger: &Arc<MemoryLedger>,
    ) -> Result<Tensor> {
        let (logits_3d, _) = self.forward_tokens(token_ids, kv_cache, false, true, ledger)?;
        logits_3d.reshape([self.config.vocab_size])
    }
}
