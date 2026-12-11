//! Public ledger-tracked CPU operator APIs.
//!
//! Each operator separates:
//! 1. Input validation (`mnemosyne_core` shapes, strides, dtypes, devices, parameters).
//! 2. Ledger-first output allocation via [`Tensor::from_f32_writer`].
//! 3. Dispatch to pure scalar reference kernels in [`crate::kernels::scalar`].

use std::sync::Arc;

use mnemosyne_core::{MemoryCategory, MemoryLedger, Result, Shape, Tensor};

use crate::dispatch::{
    add_with_config_into, get_execution_config, linear_with_config_into, matmul_with_config_into,
    matvec_with_config_into, mul_with_config_into, rmsnorm_with_config_into,
    softmax_with_config_into,
};
use crate::kernels::scalar::{
    self, RopeConfig, RopePositions, ensure_cpu_f32, validate_binary, validate_embedding_lookup,
    validate_linear, validate_matmul, validate_matvec, validate_repeat_kv, validate_rmsnorm,
    validate_rope, validate_sdpa, validate_softmax,
};

/// Elementwise addition (`lhs + rhs`) with right-aligned broadcasting.
pub fn add(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_binary(lhs, rhs, "add")?;
    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        add_with_config_into(lhs, rhs, out, get_execution_config())
    })
}

/// Elementwise multiplication (`lhs * rhs`) with right-aligned broadcasting.
pub fn mul(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_binary(lhs, rhs, "mul")?;
    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        mul_with_config_into(lhs, rhs, out, get_execution_config())
    })
}

/// Elementwise subtraction (`lhs - rhs`) with right-aligned broadcasting.
pub fn sub(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_binary(lhs, rhs, "sub")?;
    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        scalar::sub_into(lhs, rhs, out)
    })
}

/// Elementwise division (`lhs / rhs`) with right-aligned broadcasting.
pub fn div(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_binary(lhs, rhs, "div")?;
    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        scalar::div_into(lhs, rhs, out)
    })
}

/// Elementwise scaling (`input * factor`).
pub fn scale(
    input: &Tensor,
    factor: f32,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let _ = ensure_cpu_f32(input, "scale")?;
    Tensor::from_f32_writer(input.shape().clone(), category, ledger, |out| {
        scalar::scale_into(input, factor, out)
    })
}

/// Elementwise `SiLU` activation (`x * sigmoid(x)`).
pub fn silu(
    input: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let _ = ensure_cpu_f32(input, "silu")?;
    Tensor::from_f32_writer(input.shape().clone(), category, ledger, |out| {
        scalar::silu_into(input, out)
    })
}

/// RMS normalization over the final dimension of `input`, with optional 1D `weight`.
pub fn rmsnorm(
    input: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let _ = validate_rmsnorm(input, weight, eps)?;
    Tensor::from_f32_writer(input.shape().clone(), category, ledger, |out| {
        rmsnorm_with_config_into(input, weight, eps, out, get_execution_config())
    })
}

/// Numerically stable softmax along `axis`.
pub fn softmax(
    input: &Tensor,
    axis: usize,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let _ = validate_softmax(input, axis)?;
    Tensor::from_f32_writer(input.shape().clone(), category, ledger, |out| {
        softmax_with_config_into(input, axis, out, get_execution_config())
    })
}

/// Integer-indexed embedding lookup over `weight` (`[vocab_size, hidden_size]`).
pub fn embedding_lookup(
    weight: &Tensor,
    indices: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let out_shape = validate_embedding_lookup(weight, indices)?;
    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        scalar::embedding_lookup_into(weight, indices, out)
    })
}

/// Rotary Position Embeddings (`RoPE`) over `[batch, n_heads, seq_len, head_dim]`.
pub fn rope(
    input: &Tensor,
    positions: RopePositions<'_>,
    config: RopeConfig,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let _ = validate_rope(input, positions, config)?;
    Tensor::from_f32_writer(input.shape().clone(), category, ledger, |out| {
        scalar::rope_into(input, positions, config, out)
    })
}

/// Batched matrix multiplication (`[..., M, K] x [..., K, N] -> [..., M, N]`)
/// with right-aligned batch broadcasting.
pub fn matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_matmul(lhs, rhs)?;
    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        matmul_with_config_into(lhs, rhs, out, get_execution_config())
    })
}

/// Matrix-vector multiplication (`[out_features, in_features] x [in_features] -> [out_features]`).
pub fn matvec(
    weight: &Tensor,
    input: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let (out_features, _in_features) = validate_matvec(weight, input)?;
    Tensor::from_f32_writer(Shape::from([out_features]), category, ledger, |out| {
        matvec_with_config_into(weight, input, out, get_execution_config())
    })
}

/// Linear projection (`[..., in_features] x [out_features, in_features]^T (+ bias)`).
pub fn linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let (out_shape, _out_features, _in_features) = validate_linear(input, weight, bias)?;
    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        linear_with_config_into(input, weight, bias, out, get_execution_config())
    })
}

/// Additive causal attention mask `[1, 1, q_len, kv_len]` (`0.0` allowed, `-inf` masked).
pub fn causal_mask(
    q_len: usize,
    kv_len: usize,
    past_len: usize,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    Tensor::from_f32_writer(
        Shape::from([1, 1, q_len, kv_len]),
        category,
        ledger,
        |out| scalar::causal_mask_into(q_len, kv_len, past_len, out),
    )
}

/// Expands `[batch, n_kv_heads, seq_len, head_dim]` to
/// `[batch, n_kv_heads * n_rep, seq_len, head_dim]` using contiguous head grouping.
/// Returns a zero-copy clone when `n_rep == 1`.
pub fn repeat_kv(
    kv: &Tensor,
    n_rep: usize,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let out_shape = validate_repeat_kv(kv, n_rep)?;
    if n_rep == 1 {
        return Ok(kv.clone());
    }
    Tensor::from_f32_writer(out_shape, category, ledger, |out| {
        scalar::repeat_kv_into(kv, n_rep, out)
    })
}

/// GQA/MHA scaled dot-product attention `[B, H_q, Q, D] x [B, H_kv, K, D] x [B, H_kv, K, D_v]`.
///
/// Directly indexes `kv_head = q_head / (H_q / H_kv)` without allocating an
/// expanded `[B, H_q, K, D]` KV copy, reserving only a single `kv_len`-element
/// scratch score row in [`MemoryLedger`].
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let plan = validate_sdpa(q, k, v, attn_mask, scale)?;
    let scratch_bytes = plan.kv_len.checked_mul(std::mem::size_of::<f32>()).ok_or(
        mnemosyne_core::MnemosyneError::SizeOverflow {
            context: "sdpa scratch bytes",
        },
    )?;
    let mut scores = Vec::new();
    let _scratch_guard = ledger.try_reserve(MemoryCategory::Scratch, scratch_bytes)?;
    scores.try_reserve_exact(plan.kv_len).map_err(|_| {
        mnemosyne_core::MnemosyneError::AllocationFailed {
            requested_bytes: scratch_bytes,
            context: "sdpa scores scratch buffer",
        }
    })?;
    scores.resize(plan.kv_len, 0.0_f32);

    Tensor::from_f32_writer(plan.out_shape, category, ledger, |out| {
        scalar::scaled_dot_product_attention_with_scratch_into(
            q,
            k,
            v,
            attn_mask,
            is_causal,
            past_len,
            scale,
            &mut scores,
            out,
        )
    })
}
