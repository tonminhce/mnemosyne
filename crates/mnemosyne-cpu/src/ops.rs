//! Public ledger-tracked CPU operator APIs.
//!
//! Each operator separates:
//! 1. Input validation (`mnemosyne_core` shapes, strides, dtypes, devices, parameters).
//! 2. Ledger-first output allocation via [`Tensor::from_f32_writer`].
//! 3. Dispatch to pure scalar reference kernels in [`crate::kernels::scalar`].

use std::sync::Arc;

use mnemosyne_core::{MemoryCategory, MemoryLedger, Result, Shape, Tensor};

use crate::kernels::scalar::{
    self, RopeConfig, RopePositions, ensure_cpu_f32, validate_binary, validate_embedding_lookup,
    validate_matmul, validate_matvec, validate_rmsnorm, validate_rope, validate_softmax,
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
        scalar::add_into(lhs, rhs, out)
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
        scalar::mul_into(lhs, rhs, out)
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
        scalar::rmsnorm_into(input, weight, eps, out)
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
        scalar::softmax_into(input, axis, out)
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

/// Rank-2 matrix multiplication (`[M, K] x [K, N] -> [M, N]`).
///
/// Batched `matmul` (`rank >= 3`) is intentionally deferred to Phase 2B.
pub fn matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    category: MemoryCategory,
    ledger: &Arc<MemoryLedger>,
) -> Result<Tensor> {
    let (m, _k, n) = validate_matmul(lhs, rhs)?;
    Tensor::from_f32_writer(Shape::from([m, n]), category, ledger, |out| {
        scalar::matmul_into(lhs, rhs, out)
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
        scalar::matvec_into(weight, input, out)
    })
}
