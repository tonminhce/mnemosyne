//! Portable scalar reference kernels for FP32 tensor operators.
//!
//! Every kernel writes into a caller-provided `&mut [f32]` output slice without
//! allocating temporary data buffers or materializing non-contiguous inputs,
//! enabling both ledger-backed operator execution and isolated kernel-only
//! benchmarking.

use mnemosyne_core::{
    DType, Device, Layout, LayoutOdometer, MnemosyneError, Result, Shape, Strides, Tensor,
    broadcast_shapes,
};

/// Pairing convention for Rotary Position Embeddings (`RoPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RopePairing {
    /// Split-half rotation (`rotate_half`), pairing indices `(j, j + rotary_dim / 2)`
    /// as used by Llama and Qwen architectures.
    SplitHalf,
}

/// Position specification for `RoPE` over a sequence axis.
#[derive(Debug, Clone, Copy)]
pub enum RopePositions<'a> {
    /// Contiguous positions `start_offset, start_offset + 1, ..., start_offset + seq_len - 1`.
    Offset(usize),
    /// Explicit non-negative `I32` position IDs of shape `[seq_len]` or `[batch, seq_len]`.
    Ids(&'a Tensor),
}

/// Hyperparameters for Rotary Position Embeddings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeConfig {
    /// Number of trailing head channels to rotate (must be even, nonzero, and `<= head_dim`).
    pub rotary_dim: usize,
    /// Rotary frequency base $\theta$ (e.g., `10_000.0` or `1_000_000.0`).
    pub base_theta: f32,
    /// Channel pairing convention.
    pub pairing: RopePairing,
}

impl RopeConfig {
    /// Creates a split-half `RoPE` configuration.
    pub const fn split_half(rotary_dim: usize, base_theta: f32) -> Self {
        Self {
            rotary_dim,
            base_theta,
            pairing: RopePairing::SplitHalf,
        }
    }
}

pub(crate) fn ensure_cpu_f32<'a>(tensor: &'a Tensor, op_name: &'static str) -> Result<&'a [f32]> {
    if tensor.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: tensor.device(),
            reason: "CPU scalar kernels only support Device::Cpu",
        });
    }
    if tensor.dtype() != DType::F32 {
        return Err(MnemosyneError::UnsupportedDType {
            dtype: tensor.dtype(),
            operation: op_name,
        });
    }
    tensor.storage().as_cpu()?.as_f32_slice()
}

pub(crate) fn ensure_cpu_i32<'a>(tensor: &'a Tensor, op_name: &'static str) -> Result<&'a [i32]> {
    if tensor.device() != Device::Cpu {
        return Err(MnemosyneError::UnsupportedDevice {
            device: tensor.device(),
            reason: "CPU scalar kernels only support Device::Cpu",
        });
    }
    if tensor.dtype() != DType::I32 {
        return Err(MnemosyneError::DTypeMismatch {
            expected: DType::I32,
            actual: tensor.dtype(),
        });
    }
    let _ = op_name;
    tensor.storage().as_cpu()?.as_i32_slice()
}

fn validate_out_len(out: &[f32], expected: usize, context: &'static str) -> Result<()> {
    if out.len() != expected {
        return Err(MnemosyneError::IncompatibleShape {
            from: vec![out.len()],
            to: vec![expected],
            reason: format!(
                "{context}: output buffer length {} does not match expected {expected}",
                out.len()
            ),
        });
    }
    Ok(())
}

pub(crate) struct ValidatedBinary {
    pub out_shape: Shape,
    pub out_numel: usize,
    pub strides_a: Strides,
    pub strides_b: Strides,
}

pub(crate) fn validate_binary(
    lhs: &Tensor,
    rhs: &Tensor,
    op_name: &'static str,
) -> Result<ValidatedBinary> {
    let _ = ensure_cpu_f32(lhs, op_name)?;
    let _ = ensure_cpu_f32(rhs, op_name)?;
    let out_shape = broadcast_shapes(lhs.shape(), rhs.shape())?;
    let out_numel = out_shape.checked_num_elements()?;
    let strides_a = lhs.layout().broadcast_strides_for(&out_shape)?;
    let strides_b = rhs.layout().broadcast_strides_for(&out_shape)?;
    Ok(ValidatedBinary {
        out_shape,
        out_numel,
        strides_a,
        strides_b,
    })
}

fn binary_into<F>(
    lhs: &Tensor,
    rhs: &Tensor,
    out: &mut [f32],
    op_name: &'static str,
    op: F,
) -> Result<()>
where
    F: Fn(f32, f32) -> f32,
{
    let a = ensure_cpu_f32(lhs, op_name)?;
    let b = ensure_cpu_f32(rhs, op_name)?;
    let plan = validate_binary(lhs, rhs, op_name)?;
    validate_out_len(out, plan.out_numel, op_name)?;

    if plan.out_numel == 0 {
        return Ok(());
    }

    if lhs.is_contiguous() && rhs.is_contiguous() && lhs.shape() == rhs.shape() {
        let a_slice = &a[lhs.storage_offset()..lhs.storage_offset() + plan.out_numel];
        let b_slice = &b[rhs.storage_offset()..rhs.storage_offset() + plan.out_numel];
        for ((dst, &va), &vb) in out.iter_mut().zip(a_slice).zip(b_slice) {
            *dst = op(va, vb);
        }
        return Ok(());
    }

    let out_dims = plan.out_shape.dims();
    let sa = plan.strides_a.as_slice();
    let sb = plan.strides_b.as_slice();
    let mut off_a = lhs.storage_offset();
    let mut off_b = rhs.storage_offset();
    let mut odometer = LayoutOdometer::new(out_dims.len());

    for dst in out.iter_mut() {
        *dst = op(a[off_a], b[off_b]);
        let _ = odometer.advance_pair(out_dims, sa, &mut off_a, sb, &mut off_b);
    }

    Ok(())
}

/// Scalar elementwise addition (`lhs + rhs`) with right-aligned broadcasting into `out`.
pub fn add_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    binary_into(lhs, rhs, out, "add", |x, y| x + y)
}

/// Scalar elementwise multiplication (`lhs * rhs`) with right-aligned broadcasting into `out`.
pub fn mul_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    binary_into(lhs, rhs, out, "mul", |x, y| x * y)
}

/// Scalar elementwise subtraction (`lhs - rhs`) with right-aligned broadcasting into `out`.
pub fn sub_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    binary_into(lhs, rhs, out, "sub", |x, y| x - y)
}

/// Scalar elementwise division (`lhs / rhs`) with right-aligned broadcasting into `out`.
pub fn div_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    binary_into(lhs, rhs, out, "div", |x, y| x / y)
}

/// Scalar elementwise scaling (`input * factor`), writing contiguous row-major output into `out`.
pub fn scale_into(input: &Tensor, factor: f32, out: &mut [f32]) -> Result<()> {
    let src = ensure_cpu_f32(input, "scale")?;
    let numel = input.numel();
    validate_out_len(out, numel, "scale")?;
    if numel == 0 {
        return Ok(());
    }

    if input.is_contiguous() {
        let off = input.storage_offset();
        for (dst, &v) in out.iter_mut().zip(&src[off..off + numel]) {
            *dst = v * factor;
        }
        return Ok(());
    }

    let dims = input.shape().dims();
    let strides = input.strides().as_slice();
    let mut off = input.storage_offset();
    let mut odometer = LayoutOdometer::new(dims.len());
    for dst in out.iter_mut() {
        *dst = src[off] * factor;
        let _ = odometer.advance(dims, strides, &mut off);
    }
    Ok(())
}

/// Numerically stable scalar `SiLU` activation (`x * sigmoid(x)`).
///
/// Uses a two-branch formulation matching `PyTorch` `F.silu`:
/// - `x.is_nan()` -> `NaN`
/// - `x >= 0.0` -> `x / (1.0 + (-x).exp())` (`+inf` -> `+inf`)
/// - `x < 0.0` -> `let ex = x.exp(); x * (ex / (1.0 + ex))` (`-inf` -> `NaN`, `-1000.0` -> `-0.0`)
#[inline]
pub fn silu_f32(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else if x >= 0.0 {
        x / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        x * (ex / (1.0 + ex))
    }
}

/// Scalar elementwise `SiLU` activation writing contiguous row-major output into `out`.
pub fn silu_into(input: &Tensor, out: &mut [f32]) -> Result<()> {
    let src = ensure_cpu_f32(input, "silu")?;
    let numel = input.numel();
    validate_out_len(out, numel, "silu")?;
    if numel == 0 {
        return Ok(());
    }

    if input.is_contiguous() {
        let off = input.storage_offset();
        for (dst, &v) in out.iter_mut().zip(&src[off..off + numel]) {
            *dst = silu_f32(v);
        }
        return Ok(());
    }

    let dims = input.shape().dims();
    let strides = input.strides().as_slice();
    let mut off = input.storage_offset();
    let mut odometer = LayoutOdometer::new(dims.len());
    for dst in out.iter_mut() {
        *dst = silu_f32(src[off]);
        let _ = odometer.advance(dims, strides, &mut off);
    }
    Ok(())
}

pub(crate) fn validate_rmsnorm(
    input: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
) -> Result<(usize, usize)> {
    let _ = ensure_cpu_f32(input, "rmsnorm")?;
    let rank = input.rank();
    if rank == 0 {
        return Err(MnemosyneError::InvalidShape {
            reason: "rmsnorm requires tensor rank >= 1".to_string(),
        });
    }
    let last_dim = input.shape().dims()[rank - 1];
    if last_dim == 0 {
        return Err(MnemosyneError::InvalidShape {
            reason: "rmsnorm normalized final dimension must be > 0".to_string(),
        });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(MnemosyneError::InvalidParameter {
            name: "eps",
            reason: format!("rmsnorm eps must be finite and > 0, got {eps}"),
        });
    }
    if let Some(w) = weight {
        let _ = ensure_cpu_f32(w, "rmsnorm")?;
        if w.rank() != 1 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 1,
                actual: w.rank(),
            });
        }
        let w_len = w.shape().dims()[0];
        if w_len != last_dim {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![w_len],
                to: vec![last_dim],
                reason: format!("rmsnorm weight length {w_len} must match final dim {last_dim}"),
            });
        }
    }
    Ok((input.numel(), last_dim))
}

/// Scalar RMS normalization over the final dimension of `input`, writing into `out`.
///
/// Accumulates mean-square in `f32` (`inv_rms = 1 / sqrt(mean(x^2) + eps)`)
/// and optionally multiplies by 1D `weight`.
#[allow(clippy::cast_precision_loss)]
pub fn rmsnorm_into(
    input: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    let src = ensure_cpu_f32(input, "rmsnorm")?;
    let (numel, last_dim) = validate_rmsnorm(input, weight, eps)?;
    validate_out_len(out, numel, "rmsnorm")?;
    if numel == 0 {
        return Ok(());
    }

    let w_slice = match weight {
        Some(w) => Some(ensure_cpu_f32(w, "rmsnorm")?),
        None => None,
    };
    let w_off = weight.map_or(0, Tensor::storage_offset);
    let w_stride = weight.map_or(0, |w| w.strides().as_slice()[0]);
    let outer_count = numel / last_dim;
    let inv_dim = 1.0_f32 / (last_dim as f32);

    if input.is_contiguous() && weight.is_none_or(Tensor::is_contiguous) {
        let in_off = input.storage_offset();
        for outer_idx in 0..outer_count {
            let base = outer_idx * last_dim;
            let x_row = &src[in_off + base..in_off + base + last_dim];
            let out_row = &mut out[base..base + last_dim];

            let mut sum_sq = 0.0_f32;
            for &x in x_row {
                sum_sq += x * x;
            }
            let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();

            if let Some(w) = w_slice {
                let w_row = &w[w_off..w_off + last_dim];
                for ((dst, &x), &gamma) in out_row.iter_mut().zip(x_row).zip(w_row) {
                    *dst = x * inv_rms * gamma;
                }
            } else {
                for (dst, &x) in out_row.iter_mut().zip(x_row) {
                    *dst = x * inv_rms;
                }
            }
        }
        return Ok(());
    }

    let rank = input.rank();
    let outer_dims = &input.shape().dims()[..rank - 1];
    let outer_strides = &input.strides().as_slice()[..rank - 1];
    let last_stride = input.strides().as_slice()[rank - 1];
    let mut in_outer_off = input.storage_offset();
    let mut odometer = LayoutOdometer::new(rank - 1);

    for outer_idx in 0..outer_count {
        let mut sum_sq = 0.0_f32;
        for j in 0..last_dim {
            let x = src[in_outer_off + j * last_stride];
            sum_sq += x * x;
        }
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        let out_base = outer_idx * last_dim;
        if let Some(w) = w_slice {
            for j in 0..last_dim {
                let x = src[in_outer_off + j * last_stride];
                let gamma = w[w_off + j * w_stride];
                out[out_base + j] = x * inv_rms * gamma;
            }
        } else {
            for j in 0..last_dim {
                let x = src[in_outer_off + j * last_stride];
                out[out_base + j] = x * inv_rms;
            }
        }
        let _ = odometer.advance(outer_dims, outer_strides, &mut in_outer_off);
    }

    Ok(())
}

pub(crate) fn validate_softmax(input: &Tensor, axis: usize) -> Result<usize> {
    let _ = ensure_cpu_f32(input, "softmax")?;
    let rank = input.rank();
    if axis >= rank {
        return Err(MnemosyneError::AxisOutOfBounds { axis, rank });
    }
    Ok(input.numel())
}

#[derive(Debug)]
enum AxisVec {
    Inline([usize; 8]),
    Heap(Vec<usize>),
}

impl AxisVec {
    fn from_excluding_axis(slice: &[usize], skip_axis: usize) -> Self {
        let len = slice.len() - 1;
        if len <= 8 {
            let mut arr = [0_usize; 8];
            let mut w = 0;
            for (idx, &v) in slice.iter().enumerate() {
                if idx != skip_axis {
                    arr[w] = v;
                    w += 1;
                }
            }
            Self::Inline(arr)
        } else {
            let mut vec = Vec::with_capacity(len);
            for (idx, &v) in slice.iter().enumerate() {
                if idx != skip_axis {
                    vec.push(v);
                }
            }
            Self::Heap(vec)
        }
    }

    fn as_slice(&self, len: usize) -> &[usize] {
        match self {
            Self::Inline(arr) => &arr[..len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

/// Numerically stable scalar softmax along `axis`, writing into `out`.
///
/// Matches `PyTorch` `F.softmax` edge-case semantics:
/// - Uses max-subtraction `exp(x_i - max)` per fiber without temporary buffers.
/// - Any `NaN`, `+inf`, or all-`-inf` fiber fills that fiber's output with `NaN`.
/// - Single `-inf` entries alongside finite entries produce `0.0`.
pub fn softmax_into(input: &Tensor, axis: usize, out: &mut [f32]) -> Result<()> {
    let src = ensure_cpu_f32(input, "softmax")?;
    let numel = validate_softmax(input, axis)?;
    validate_out_len(out, numel, "softmax")?;
    if numel == 0 {
        return Ok(());
    }

    let rank = input.rank();
    let dims = input.shape().dims();
    let in_strides = input.strides().as_slice();
    let out_strides = Strides::row_major(input.shape())?;
    let axis_len = dims[axis];
    let in_axis_stride = in_strides[axis];
    let out_axis_stride = out_strides.as_slice()[axis];

    let other_rank = rank - 1;
    let other_dims = AxisVec::from_excluding_axis(dims, axis);
    let other_in_strides = AxisVec::from_excluding_axis(in_strides, axis);
    let other_out_strides = AxisVec::from_excluding_axis(out_strides.as_slice(), axis);

    let outer_count = numel / axis_len;
    let mut in_base = input.storage_offset();
    let mut out_base = 0_usize;
    let mut odometer = LayoutOdometer::new(other_rank);

    let od = other_dims.as_slice(other_rank);
    let ois = other_in_strides.as_slice(other_rank);
    let oos = other_out_strides.as_slice(other_rank);

    for _ in 0..outer_count {
        let mut max_val = f32::NEG_INFINITY;
        let mut has_nan = false;
        for k in 0..axis_len {
            let v = src[in_base + k * in_axis_stride];
            if v.is_nan() {
                has_nan = true;
                break;
            }
            if v > max_val {
                max_val = v;
            }
        }

        if has_nan || !max_val.is_finite() {
            for k in 0..axis_len {
                out[out_base + k * out_axis_stride] = f32::NAN;
            }
        } else {
            let mut sum = 0.0_f32;
            for k in 0..axis_len {
                let e = (src[in_base + k * in_axis_stride] - max_val).exp();
                out[out_base + k * out_axis_stride] = e;
                sum += e;
            }
            let inv_sum = 1.0_f32 / sum;
            for k in 0..axis_len {
                out[out_base + k * out_axis_stride] *= inv_sum;
            }
        }

        let _ = odometer.advance_pair(od, ois, &mut in_base, oos, &mut out_base);
    }

    Ok(())
}

pub(crate) fn validate_embedding_lookup(weight: &Tensor, indices: &Tensor) -> Result<Shape> {
    let _ = ensure_cpu_f32(weight, "embedding_lookup")?;
    let _ = ensure_cpu_i32(indices, "embedding_lookup")?;
    if weight.rank() != 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: weight.rank(),
        });
    }
    let hidden_size = weight.shape().dims()[1];
    let mut out_dims = Vec::with_capacity(indices.rank() + 1);
    out_dims.extend_from_slice(indices.shape().dims());
    out_dims.push(hidden_size);
    let out_shape = Shape::new(out_dims);
    let _ = out_shape.checked_num_elements()?;
    let _ = Strides::row_major(&out_shape)?;
    Ok(out_shape)
}

/// Scalar integer-indexed embedding lookup over `weight` (`[vocab_size, hidden_size]`).
pub fn embedding_lookup_into(weight: &Tensor, indices: &Tensor, out: &mut [f32]) -> Result<()> {
    let w_slice = ensure_cpu_f32(weight, "embedding_lookup")?;
    let idx_slice = ensure_cpu_i32(indices, "embedding_lookup")?;
    let out_shape = validate_embedding_lookup(weight, indices)?;
    let out_numel = out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "embedding_lookup")?;

    let num_tokens = indices.numel();
    if num_tokens == 0 {
        return Ok(());
    }

    let vocab_size = weight.shape().dims()[0];
    let hidden_size = weight.shape().dims()[1];
    let w_off = weight.storage_offset();
    let w_row_stride = weight.strides().as_slice()[0];
    let w_col_stride = weight.strides().as_slice()[1];

    let idx_dims = indices.shape().dims();
    let idx_strides = indices.strides().as_slice();
    let mut idx_off = indices.storage_offset();
    let mut odometer = LayoutOdometer::new(indices.rank());

    for tok_idx in 0..num_tokens {
        let raw_id = idx_slice[idx_off];
        if raw_id < 0 {
            return Err(MnemosyneError::InvalidParameter {
                name: "indices",
                reason: format!("negative token id {raw_id} in embedding_lookup"),
            });
        }
        #[allow(clippy::cast_sign_loss)]
        let token_id = raw_id as usize;
        if token_id >= vocab_size {
            return Err(MnemosyneError::IndexOutOfBounds {
                index: vec![token_id],
                shape: weight.shape().dims().to_vec(),
            });
        }

        let dst_base = tok_idx * hidden_size;
        let row_base = w_off + token_id * w_row_stride;
        if weight.is_contiguous() {
            out[dst_base..dst_base + hidden_size]
                .copy_from_slice(&w_slice[row_base..row_base + hidden_size]);
        } else {
            for h in 0..hidden_size {
                out[dst_base + h] = w_slice[row_base + h * w_col_stride];
            }
        }

        let _ = odometer.advance(idx_dims, idx_strides, &mut idx_off);
    }

    Ok(())
}

pub(crate) fn validate_rope(
    input: &Tensor,
    positions: RopePositions<'_>,
    config: RopeConfig,
) -> Result<(usize, usize, usize, usize)> {
    let _ = ensure_cpu_f32(input, "rope")?;
    if input.rank() != 4 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 4,
            actual: input.rank(),
        });
    }
    let dims = input.shape().dims();
    let (batch, n_heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);

    if config.rotary_dim == 0 || config.rotary_dim % 2 != 0 || config.rotary_dim > head_dim {
        return Err(MnemosyneError::InvalidParameter {
            name: "rotary_dim",
            reason: format!(
                "rotary_dim ({}) must be nonzero, even, and <= head_dim ({head_dim})",
                config.rotary_dim
            ),
        });
    }
    if !config.base_theta.is_finite() || config.base_theta <= 0.0 {
        return Err(MnemosyneError::InvalidParameter {
            name: "base_theta",
            reason: format!(
                "base_theta must be finite and > 0, got {}",
                config.base_theta
            ),
        });
    }

    match positions {
        RopePositions::Offset(start) => {
            let _ = start
                .checked_add(seq_len)
                .ok_or(MnemosyneError::SizeOverflow {
                    context: "rope position offset + seq_len",
                })?;
        }
        RopePositions::Ids(pos_tensor) => {
            let pos_slice = ensure_cpu_i32(pos_tensor, "rope")?;
            let p_dims = pos_tensor.shape().dims();
            let valid_shape = match p_dims {
                [s] => *s == seq_len,
                [b, s] => *b == batch && *s == seq_len,
                _ => false,
            };
            if !valid_shape {
                return Err(MnemosyneError::IncompatibleShape {
                    from: p_dims.to_vec(),
                    to: vec![batch, seq_len],
                    reason: "rope position IDs must have shape [seq_len] or [batch, seq_len]"
                        .to_string(),
                });
            }
            if pos_tensor.numel() > 0 {
                let mut off = pos_tensor.storage_offset();
                let mut odom = LayoutOdometer::new(pos_tensor.rank());
                let p_strides = pos_tensor.strides().as_slice();
                loop {
                    let v = pos_slice[off];
                    if v < 0 {
                        return Err(MnemosyneError::InvalidParameter {
                            name: "positions",
                            reason: format!("rope position ID must be >= 0, got {v}"),
                        });
                    }
                    if !odom.advance(p_dims, p_strides, &mut off) {
                        break;
                    }
                }
            }
        }
    }

    Ok((batch, n_heads, seq_len, head_dim))
}

/// Scalar Rotary Position Embeddings (`RoPE`) over `[batch, n_heads, seq_len, head_dim]`.
///
/// Computes frequencies and angles in `f64` (`inv_freq_j = theta^(-2j / rotary_dim)`)
/// and casts `cos`/`sin` to `f32` for application under [`RopePairing::SplitHalf`].
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn rope_into(
    input: &Tensor,
    positions: RopePositions<'_>,
    config: RopeConfig,
    out: &mut [f32],
) -> Result<()> {
    let src = ensure_cpu_f32(input, "rope")?;
    let (batch, n_heads, seq_len, head_dim) = validate_rope(input, positions, config)?;
    let numel = input.numel();
    validate_out_len(out, numel, "rope")?;
    if numel == 0 {
        return Ok(());
    }

    let half = config.rotary_dim / 2;
    let theta_f64 = f64::from(config.base_theta);
    let rotary_f64 = config.rotary_dim as f64;
    let in_off = input.storage_offset();
    let in_st = input.strides().as_slice();
    let (in_batch_stride, in_head_stride, in_seq_stride, in_dim_stride) =
        (in_st[0], in_st[1], in_st[2], in_st[3]);

    let out_batch_stride = n_heads * seq_len * head_dim;
    let out_head_stride = seq_len * head_dim;
    let out_seq_stride = head_dim;

    let pos_ids = match positions {
        RopePositions::Offset(_) => None,
        RopePositions::Ids(t) => Some((ensure_cpu_i32(t, "rope")?, t)),
    };

    for b in 0..batch {
        for s in 0..seq_len {
            let pos_val: usize = match (positions, pos_ids) {
                (RopePositions::Offset(start), _) => start + s,
                (RopePositions::Ids(_), Some((p_slice, p_tensor))) => {
                    let p_off = if p_tensor.rank() == 1 {
                        p_tensor.storage_offset() + s * p_tensor.strides().as_slice()[0]
                    } else {
                        let pst = p_tensor.strides().as_slice();
                        p_tensor.storage_offset() + b * pst[0] + s * pst[1]
                    };
                    #[allow(clippy::cast_sign_loss)]
                    {
                        p_slice[p_off] as usize
                    }
                }
                _ => unreachable!(),
            };
            let pos_f64 = pos_val as f64;

            // Evaluate cos/sin once per (batch, seq_len, j) and reuse across all heads.
            for j in 0..half {
                let inv_freq = theta_f64.powf(-2.0 * (j as f64) / rotary_f64);
                let angle = pos_f64 * inv_freq;
                let cos = angle.cos() as f32;
                let sin = angle.sin() as f32;

                match config.pairing {
                    RopePairing::SplitHalf => {
                        for h in 0..n_heads {
                            let in_base = in_off
                                + b * in_batch_stride
                                + h * in_head_stride
                                + s * in_seq_stride;
                            let out_base =
                                b * out_batch_stride + h * out_head_stride + s * out_seq_stride;
                            let x1 = src[in_base + j * in_dim_stride];
                            let x2 = src[in_base + (j + half) * in_dim_stride];
                            out[out_base + j] = x1 * cos - x2 * sin;
                            out[out_base + j + half] = x2 * cos + x1 * sin;
                        }
                    }
                }
            }

            if config.rotary_dim < head_dim {
                for h in 0..n_heads {
                    let in_base =
                        in_off + b * in_batch_stride + h * in_head_stride + s * in_seq_stride;
                    let out_base = b * out_batch_stride + h * out_head_stride + s * out_seq_stride;
                    for d in config.rotary_dim..head_dim {
                        out[out_base + d] = src[in_base + d * in_dim_stride];
                    }
                }
            }
        }
    }

    Ok(())
}

pub(crate) struct ValidatedMatmul {
    pub out_shape: Shape,
    pub batch_shape: Shape,
    pub batch_numel: usize,
    pub lhs_batch_strides: Strides,
    pub rhs_batch_strides: Strides,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

pub(crate) fn validate_matmul(lhs: &Tensor, rhs: &Tensor) -> Result<ValidatedMatmul> {
    let _ = ensure_cpu_f32(lhs, "matmul")?;
    let _ = ensure_cpu_f32(rhs, "matmul")?;
    if lhs.rank() < 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: lhs.rank(),
        });
    }
    if rhs.rank() < 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: rhs.rank(),
        });
    }
    let l_dims = lhs.shape().dims();
    let r_dims = rhs.shape().dims();
    let l_rank = l_dims.len();
    let r_rank = r_dims.len();

    let m = l_dims[l_rank - 2];
    let k_lhs = l_dims[l_rank - 1];
    let k_rhs = r_dims[r_rank - 2];
    let n = r_dims[r_rank - 1];
    if k_lhs != k_rhs {
        return Err(MnemosyneError::IncompatibleShape {
            from: l_dims.to_vec(),
            to: r_dims.to_vec(),
            reason: format!("matmul inner dimensions differ ({k_lhs} != {k_rhs})"),
        });
    }

    let lhs_batch_shape = Shape::new(l_dims[..l_rank - 2].to_vec());
    let rhs_batch_shape = Shape::new(r_dims[..r_rank - 2].to_vec());
    let batch_shape = broadcast_shapes(&lhs_batch_shape, &rhs_batch_shape)?;
    let batch_numel = batch_shape.checked_num_elements()?;

    let lhs_batch_layout = Layout::from_parts(
        DType::F32,
        lhs_batch_shape,
        Strides::new(lhs.strides().as_slice()[..l_rank - 2].to_vec()),
        0,
    )?;
    let rhs_batch_layout = Layout::from_parts(
        DType::F32,
        rhs_batch_shape,
        Strides::new(rhs.strides().as_slice()[..r_rank - 2].to_vec()),
        0,
    )?;
    let lhs_batch_strides = lhs_batch_layout.broadcast_strides_for(&batch_shape)?;
    let rhs_batch_strides = rhs_batch_layout.broadcast_strides_for(&batch_shape)?;

    let mut out_dims = Vec::with_capacity(batch_shape.rank() + 2);
    out_dims.extend_from_slice(batch_shape.dims());
    out_dims.push(m);
    out_dims.push(n);
    let out_shape = Shape::new(out_dims);
    let _ = out_shape.checked_num_elements()?;
    let _ = Strides::row_major(&out_shape)?;

    Ok(ValidatedMatmul {
        out_shape,
        batch_shape,
        batch_numel,
        lhs_batch_strides,
        rhs_batch_strides,
        m,
        k: k_lhs,
        n,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn matmul_2d_slice(
    lhs_data: &[f32],
    lhs_off: usize,
    lhs_row_stride: usize,
    lhs_col_stride: usize,
    rhs_data: &[f32],
    rhs_off: usize,
    rhs_row_stride: usize,
    rhs_col_stride: usize,
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    for i in 0..rows {
        let lhs_row_base = lhs_off + i * lhs_row_stride;
        let out_row_base = i * cols;
        for j in 0..cols {
            let rhs_col_base = rhs_off + j * rhs_col_stride;
            let mut acc = 0.0_f32;
            for p in 0..inner {
                acc += lhs_data[lhs_row_base + p * lhs_col_stride]
                    * rhs_data[rhs_col_base + p * rhs_row_stride];
            }
            out[out_row_base + j] = acc;
        }
    }
}

/// Scalar matrix multiplication (`[..., M, K] x [..., K, N] -> [..., M, N]`)
/// with right-aligned batch broadcasting, deterministic `f32` accumulation,
/// and zero weight copying.
pub fn matmul_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    let lhs_data = ensure_cpu_f32(lhs, "matmul")?;
    let rhs_data = ensure_cpu_f32(rhs, "matmul")?;
    let plan = validate_matmul(lhs, rhs)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "matmul")?;

    if out_numel == 0 {
        return Ok(());
    }
    if plan.k == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let l_rank = lhs.rank();
    let r_rank = rhs.rank();
    let lhs_row_stride = lhs.strides().as_slice()[l_rank - 2];
    let lhs_col_stride = lhs.strides().as_slice()[l_rank - 1];
    let rhs_row_stride = rhs.strides().as_slice()[r_rank - 2];
    let rhs_col_stride = rhs.strides().as_slice()[r_rank - 1];

    if plan.batch_shape.rank() == 0 {
        matmul_2d_slice(
            lhs_data,
            lhs.storage_offset(),
            lhs_row_stride,
            lhs_col_stride,
            rhs_data,
            rhs.storage_offset(),
            rhs_row_stride,
            rhs_col_stride,
            out,
            plan.m,
            plan.k,
            plan.n,
        );
        return Ok(());
    }

    let batch_dims = plan.batch_shape.dims();
    let l_batch_st = plan.lhs_batch_strides.as_slice();
    let r_batch_st = plan.rhs_batch_strides.as_slice();
    let mut lhs_off = lhs.storage_offset();
    let mut rhs_off = rhs.storage_offset();
    let mut odometer = LayoutOdometer::new(batch_dims.len());
    let mat_out_stride = plan.m * plan.n;

    for b in 0..plan.batch_numel {
        let out_slice = &mut out[b * mat_out_stride..(b + 1) * mat_out_stride];
        matmul_2d_slice(
            lhs_data,
            lhs_off,
            lhs_row_stride,
            lhs_col_stride,
            rhs_data,
            rhs_off,
            rhs_row_stride,
            rhs_col_stride,
            out_slice,
            plan.m,
            plan.k,
            plan.n,
        );
        let _ = odometer.advance_pair(
            batch_dims,
            l_batch_st,
            &mut lhs_off,
            r_batch_st,
            &mut rhs_off,
        );
    }

    Ok(())
}

pub(crate) fn validate_matvec(weight: &Tensor, input: &Tensor) -> Result<(usize, usize)> {
    let _ = ensure_cpu_f32(weight, "matvec")?;
    let _ = ensure_cpu_f32(input, "matvec")?;
    if weight.rank() != 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: weight.rank(),
        });
    }
    if input.rank() != 1 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 1,
            actual: input.rank(),
        });
    }
    let out_features = weight.shape().dims()[0];
    let in_features_w = weight.shape().dims()[1];
    let in_features_x = input.shape().dims()[0];
    if in_features_w != in_features_x {
        return Err(MnemosyneError::IncompatibleShape {
            from: weight.shape().dims().to_vec(),
            to: input.shape().dims().to_vec(),
            reason: format!("matvec inner features differ ({in_features_w} != {in_features_x})"),
        });
    }
    Ok((out_features, in_features_w))
}

/// Scalar matrix-vector multiplication (`[out_features, in_features] x [in_features] -> [out_features]`).
pub fn matvec_into(weight: &Tensor, input: &Tensor, out: &mut [f32]) -> Result<()> {
    let w = ensure_cpu_f32(weight, "matvec")?;
    let x = ensure_cpu_f32(input, "matvec")?;
    let (out_features, in_features) = validate_matvec(weight, input)?;
    validate_out_len(out, out_features, "matvec")?;

    if out_features == 0 {
        return Ok(());
    }
    if in_features == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let w_off = weight.storage_offset();
    let w_row_stride = weight.strides().as_slice()[0];
    let w_col_stride = weight.strides().as_slice()[1];
    let x_off = input.storage_offset();
    let x_stride = input.strides().as_slice()[0];

    for (i, dst) in out.iter_mut().enumerate() {
        let w_row_base = w_off + i * w_row_stride;
        let mut acc = 0.0_f32;
        for k in 0..in_features {
            acc += w[w_row_base + k * w_col_stride] * x[x_off + k * x_stride];
        }
        *dst = acc;
    }

    Ok(())
}

pub(crate) fn validate_linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<(Shape, usize, usize)> {
    let _ = ensure_cpu_f32(input, "linear")?;
    let _ = ensure_cpu_f32(weight, "linear")?;
    if weight.rank() != 2 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 2,
            actual: weight.rank(),
        });
    }
    if input.rank() == 0 {
        return Err(MnemosyneError::InvalidShape {
            reason: "linear requires input rank >= 1".to_string(),
        });
    }
    let out_features = weight.shape().dims()[0];
    let in_features = weight.shape().dims()[1];
    let in_last = input.shape().dims()[input.rank() - 1];
    if in_last != in_features {
        return Err(MnemosyneError::IncompatibleShape {
            from: input.shape().dims().to_vec(),
            to: weight.shape().dims().to_vec(),
            reason: format!(
                "linear input feature dim {in_last} != weight in_features {in_features}"
            ),
        });
    }
    if let Some(b) = bias {
        let _ = ensure_cpu_f32(b, "linear")?;
        if b.rank() != 1 {
            return Err(MnemosyneError::ShapeRankMismatch {
                expected: 1,
                actual: b.rank(),
            });
        }
        let b_len = b.shape().dims()[0];
        if b_len != out_features {
            return Err(MnemosyneError::IncompatibleShape {
                from: vec![b_len],
                to: vec![out_features],
                reason: format!("linear bias length {b_len} != out_features {out_features}"),
            });
        }
    }

    let mut out_dims = input.shape().dims().to_vec();
    out_dims[input.rank() - 1] = out_features;
    let out_shape = Shape::new(out_dims);
    let _ = out_shape.checked_num_elements()?;
    let _ = Strides::row_major(&out_shape)?;
    Ok((out_shape, out_features, in_features))
}

/// Scalar linear projection (`[..., in_features] x [out_features, in_features]^T + bias`).
pub fn linear_into(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &mut [f32],
) -> Result<()> {
    let x_data = ensure_cpu_f32(input, "linear")?;
    let w_data = ensure_cpu_f32(weight, "linear")?;
    let (out_shape, out_features, in_features) = validate_linear(input, weight, bias)?;
    let out_numel = out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "linear")?;
    if out_numel == 0 {
        return Ok(());
    }

    if in_features == 0 {
        out.fill(0.0);
    } else {
        let rank = input.rank();
        let outer_dims = &input.shape().dims()[..rank - 1];
        let outer_strides = &input.strides().as_slice()[..rank - 1];
        let x_last_stride = input.strides().as_slice()[rank - 1];
        let outer_count = out_numel / out_features;

        let w_off = weight.storage_offset();
        let w_row_stride = weight.strides().as_slice()[0];
        let w_col_stride = weight.strides().as_slice()[1];

        let mut in_outer_off = input.storage_offset();
        let mut odom = LayoutOdometer::new(outer_dims.len());
        for row in 0..outer_count {
            let out_base = row * out_features;
            for o in 0..out_features {
                let w_base = w_off + o * w_row_stride;
                let mut acc = 0.0_f32;
                for k in 0..in_features {
                    acc += w_data[w_base + k * w_col_stride]
                        * x_data[in_outer_off + k * x_last_stride];
                }
                out[out_base + o] = acc;
            }
            if !outer_dims.is_empty() {
                let _ = odom.advance(outer_dims, outer_strides, &mut in_outer_off);
            }
        }
    }

    if let Some(b) = bias {
        let b_data = ensure_cpu_f32(b, "linear")?;
        let b_off = b.storage_offset();
        let b_stride = b.strides().as_slice()[0];
        let outer_count = out_numel / out_features;
        for row in 0..outer_count {
            let out_base = row * out_features;
            for o in 0..out_features {
                out[out_base + o] += b_data[b_off + o * b_stride];
            }
        }
    }

    Ok(())
}

/// Fills `[1, 1, q_len, kv_len]` additive causal attention mask (`0.0` allowed, `-inf` masked).
pub fn causal_mask_into(
    q_len: usize,
    kv_len: usize,
    past_len: usize,
    out: &mut [f32],
) -> Result<()> {
    let numel = q_len
        .checked_mul(kv_len)
        .ok_or(MnemosyneError::SizeOverflow {
            context: "causal_mask elements",
        })?;
    validate_out_len(out, numel, "causal_mask")?;
    for q in 0..q_len {
        let allowed_max = past_len.saturating_add(q);
        let row_base = q * kv_len;
        for k in 0..kv_len {
            out[row_base + k] = if k <= allowed_max {
                0.0
            } else {
                f32::NEG_INFINITY
            };
        }
    }
    Ok(())
}

pub(crate) fn validate_repeat_kv(kv: &Tensor, n_rep: usize) -> Result<Shape> {
    let _ = ensure_cpu_f32(kv, "repeat_kv")?;
    if n_rep == 0 {
        return Err(MnemosyneError::InvalidParameter {
            name: "n_rep",
            reason: "repeat_kv n_rep must be >= 1".to_string(),
        });
    }
    if kv.rank() != 4 {
        return Err(MnemosyneError::ShapeRankMismatch {
            expected: 4,
            actual: kv.rank(),
        });
    }
    let dims = kv.shape().dims();
    let out_heads = dims[1]
        .checked_mul(n_rep)
        .ok_or(MnemosyneError::SizeOverflow {
            context: "repeat_kv head count",
        })?;
    let out_shape = Shape::from([dims[0], out_heads, dims[2], dims[3]]);
    let _ = out_shape.checked_num_elements()?;
    let _ = Strides::row_major(&out_shape)?;
    Ok(out_shape)
}

/// Expands `[batch, n_kv_heads, seq_len, head_dim]` to
/// `[batch, n_kv_heads * n_rep, seq_len, head_dim]` using contiguous head grouping.
pub fn repeat_kv_into(kv: &Tensor, n_rep: usize, out: &mut [f32]) -> Result<()> {
    let src = ensure_cpu_f32(kv, "repeat_kv")?;
    let out_shape = validate_repeat_kv(kv, n_rep)?;
    let out_numel = out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "repeat_kv")?;
    if out_numel == 0 {
        return Ok(());
    }

    let dims = kv.shape().dims();
    let (batch, kv_heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
    let in_off = kv.storage_offset();
    let st = kv.strides().as_slice();
    let (sb, sh, ss, sd) = (st[0], st[1], st[2], st[3]);

    let out_heads = kv_heads * n_rep;
    for b in 0..batch {
        for kv_h in 0..kv_heads {
            let in_head_off = in_off + b * sb + kv_h * sh;
            for rep in 0..n_rep {
                let q_h = kv_h * n_rep + rep;
                let out_head_off = ((b * out_heads + q_h) * seq_len) * head_dim;
                for seq in 0..seq_len {
                    let src_seq_off = in_head_off + seq * ss;
                    let dst_seq_off = out_head_off + seq * head_dim;
                    for d in 0..head_dim {
                        out[dst_seq_off + d] = src[src_seq_off + d * sd];
                    }
                }
            }
        }
    }

    Ok(())
}

pub(crate) struct ValidatedSdpa {
    pub out_shape: Shape,
    pub batch: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub q_len: usize,
    pub kv_len: usize,
    pub head_dim: usize,
    pub head_dim_v: usize,
    pub scale: f32,
    pub mask_strides: Option<Strides>,
}

#[allow(clippy::cast_precision_loss)]
fn resolve_sdpa_scale(scale: Option<f32>, head_dim: usize) -> Result<f32> {
    if let Some(s) = scale {
        if !s.is_finite() {
            return Err(MnemosyneError::InvalidParameter {
                name: "scale",
                reason: format!("sdpa scale must be finite, got {s}"),
            });
        }
        return Ok(s);
    }
    if head_dim == 0 {
        return Err(MnemosyneError::InvalidParameter {
            name: "head_dim",
            reason: "sdpa requires head_dim > 0 when scale is None".to_string(),
        });
    }
    Ok(1.0_f32 / (head_dim as f32).sqrt())
}

#[allow(clippy::cast_precision_loss)]
pub(crate) fn validate_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    scale: Option<f32>,
) -> Result<ValidatedSdpa> {
    let _ = ensure_cpu_f32(q, "scaled_dot_product_attention")?;
    let _ = ensure_cpu_f32(k, "scaled_dot_product_attention")?;
    let _ = ensure_cpu_f32(v, "scaled_dot_product_attention")?;

    for (t, name) in [(q, "q"), (k, "k"), (v, "v")] {
        if t.rank() != 4 {
            return Err(MnemosyneError::InvalidShape {
                reason: format!("sdpa input `{name}` must have rank 4, got {}", t.rank()),
            });
        }
    }

    let qd = q.shape().dims();
    let kd = k.shape().dims();
    let vd = v.shape().dims();
    let (batch, n_q_heads, q_len, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, n_kv_heads, kv_len, k_head_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, v_heads, v_len, head_dim_v) = (vd[0], vd[1], vd[2], vd[3]);

    if batch != kb || batch != vb {
        return Err(MnemosyneError::IncompatibleShape {
            from: qd.to_vec(),
            to: kd.to_vec(),
            reason: format!("sdpa batch sizes differ ({batch}, {kb}, {vb})"),
        });
    }
    if n_kv_heads == 0 || n_q_heads % n_kv_heads != 0 {
        return Err(MnemosyneError::InvalidParameter {
            name: "n_q_heads",
            reason: format!(
                "sdpa n_q_heads ({n_q_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
            ),
        });
    }
    if v_heads != n_kv_heads {
        return Err(MnemosyneError::IncompatibleShape {
            from: kd.to_vec(),
            to: vd.to_vec(),
            reason: format!("sdpa K and V head counts differ ({n_kv_heads} != {v_heads})"),
        });
    }
    if kv_len != v_len {
        return Err(MnemosyneError::IncompatibleShape {
            from: kd.to_vec(),
            to: vd.to_vec(),
            reason: format!("sdpa K and V sequence lengths differ ({kv_len} != {v_len})"),
        });
    }
    if head_dim != k_head_dim {
        return Err(MnemosyneError::IncompatibleShape {
            from: qd.to_vec(),
            to: kd.to_vec(),
            reason: format!("sdpa Q and K head_dim differ ({head_dim} != {k_head_dim})"),
        });
    }

    let computed_scale = resolve_sdpa_scale(scale, head_dim)?;

    let attn_shape = Shape::from([batch, n_q_heads, q_len, kv_len]);
    let mask_strides = if let Some(mask) = attn_mask {
        let _ = ensure_cpu_f32(mask, "scaled_dot_product_attention")?;
        let bcast = broadcast_shapes(&attn_shape, mask.shape())?;
        if bcast != attn_shape {
            return Err(MnemosyneError::IncompatibleShape {
                from: mask.shape().dims().to_vec(),
                to: attn_shape.dims().to_vec(),
                reason: "sdpa attn_mask cannot expand score shape [B, H_q, Q, K]".to_string(),
            });
        }
        Some(mask.layout().broadcast_strides_for(&attn_shape)?)
    } else {
        None
    };

    let out_shape = Shape::from([batch, n_q_heads, q_len, head_dim_v]);
    let _ = out_shape.checked_num_elements()?;
    let _ = Strides::row_major(&out_shape)?;

    Ok(ValidatedSdpa {
        out_shape,
        batch,
        n_q_heads,
        n_kv_heads,
        q_len,
        kv_len,
        head_dim,
        head_dim_v,
        scale: computed_scale,
        mask_strides,
    })
}

/// Scalar GQA/MHA scaled dot-product attention writing `[B, H_q, Q, D_v]` into `out`,
/// using a caller-provided 1D `scores_scratch` slice of length `K` (zero head expansion).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn scaled_dot_product_attention_with_scratch_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    scores_scratch: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let q_data = ensure_cpu_f32(q, "scaled_dot_product_attention")?;
    let k_data = ensure_cpu_f32(k, "scaled_dot_product_attention")?;
    let v_data = ensure_cpu_f32(v, "scaled_dot_product_attention")?;
    let plan = validate_sdpa(q, k, v, attn_mask, scale)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    validate_out_len(out, out_numel, "scaled_dot_product_attention")?;
    validate_out_len(scores_scratch, plan.kv_len, "sdpa scores_scratch")?;

    if out_numel == 0 {
        return Ok(());
    }
    if plan.kv_len == 0 {
        out.fill(f32::NAN);
        return Ok(());
    }

    let mask_data = match attn_mask {
        Some(m) => Some((
            ensure_cpu_f32(m, "scaled_dot_product_attention")?,
            m.storage_offset(),
        )),
        None => None,
    };

    let q_off = q.storage_offset();
    let k_off = k.storage_offset();
    let v_off = v.storage_offset();
    let q_st = q.strides().as_slice();
    let k_st = k.strides().as_slice();
    let v_st = v.strides().as_slice();
    let (qs0, qs1, qs2, qs3) = (q_st[0], q_st[1], q_st[2], q_st[3]);
    let (ks0, ks1, ks2, ks3) = (k_st[0], k_st[1], k_st[2], k_st[3]);
    let (vs0, vs1, vs2, vs3) = (v_st[0], v_st[1], v_st[2], v_st[3]);
    let n_rep = plan.n_q_heads / plan.n_kv_heads;

    for b in 0..plan.batch {
        for q_h in 0..plan.n_q_heads {
            let kv_h = q_h / n_rep;
            for q_pos in 0..plan.q_len {
                let q_base = q_off + b * qs0 + q_h * qs1 + q_pos * qs2;
                let k_head_base = k_off + b * ks0 + kv_h * ks1;
                let v_head_base = v_off + b * vs0 + kv_h * vs1;
                let allowed_max = past_len.saturating_add(q_pos);

                let mask_row_base = match (&plan.mask_strides, mask_data) {
                    (Some(ms), Some((_, m_off))) => {
                        let m_st = ms.as_slice();
                        m_off + b * m_st[0] + q_h * m_st[1] + q_pos * m_st[2]
                    }
                    _ => 0,
                };
                let mask_k_stride = plan.mask_strides.as_ref().map_or(0, |ms| ms.as_slice()[3]);

                let mut max_score = f32::NEG_INFINITY;
                let mut has_nan = false;

                for (k_pos, score_slot) in scores_scratch.iter_mut().enumerate() {
                    let mut raw_score = if is_causal && k_pos > allowed_max {
                        f32::NEG_INFINITY
                    } else {
                        let k_vec_base = k_head_base + k_pos * ks2;
                        let mut dot = 0.0_f32;
                        for d in 0..plan.head_dim {
                            dot += q_data[q_base + d * qs3] * k_data[k_vec_base + d * ks3];
                        }
                        dot * plan.scale
                    };
                    if let Some((m_slice, _)) = mask_data {
                        raw_score += m_slice[mask_row_base + k_pos * mask_k_stride];
                    }
                    *score_slot = raw_score;
                    if raw_score.is_nan() {
                        has_nan = true;
                    } else if raw_score > max_score {
                        max_score = raw_score;
                    }
                }

                let out_row_base =
                    (((b * plan.n_q_heads + q_h) * plan.q_len) + q_pos) * plan.head_dim_v;
                let out_row = &mut out[out_row_base..out_row_base + plan.head_dim_v];

                if has_nan || max_score == f32::INFINITY {
                    out_row.fill(f32::NAN);
                    continue;
                }
                if max_score == f32::NEG_INFINITY {
                    out_row.fill(0.0);
                    continue;
                }

                let mut exp_sum = 0.0_f32;
                for slot in scores_scratch.iter_mut() {
                    let e = (*slot - max_score).exp();
                    *slot = e;
                    exp_sum += e;
                }
                let inv_sum = 1.0_f32 / exp_sum;
                out_row.fill(0.0);

                for (k_pos, &weight) in scores_scratch.iter().enumerate() {
                    let prob = weight * inv_sum;
                    if prob == 0.0 {
                        continue;
                    }
                    let v_vec_base = v_head_base + k_pos * vs2;
                    for (d, out_val) in out_row.iter_mut().enumerate() {
                        *out_val += prob * v_data[v_vec_base + d * vs3];
                    }
                }
            }
        }
    }

    Ok(())
}

/// Scalar GQA/MHA scaled dot-product attention allocating a temporary score row.
#[allow(clippy::too_many_arguments)]
pub fn scaled_dot_product_attention_into(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    attn_mask: Option<&Tensor>,
    is_causal: bool,
    past_len: usize,
    scale: Option<f32>,
    out: &mut [f32],
) -> Result<()> {
    let plan = validate_sdpa(q, k, v, attn_mask, scale)?;
    let mut scores = vec![0.0_f32; plan.kv_len];
    scaled_dot_product_attention_with_scratch_into(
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
}
