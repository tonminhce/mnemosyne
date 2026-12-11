//! Isolated `aarch64` NEON SIMD kernels (`#![allow(unsafe_code)]`) for Apple Silicon / ARM64.
//!
//! Pending runtime verification on Home Apple Mac mini M4; kept strictly
//! isolated with explicit `// SAFETY:` comments so `x86_64` and `aarch64`
//! builds compile cleanly from the same repository.

#![allow(unsafe_code)]

use std::arch::aarch64::{
    vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmulq_f32, vst1q_f32,
};

use rayon::prelude::*;

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

/// Computes `sum_i a[i] * b[i]` using 4x4-wide ARM64 NEON accumulators.
///
/// # Safety
/// Caller must ensure `a.len() == b.len()` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn dot_f32_neon_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut idx = 0_usize;

    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len ensures 4 x 4-float loads are within bounds.
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(idx)),
                vld1q_f32(b.as_ptr().add(idx)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vld1q_f32(a.as_ptr().add(idx + 4)),
                vld1q_f32(b.as_ptr().add(idx + 4)),
            );
            acc2 = vfmaq_f32(
                acc2,
                vld1q_f32(a.as_ptr().add(idx + 8)),
                vld1q_f32(b.as_ptr().add(idx + 8)),
            );
            acc3 = vfmaq_f32(
                acc3,
                vld1q_f32(a.as_ptr().add(idx + 12)),
                vld1q_f32(b.as_ptr().add(idx + 12)),
            );
        }
        idx += 16;
    }

    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures 4-float loads are within bounds.
        unsafe {
            acc0 = vfmaq_f32(
                acc0,
                vld1q_f32(a.as_ptr().add(idx)),
                vld1q_f32(b.as_ptr().add(idx)),
            );
        }
        idx += 4;
    }

    let combined = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    let mut sum = vaddvq_f32(combined);
    while idx < len {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Updates `y[i] += alpha * x[i]` via 4-wide ARM64 NEON.
///
/// # Safety
/// Caller must ensure `x.len() == y.len()` and NEON availability on `aarch64`.
#[target_feature(enable = "neon")]
pub unsafe fn axpy_f32_neon_unchecked(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len();
    let va = vdupq_n_f32(alpha);
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float reads and writes.
        unsafe {
            let vx = vld1q_f32(x.as_ptr().add(idx));
            let vy = vld1q_f32(y.as_ptr().add(idx));
            vst1q_f32(y.as_mut_ptr().add(idx), vfmaq_f32(vy, va, vx));
        }
        idx += 4;
    }
    while idx < len {
        y[idx] += alpha * x[idx];
        idx += 1;
    }
}

/// Safe NEON dot product.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    // SAFETY: aarch64 mandates NEON baseline; lengths asserted equal.
    unsafe { dot_f32_neon_unchecked(a, b) }
}

/// Safe NEON `y += alpha * x`.
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    // SAFETY: aarch64 mandates NEON baseline; lengths asserted equal.
    unsafe { axpy_f32_neon_unchecked(alpha, x, y) }
}

/// Safe NEON contiguous `add`.
pub fn add_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float NEON loads/stores.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(idx));
            let vb = vld1q_f32(b.as_ptr().add(idx));
            vst1q_f32(out.as_mut_ptr().add(idx), vaddq_f32(va, vb));
        }
        idx += 4;
    }
    while idx < len {
        out[idx] = a[idx] + b[idx];
        idx += 1;
    }
}

/// Safe NEON contiguous `mul`.
pub fn mul_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 4 <= len {
        // SAFETY: idx + 4 <= len ensures valid 4-float NEON loads/stores.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(idx));
            let vb = vld1q_f32(b.as_ptr().add(idx));
            vst1q_f32(out.as_mut_ptr().add(idx), vmulq_f32(va, vb));
        }
        idx += 4;
    }
    while idx < len {
        out[idx] = a[idx] * b[idx];
        idx += 1;
    }
}

/// Safe NEON contiguous `RMSNorm`.
#[allow(clippy::cast_precision_loss)]
pub fn rmsnorm_contig(
    x_all: &[f32],
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
    outer_count: usize,
    last_dim: usize,
) {
    let inv_dim = 1.0_f32 / (last_dim as f32);
    for row in 0..outer_count {
        let xr = &x_all[row * last_dim..(row + 1) * last_dim];
        let out_row = &mut out[row * last_dim..(row + 1) * last_dim];
        // SAFETY: xr matches xr length and aarch64 supports NEON.
        let sum_sq = unsafe { dot_f32_neon_unchecked(xr, xr) };
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        if let Some(w) = weight {
            for ((dst, &xv), &gv) in out_row.iter_mut().zip(xr).zip(w) {
                *dst = xv * inv_rms * gv;
            }
        } else {
            for (dst, &xv) in out_row.iter_mut().zip(xr) {
                *dst = xv * inv_rms;
            }
        }
    }
}

/// Safe NEON matrix-vector multiply across contiguous weight rows.
pub fn matvec_unit_rows(
    w_data: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out: &mut [f32],
    out_features: usize,
    in_features: usize,
    parallel: bool,
) {
    let chunk_rows = if !parallel || out_features * in_features < 65_536 || out_features < 32 {
        out_features.max(1)
    } else {
        (out_features / 16).max(16)
    };
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * chunk_rows;
            for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                let r = row_start + local_r;
                let w_row = &w_data[r * w_row_stride..r * w_row_stride + in_features];
                // SAFETY: slice bounds verified.
                *dst = unsafe { dot_f32_neon_unchecked(w_row, x_data) };
            }
        });
}

/// Safe NEON contiguous `matmul`.
pub fn matmul_2d_contig(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    parallel: bool,
) {
    let flops = rows.saturating_mul(inner).saturating_mul(cols);
    let chunk_rows = if !parallel || flops < 262_144 || rows < 8 {
        rows.max(1)
    } else {
        8_usize.max(rows.div_ceil(16))
    };
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            out_chunk.fill(0.0);
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            for j0 in (0..cols).step_by(NC) {
                let j_end = (j0 + NC).min(cols);
                for p0 in (0..inner).step_by(KC) {
                    let p_end = (p0 + KC).min(inner);
                    for i0 in (0..c_rows).step_by(MC) {
                        let i_end = (i0 + MC).min(c_rows);
                        for i in i0..i_end {
                            let a_row = &lhs[(row_start + i) * inner..(row_start + i + 1) * inner];
                            let c_block = &mut out_chunk[i * cols + j0..i * cols + j_end];
                            for p in p0..p_end {
                                let b_block = &rhs[p * cols + j0..p * cols + j_end];
                                // SAFETY: equal block lengths verified.
                                unsafe { axpy_f32_neon_unchecked(a_row[p], b_block, c_block) };
                            }
                        }
                    }
                }
            }
        });
}

/// Safe NEON transposed-RHS `matmul`.
pub fn matmul_2d_transposed_rhs(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
    parallel: bool,
) {
    let flops = rows.saturating_mul(inner).saturating_mul(cols);
    let chunk_rows = if !parallel || flops < 262_144 || rows < 8 {
        rows.max(1)
    } else {
        8_usize.max(rows.div_ceil(16))
    };
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            for r in 0..c_rows {
                let a_row = &lhs[(row_start + r) * inner..(row_start + r + 1) * inner];
                let c_row = &mut out_chunk[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    let b_row = &rhs[c * inner..(c + 1) * inner];
                    // SAFETY: equal row lengths verified.
                    c_row[c] = unsafe { dot_f32_neon_unchecked(a_row, b_row) };
                }
            }
        });
}
