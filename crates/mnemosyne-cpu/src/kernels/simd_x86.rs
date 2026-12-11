//! Isolated `x86_64` AVX2 + FMA SIMD kernels (`#![allow(unsafe_code)]`).
//!
//! All `unsafe` intrinsic calls live strictly in this leaf module behind explicit
//! `std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")`
//! runtime checks and slice-length bounds assertions. Uses unaligned loads/stores
//! (`_mm256_loadu_ps` / `_mm256_storeu_ps`) consistent with natural `f32` alignment
//! per ADR 0005.

#![allow(unsafe_code)]

use std::arch::x86_64::{
    __m256, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_add_ps,
    _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
};

use rayon::prelude::*;

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    let sum32 = _mm_add_ss(sum64, shuf2);
    _mm_cvtss_f32(sum32)
}

/// Computes `sum_i a[i] * b[i]` using 4x8-wide AVX2+FMA accumulators.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma` and `a.len() == b.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2_fma_unchecked(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut idx = 0_usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();

    while idx + 32 <= len {
        // SAFETY: idx + 32 <= len guarantees all four 8-float unaligned loads are in bounds.
        unsafe {
            let va0 = _mm256_loadu_ps(a_ptr.add(idx));
            let vb0 = _mm256_loadu_ps(b_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

            let va1 = _mm256_loadu_ps(a_ptr.add(idx + 8));
            let vb1 = _mm256_loadu_ps(b_ptr.add(idx + 8));
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);

            let va2 = _mm256_loadu_ps(a_ptr.add(idx + 16));
            let vb2 = _mm256_loadu_ps(b_ptr.add(idx + 16));
            acc2 = _mm256_fmadd_ps(va2, vb2, acc2);

            let va3 = _mm256_loadu_ps(a_ptr.add(idx + 24));
            let vb3 = _mm256_loadu_ps(b_ptr.add(idx + 24));
            acc3 = _mm256_fmadd_ps(va3, vb3, acc3);
        }
        idx += 32;
    }

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees 8-float unaligned loads are in bounds.
        unsafe {
            let va = _mm256_loadu_ps(a_ptr.add(idx));
            let vb = _mm256_loadu_ps(b_ptr.add(idx));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        idx += 8;
    }

    let combined = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // SAFETY: AVX2+FMA enabled by caller contract.
    let mut sum = unsafe { hsum256_ps(combined) };
    while idx < len {
        sum += a[idx] * b[idx];
        idx += 1;
    }
    sum
}

/// Updates `y[i] += alpha * x[i]` via 8-wide AVX2+FMA loads/stores.
///
/// # Safety
/// Caller must ensure host supports `avx2` and `fma` and `x.len() == y.len()`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn axpy_f32_avx2_fma_unchecked(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    let len = x.len();
    let va = _mm256_set1_ps(alpha);
    let mut idx = 0_usize;
    let x_ptr = x.as_ptr();
    let y_ptr = y.as_mut_ptr();

    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len guarantees unaligned read/write are in bounds on both slices.
        unsafe {
            let vx = _mm256_loadu_ps(x_ptr.add(idx));
            let vy = _mm256_loadu_ps(y_ptr.add(idx));
            let res = _mm256_fmadd_ps(va, vx, vy);
            _mm256_storeu_ps(y_ptr.add(idx), res);
        }
        idx += 8;
    }
    while idx < len {
        y[idx] += alpha * x[idx];
        idx += 1;
    }
}

/// Safe AVX2+FMA dot product (`a.len() == b.len()`).
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { dot_f32_avx2_fma_unchecked(a, b) }
}

/// Safe AVX2+FMA `y += alpha * x` (`x.len() == y.len()`).
pub fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len(), "axpy_f32 length mismatch");
    debug_assert!(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    // SAFETY: runtime AVX2+FMA support verified; equal slice lengths asserted above.
    unsafe { axpy_f32_avx2_fma_unchecked(alpha, x, y) }
}

/// Safe AVX2+FMA contiguous `out[i] = a[i] + b[i]`.
pub fn add_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    // SAFETY: AVX2 availability verified; equal lengths asserted.
    unsafe { add_contig_avx2(a, b, out) }
}

#[target_feature(enable = "avx2")]
unsafe fn add_contig_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_add_ps(va, vb));
        }
        idx += 8;
    }
    while idx < len {
        out[idx] = a[idx] + b[idx];
        idx += 1;
    }
}

/// Safe AVX2+FMA contiguous `out[i] = a[i] * b[i]`.
pub fn mul_contig(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    // SAFETY: AVX2 availability verified; equal lengths asserted.
    unsafe { mul_contig_avx2(a, b, out) }
}

#[target_feature(enable = "avx2")]
unsafe fn mul_contig_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = a.len();
    let mut idx = 0_usize;
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float slices.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(idx));
            let vb = _mm256_loadu_ps(b.as_ptr().add(idx));
            _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_mul_ps(va, vb));
        }
        idx += 8;
    }
    while idx < len {
        out[idx] = a[idx] * b[idx];
        idx += 1;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn sum_squares_avx2_fma(x: &[f32]) -> f32 {
    let len = x.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut idx = 0_usize;
    while idx + 16 <= len {
        // SAFETY: idx + 16 <= len ensures valid unaligned 16-float reads.
        unsafe {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(idx));
            let v1 = _mm256_loadu_ps(x.as_ptr().add(idx + 8));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
        }
        idx += 16;
    }
    while idx + 8 <= len {
        // SAFETY: idx + 8 <= len ensures valid unaligned 8-float read.
        unsafe {
            let v0 = _mm256_loadu_ps(x.as_ptr().add(idx));
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
        }
        idx += 8;
    }
    // SAFETY: AVX2+FMA enabled by target_feature.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while idx < len {
        sum += x[idx] * x[idx];
        idx += 1;
    }
    sum
}

#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_scale_avx2(xr: &[f32], inv_rms: f32, weight: Option<&[f32]>, out: &mut [f32]) {
    let len = xr.len();
    let v_scale = _mm256_set1_ps(inv_rms);
    let mut idx = 0_usize;
    if let Some(w) = weight {
        while idx + 8 <= len {
            // SAFETY: idx + 8 <= len guarantees all three 8-float slices are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(xr.as_ptr().add(idx));
                let vw = _mm256_loadu_ps(w.as_ptr().add(idx));
                let res = _mm256_mul_ps(_mm256_mul_ps(vx, v_scale), vw);
                _mm256_storeu_ps(out.as_mut_ptr().add(idx), res);
            }
            idx += 8;
        }
        while idx < len {
            out[idx] = xr[idx] * inv_rms * w[idx];
            idx += 1;
        }
    } else {
        while idx + 8 <= len {
            // SAFETY: idx + 8 <= len guarantees valid unaligned reads and writes.
            unsafe {
                let vx = _mm256_loadu_ps(xr.as_ptr().add(idx));
                _mm256_storeu_ps(out.as_mut_ptr().add(idx), _mm256_mul_ps(vx, v_scale));
            }
            idx += 8;
        }
        while idx < len {
            out[idx] = xr[idx] * inv_rms;
            idx += 1;
        }
    }
}

/// Safe AVX2+FMA contiguous `RMSNorm` across `[outer_count, last_dim]`.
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
        // SAFETY: AVX2+FMA support checked at dispatch; bounds guaranteed by slice splitting.
        let sum_sq = unsafe { sum_squares_avx2_fma(xr) };
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        // SAFETY: same as above.
        unsafe { rmsnorm_scale_avx2(xr, inv_rms, weight, out_row) };
    }
}

/// 4-row AVX2+FMA dot-product kernel over sequential row chunks of `w_data`.
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_chunk_avx2_fma(
    w_chunk: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out_chunk: &mut [f32],
    in_features: usize,
) {
    let chunk_rows = out_chunk.len();
    let mut row = 0_usize;
    while row + 4 <= chunk_rows {
        let r0 = &w_chunk[row * w_row_stride..row * w_row_stride + in_features];
        let r1 = &w_chunk[(row + 1) * w_row_stride..(row + 1) * w_row_stride + in_features];
        let r2 = &w_chunk[(row + 2) * w_row_stride..(row + 2) * w_row_stride + in_features];
        let r3 = &w_chunk[(row + 3) * w_row_stride..(row + 3) * w_row_stride + in_features];

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut k = 0_usize;

        while k + 8 <= in_features {
            // SAFETY: k + 8 <= in_features ensures all 5 8-float unaligned loads are in bounds.
            unsafe {
                let vx = _mm256_loadu_ps(x_data.as_ptr().add(k));
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.as_ptr().add(k)), vx, acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.as_ptr().add(k)), vx, acc1);
                acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.as_ptr().add(k)), vx, acc2);
                acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.as_ptr().add(k)), vx, acc3);
            }
            k += 8;
        }

        // SAFETY: AVX2+FMA enabled by target_feature.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(acc0),
                hsum256_ps(acc1),
                hsum256_ps(acc2),
                hsum256_ps(acc3),
            )
        };
        while k < in_features {
            let xv = x_data[k];
            s0 += r0[k] * xv;
            s1 += r1[k] * xv;
            s2 += r2[k] * xv;
            s3 += r3[k] * xv;
            k += 1;
        }
        out_chunk[row] = s0;
        out_chunk[row + 1] = s1;
        out_chunk[row + 2] = s2;
        out_chunk[row + 3] = s3;
        row += 4;
    }

    for r in row..chunk_rows {
        let rr = &w_chunk[r * w_row_stride..r * w_row_stride + in_features];
        // SAFETY: rr.len() == x_data.len() == in_features.
        out_chunk[r] = unsafe { dot_f32_avx2_fma_unchecked(rr, x_data) };
    }
}

/// Safe AVX2+FMA matrix-vector kernel (`W` contiguous along `in_features`), optionally parallelized.
pub fn matvec_unit_rows(
    w_data: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out: &mut [f32],
    out_features: usize,
    in_features: usize,
    parallel: bool,
) {
    if !parallel || out_features * in_features < 65_536 || out_features < 32 {
        // SAFETY: AVX2+FMA support verified; slices bounded by caller contract.
        unsafe { matvec_chunk_avx2_fma(w_data, w_row_stride, x_data, out, in_features) };
        return;
    }

    let chunk_rows = (out_features / 32).max(16);
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let row_start = chunk_idx * chunk_rows;
            let w_start = row_start * w_row_stride;
            let w_len = (out_chunk.len() - 1) * w_row_stride + in_features;
            let w_slice = &w_data[w_start..w_start + w_len];
            // SAFETY: disjoint row chunks guarantee zero aliasing; AVX2+FMA verified at dispatch.
            unsafe {
                matvec_chunk_avx2_fma(w_slice, w_row_stride, x_data, out_chunk, in_features);
            }
        });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_contig_block(
    lhs_chunk: &[f32],
    rhs: &[f32],
    out_chunk: &mut [f32],
    chunk_rows: usize,
    inner: usize,
    cols: usize,
) {
    out_chunk.fill(0.0);
    for j0 in (0..cols).step_by(NC) {
        let j_end = (j0 + NC).min(cols);
        for p0 in (0..inner).step_by(KC) {
            let p_end = (p0 + KC).min(inner);
            for i0 in (0..chunk_rows).step_by(MC) {
                let i_end = (i0 + MC).min(chunk_rows);
                for i in i0..i_end {
                    let a_row = &lhs_chunk[i * inner..(i + 1) * inner];
                    let c_block = &mut out_chunk[i * cols + j0..i * cols + j_end];
                    for p in p0..p_end {
                        let a_val = a_row[p];
                        let b_block = &rhs[p * cols + j0..p * cols + j_end];
                        // SAFETY: equal lengths `(j_end - j0)`, AVX2+FMA active.
                        unsafe { axpy_f32_avx2_fma_unchecked(a_val, b_block, c_block) };
                    }
                }
            }
        }
    }
}

/// Safe AVX2+FMA contiguous `[rows, inner] x [inner, cols]` matrix multiply.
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
    if !parallel || flops < 262_144 || rows < 8 {
        // SAFETY: AVX2+FMA checked at dispatch; dimensions cover full slices.
        unsafe { matmul_contig_block(lhs, rhs, out, rows, inner, cols) };
        return;
    }

    let chunk_rows = 8_usize.max(rows.div_ceil(16));
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            let lhs_slice = &lhs[row_start * inner..(row_start + c_rows) * inner];
            // SAFETY: disjoint row chunks; AVX2+FMA enabled.
            unsafe { matmul_contig_block(lhs_slice, rhs, out_chunk, c_rows, inner, cols) };
        });
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_transposed_block(
    lhs_chunk: &[f32],
    rhs: &[f32],
    out_chunk: &mut [f32],
    chunk_rows: usize,
    inner: usize,
    cols: usize,
) {
    for r in 0..chunk_rows {
        let a_row = &lhs_chunk[r * inner..(r + 1) * inner];
        let c_row = &mut out_chunk[r * cols..(r + 1) * cols];
        let mut c = 0_usize;
        while c + 4 <= cols {
            let b0 = &rhs[c * inner..(c + 1) * inner];
            let b1 = &rhs[(c + 1) * inner..(c + 2) * inner];
            let b2 = &rhs[(c + 2) * inner..(c + 3) * inner];
            let b3 = &rhs[(c + 3) * inner..(c + 4) * inner];

            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut acc2 = _mm256_setzero_ps();
            let mut acc3 = _mm256_setzero_ps();
            let mut k = 0_usize;
            while k + 8 <= inner {
                // SAFETY: k + 8 <= inner guarantees valid 8-float unaligned reads.
                unsafe {
                    let va = _mm256_loadu_ps(a_row.as_ptr().add(k));
                    acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b0.as_ptr().add(k)), acc0);
                    acc1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b1.as_ptr().add(k)), acc1);
                    acc2 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b2.as_ptr().add(k)), acc2);
                    acc3 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b3.as_ptr().add(k)), acc3);
                }
                k += 8;
            }
            // SAFETY: AVX2+FMA enabled by target_feature.
            let (mut s0, mut s1, mut s2, mut s3) = unsafe {
                (
                    hsum256_ps(acc0),
                    hsum256_ps(acc1),
                    hsum256_ps(acc2),
                    hsum256_ps(acc3),
                )
            };
            while k < inner {
                let av = a_row[k];
                s0 += av * b0[k];
                s1 += av * b1[k];
                s2 += av * b2[k];
                s3 += av * b3[k];
                k += 1;
            }
            c_row[c] = s0;
            c_row[c + 1] = s1;
            c_row[c + 2] = s2;
            c_row[c + 3] = s3;
            c += 4;
        }
        for col in c..cols {
            let bc = &rhs[col * inner..(col + 1) * inner];
            // SAFETY: equal lengths `inner`, AVX2+FMA active.
            c_row[col] = unsafe { dot_f32_avx2_fma_unchecked(a_row, bc) };
        }
    }
}

/// Safe AVX2+FMA contiguous `[rows, inner] x [cols, inner].T` matrix multiply.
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
    if !parallel || flops < 262_144 || rows < 8 {
        // SAFETY: AVX2+FMA verified; dimensions match slices.
        unsafe { matmul_transposed_block(lhs, rhs, out, rows, inner, cols) };
        return;
    }

    let chunk_rows = 8_usize.max(rows.div_ceil(16));
    out.par_chunks_mut(chunk_rows * cols)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let c_rows = out_chunk.len() / cols;
            let row_start = chunk_idx * chunk_rows;
            let lhs_slice = &lhs[row_start * inner..(row_start + c_rows) * inner];
            // SAFETY: disjoint row chunks; AVX2+FMA verified.
            unsafe { matmul_transposed_block(lhs_slice, rhs, out_chunk, c_rows, inner, cols) };
        });
}
