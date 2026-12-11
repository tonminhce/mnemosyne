//! Cache-blocked, register-tiled, 100% safe CPU kernels (Phase 3A).
//!
//! These kernels match [`crate::kernels::scalar`] mathematically within
//! `docs/methodology.md` tolerances while reorganizing loop order and memory
//! access patterns for L1d/L2 cache locality and LLVM auto-vectorization:
//! - Contiguous `[M, K] x [K, N]` uses `(MC=64, KC=128, NC=64)` loop-interchanged
//!   `i, p, j` tiling so inner `j` streams sequentially across `rhs` and `out`.
//! - Transposed `[M, K] x [N, K].T` (`rhs_row_stride == 1`) uses a 4x4
//!   register-blocked, 4-way K-unrolled dot micro-kernel over unit-stride slices.
//! - Contiguous `matvec` processes 4 output rows simultaneously with 4-way K unrolling
//!   to reuse `input` across rows and break FP add loop-carried latency chains.
//! - Non-contiguous strided inputs fall back transparently to [`crate::kernels::scalar`].

use mnemosyne_core::{LayoutOdometer, Result, Tensor};

use crate::kernels::scalar::{
    self, ensure_cpu_f32, validate_linear, validate_matmul, validate_matvec, validate_rmsnorm,
    validate_softmax,
};

const MC: usize = 64;
const KC: usize = 128;
const NC: usize = 64;

#[inline]
fn dot_unit_stride_unrolled4(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut acc0 = 0.0_f32;
    let mut acc1 = 0.0_f32;
    let mut acc2 = 0.0_f32;
    let mut acc3 = 0.0_f32;

    let lhs_chunks = lhs.chunks_exact(4);
    let rhs_chunks = rhs.chunks_exact(4);
    let lhs_rem = lhs_chunks.remainder();
    let rhs_rem = rhs_chunks.remainder();

    for (lc, rc) in lhs_chunks.zip(rhs_chunks) {
        acc0 += lc[0] * rc[0];
        acc1 += lc[1] * rc[1];
        acc2 += lc[2] * rc[2];
        acc3 += lc[3] * rc[3];
    }

    let mut tail = (acc0 + acc1) + (acc2 + acc3);
    for (&lv, &rv) in lhs_rem.iter().zip(rhs_rem) {
        tail += lv * rv;
    }
    tail
}

/// Cache-blocked `i, p, j` matrix multiplication for contiguous row-major
/// `lhs [rows, inner]` and `rhs [inner, cols]`.
pub fn matmul_2d_contig_into(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    out.fill(0.0);

    for j0 in (0..cols).step_by(NC) {
        let j_end = (j0 + NC).min(cols);
        for p0 in (0..inner).step_by(KC) {
            let p_end = (p0 + KC).min(inner);
            for i0 in (0..rows).step_by(MC) {
                let i_end = (i0 + MC).min(rows);
                for i in i0..i_end {
                    let a_row = &lhs[i * inner..(i + 1) * inner];
                    let c_block = &mut out[i * cols + j0..i * cols + j_end];
                    for p in p0..p_end {
                        let a_val = a_row[p];
                        let b_block = &rhs[p * cols + j0..p * cols + j_end];
                        for (c_dst, &b_val) in c_block.iter_mut().zip(b_block) {
                            *c_dst += a_val * b_val;
                        }
                    }
                }
            }
        }
    }
}

/// 4x4 register-blocked, 4-way K-unrolled matrix multiplication for contiguous
/// `lhs [rows, inner]` and contiguous transposed weights `rhs [cols, inner].T`
/// (`rhs_row_stride == 1, rhs_col_stride == inner`).
pub fn matmul_2d_transposed_rhs_into(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    rows: usize,
    inner: usize,
    cols: usize,
) {
    let mut row_idx = 0_usize;
    while row_idx + 4 <= rows {
        let a0 = &lhs[row_idx * inner..(row_idx + 1) * inner];
        let a1 = &lhs[(row_idx + 1) * inner..(row_idx + 2) * inner];
        let a2 = &lhs[(row_idx + 2) * inner..(row_idx + 3) * inner];
        let a3 = &lhs[(row_idx + 3) * inner..(row_idx + 4) * inner];

        let mut col_idx = 0_usize;
        while col_idx + 4 <= cols {
            let b0 = &rhs[col_idx * inner..(col_idx + 1) * inner];
            let b1 = &rhs[(col_idx + 1) * inner..(col_idx + 2) * inner];
            let b2 = &rhs[(col_idx + 2) * inner..(col_idx + 3) * inner];
            let b3 = &rhs[(col_idx + 3) * inner..(col_idx + 4) * inner];

            let (r0, r1, r2, r3) = dot_4x4_tile(a0, a1, a2, a3, b0, b1, b2, b3);
            out[row_idx * cols + col_idx..row_idx * cols + col_idx + 4].copy_from_slice(&r0);
            out[(row_idx + 1) * cols + col_idx..(row_idx + 1) * cols + col_idx + 4]
                .copy_from_slice(&r1);
            out[(row_idx + 2) * cols + col_idx..(row_idx + 2) * cols + col_idx + 4]
                .copy_from_slice(&r2);
            out[(row_idx + 3) * cols + col_idx..(row_idx + 3) * cols + col_idx + 4]
                .copy_from_slice(&r3);
            col_idx += 4;
        }
        for c in col_idx..cols {
            let bc = &rhs[c * inner..(c + 1) * inner];
            out[row_idx * cols + c] = dot_unit_stride_unrolled4(a0, bc);
            out[(row_idx + 1) * cols + c] = dot_unit_stride_unrolled4(a1, bc);
            out[(row_idx + 2) * cols + c] = dot_unit_stride_unrolled4(a2, bc);
            out[(row_idx + 3) * cols + c] = dot_unit_stride_unrolled4(a3, bc);
        }
        row_idx += 4;
    }

    for r in row_idx..rows {
        let ar = &lhs[r * inner..(r + 1) * inner];
        for c in 0..cols {
            let bc = &rhs[c * inner..(c + 1) * inner];
            out[r * cols + c] = dot_unit_stride_unrolled4(ar, bc);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dot_4x4_tile(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b0: &[f32],
    b1: &[f32],
    b2: &[f32],
    b3: &[f32],
) -> ([f32; 4], [f32; 4], [f32; 4], [f32; 4]) {
    let mut c0 = [0.0_f32; 4];
    let mut c1 = [0.0_f32; 4];
    let mut c2 = [0.0_f32; 4];
    let mut c3 = [0.0_f32; 4];

    for p in 0..a0.len() {
        let va0 = a0[p];
        let va1 = a1[p];
        let va2 = a2[p];
        let va3 = a3[p];
        let vb0 = b0[p];
        let vb1 = b1[p];
        let vb2 = b2[p];
        let vb3 = b3[p];

        c0[0] += va0 * vb0;
        c0[1] += va0 * vb1;
        c0[2] += va0 * vb2;
        c0[3] += va0 * vb3;

        c1[0] += va1 * vb0;
        c1[1] += va1 * vb1;
        c1[2] += va1 * vb2;
        c1[3] += va1 * vb3;

        c2[0] += va2 * vb0;
        c2[1] += va2 * vb1;
        c2[2] += va2 * vb2;
        c2[3] += va2 * vb3;

        c3[0] += va3 * vb0;
        c3[1] += va3 * vb1;
        c3[2] += va3 * vb2;
        c3[3] += va3 * vb3;
    }

    (c0, c1, c2, c3)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_2d_blocked(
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
    let lhs_contig = (rows <= 1 || lhs_row_stride == inner) && (inner <= 1 || lhs_col_stride == 1);
    let rhs_contig = (inner <= 1 || rhs_row_stride == cols) && (cols <= 1 || rhs_col_stride == 1);
    let rhs_trans_contig =
        (inner <= 1 || rhs_row_stride == 1) && (cols <= 1 || rhs_col_stride == inner);

    if lhs_contig && rhs_contig {
        let a = &lhs_data[lhs_off..lhs_off + rows * inner];
        let b = &rhs_data[rhs_off..rhs_off + inner * cols];
        matmul_2d_contig_into(a, b, out, rows, inner, cols);
    } else if lhs_contig && rhs_trans_contig {
        let a = &lhs_data[lhs_off..lhs_off + rows * inner];
        let b = &rhs_data[rhs_off..rhs_off + cols * inner];
        matmul_2d_transposed_rhs_into(a, b, out, rows, inner, cols);
    } else {
        for i in 0..rows {
            let lr = lhs_off + i * lhs_row_stride;
            let orow = i * cols;
            for j in 0..cols {
                let rc = rhs_off + j * rhs_col_stride;
                let mut acc = 0.0_f32;
                for p in 0..inner {
                    acc += lhs_data[lr + p * lhs_col_stride] * rhs_data[rc + p * rhs_row_stride];
                }
                out[orow + j] = acc;
            }
        }
    }
}

/// Cache-blocked, safe CPU matrix multiplication (`[..., M, K] x [..., K, N] -> [..., M, N]`).
pub fn matmul_blocked_into(lhs: &Tensor, rhs: &Tensor, out: &mut [f32]) -> Result<()> {
    let lhs_data = ensure_cpu_f32(lhs, "matmul_blocked")?;
    let rhs_data = ensure_cpu_f32(rhs, "matmul_blocked")?;
    let plan = validate_matmul(lhs, rhs)?;
    let out_numel = plan.out_shape.checked_num_elements()?;
    if out.len() != out_numel {
        return scalar::matmul_into(lhs, rhs, out);
    }
    if out_numel == 0 {
        return Ok(());
    }
    if plan.k == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let l_rank = lhs.rank();
    let r_rank = rhs.rank();
    let lhs_rs = lhs.strides().as_slice()[l_rank - 2];
    let lhs_cs = lhs.strides().as_slice()[l_rank - 1];
    let rhs_rs = rhs.strides().as_slice()[r_rank - 2];
    let rhs_cs = rhs.strides().as_slice()[r_rank - 1];

    if plan.batch_shape.rank() == 0 {
        dispatch_2d_blocked(
            lhs_data,
            lhs.storage_offset(),
            lhs_rs,
            lhs_cs,
            rhs_data,
            rhs.storage_offset(),
            rhs_rs,
            rhs_cs,
            out,
            plan.m,
            plan.k,
            plan.n,
        );
        return Ok(());
    }

    let batch_dims = plan.batch_shape.dims();
    let l_bst = plan.lhs_batch_strides.as_slice();
    let r_bst = plan.rhs_batch_strides.as_slice();
    let mut lhs_off = lhs.storage_offset();
    let mut rhs_off = rhs.storage_offset();
    let mut odom = LayoutOdometer::new(batch_dims.len());
    let mat_out_stride = plan.m * plan.n;

    for b in 0..plan.batch_numel {
        let out_slice = &mut out[b * mat_out_stride..(b + 1) * mat_out_stride];
        dispatch_2d_blocked(
            lhs_data, lhs_off, lhs_rs, lhs_cs, rhs_data, rhs_off, rhs_rs, rhs_cs, out_slice,
            plan.m, plan.k, plan.n,
        );
        let _ = odom.advance_pair(batch_dims, l_bst, &mut lhs_off, r_bst, &mut rhs_off);
    }

    Ok(())
}

/// 4-row blocked, 4-way K-unrolled `matvec` for contiguous weight rows and input vector.
pub fn matvec_unit_rows_into(
    w_data: &[f32],
    w_row_stride: usize,
    x_data: &[f32],
    out: &mut [f32],
    out_features: usize,
    in_features: usize,
) {
    let mut row = 0_usize;
    while row + 4 <= out_features {
        let r0 = &w_data[row * w_row_stride..row * w_row_stride + in_features];
        let r1 = &w_data[(row + 1) * w_row_stride..(row + 1) * w_row_stride + in_features];
        let r2 = &w_data[(row + 2) * w_row_stride..(row + 2) * w_row_stride + in_features];
        let r3 = &w_data[(row + 3) * w_row_stride..(row + 3) * w_row_stride + in_features];

        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;

        let mut k = 0_usize;
        while k + 4 <= in_features {
            let x0 = x_data[k];
            let x1 = x_data[k + 1];
            let x2 = x_data[k + 2];
            let x3 = x_data[k + 3];

            acc0 += r0[k] * x0 + r0[k + 1] * x1 + r0[k + 2] * x2 + r0[k + 3] * x3;
            acc1 += r1[k] * x0 + r1[k + 1] * x1 + r1[k + 2] * x2 + r1[k + 3] * x3;
            acc2 += r2[k] * x0 + r2[k + 1] * x1 + r2[k + 2] * x2 + r2[k + 3] * x3;
            acc3 += r3[k] * x0 + r3[k + 1] * x1 + r3[k + 2] * x2 + r3[k + 3] * x3;
            k += 4;
        }
        for rem in k..in_features {
            let xv = x_data[rem];
            acc0 += r0[rem] * xv;
            acc1 += r1[rem] * xv;
            acc2 += r2[rem] * xv;
            acc3 += r3[rem] * xv;
        }
        out[row] = acc0;
        out[row + 1] = acc1;
        out[row + 2] = acc2;
        out[row + 3] = acc3;
        row += 4;
    }

    for r in row..out_features {
        let rr = &w_data[r * w_row_stride..r * w_row_stride + in_features];
        out[r] = dot_unit_stride_unrolled4(rr, x_data);
    }
}

/// Safe cache/register-blocked `matvec` with transparent scalar fallback for strided views.
pub fn matvec_blocked_into(weight: &Tensor, input: &Tensor, out: &mut [f32]) -> Result<()> {
    let w_data = ensure_cpu_f32(weight, "matvec_blocked")?;
    let x_data = ensure_cpu_f32(input, "matvec_blocked")?;
    let (out_features, in_features) = validate_matvec(weight, input)?;
    if out.len() != out_features {
        return scalar::matvec_into(weight, input, out);
    }
    if out_features == 0 {
        return Ok(());
    }
    if in_features == 0 {
        out.fill(0.0);
        return Ok(());
    }

    let w_col_stride = weight.strides().as_slice()[1];
    let x_stride = input.strides().as_slice()[0];
    if in_features <= 1 || (w_col_stride == 1 && x_stride == 1) {
        let w_off = weight.storage_offset();
        let w_row_stride = weight.strides().as_slice()[0];
        let x_off = input.storage_offset();
        matvec_unit_rows_into(
            &w_data[w_off..],
            w_row_stride,
            &x_data[x_off..x_off + in_features],
            out,
            out_features,
            in_features,
        );
        Ok(())
    } else {
        scalar::matvec_into(weight, input, out)
    }
}

/// Cache/register-blocked `linear` (`[..., in_features] x [out_features, in_features]^T + bias`).
pub fn linear_blocked_into(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &mut [f32],
) -> Result<()> {
    let x_data = ensure_cpu_f32(input, "linear_blocked")?;
    let w_data = ensure_cpu_f32(weight, "linear_blocked")?;
    let (out_shape, out_features, in_features) = validate_linear(input, weight, bias)?;
    let out_numel = out_shape.checked_num_elements()?;
    if out.len() != out_numel {
        return scalar::linear_into(input, weight, bias, out);
    }
    if out_numel == 0 {
        return Ok(());
    }
    if !input.is_contiguous() || !weight.is_contiguous() {
        return scalar::linear_into(input, weight, bias, out);
    }

    let outer_count = out_numel / out_features;
    if in_features == 0 {
        out.fill(0.0);
    } else {
        let x_slice =
            &x_data[input.storage_offset()..input.storage_offset() + outer_count * in_features];
        let w_slice =
            &w_data[weight.storage_offset()..weight.storage_offset() + out_features * in_features];
        if outer_count == 1 {
            matvec_unit_rows_into(
                w_slice,
                in_features,
                x_slice,
                out,
                out_features,
                in_features,
            );
        } else {
            matmul_2d_transposed_rhs_into(
                x_slice,
                w_slice,
                out,
                outer_count,
                in_features,
                out_features,
            );
        }
    }

    if let Some(b) = bias {
        if !b.is_contiguous() {
            return scalar::linear_into(input, weight, bias, out);
        }
        let b_data = ensure_cpu_f32(b, "linear_blocked")?;
        let b_slice = &b_data[b.storage_offset()..b.storage_offset() + out_features];
        for row in 0..outer_count {
            let row_slice = &mut out[row * out_features..(row + 1) * out_features];
            for (dst, &bv) in row_slice.iter_mut().zip(b_slice) {
                *dst += bv;
            }
        }
    }

    Ok(())
}

/// Fast contiguous `RMSNorm` over final axis, delegating strided layouts to scalar reference.
#[allow(clippy::cast_precision_loss)]
pub fn rmsnorm_fast_into(
    input: &Tensor,
    weight: Option<&Tensor>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    let (outer_count, last_dim) = validate_rmsnorm(input, weight, eps)?;
    let numel = outer_count * last_dim;
    if out.len() != numel || !input.is_contiguous() || weight.is_some_and(|w| !w.is_contiguous()) {
        return scalar::rmsnorm_into(input, weight, eps, out);
    }
    if numel == 0 {
        return Ok(());
    }

    let src = ensure_cpu_f32(input, "rmsnorm_fast")?;
    let x_all = &src[input.storage_offset()..input.storage_offset() + numel];
    let w_slice = match weight {
        Some(w) => {
            let ws = ensure_cpu_f32(w, "rmsnorm_fast")?;
            Some(&ws[w.storage_offset()..w.storage_offset() + last_dim])
        }
        None => None,
    };
    let inv_dim = 1.0_f32 / (last_dim as f32);

    for row in 0..outer_count {
        let xr = &x_all[row * last_dim..(row + 1) * last_dim];
        let mut s0 = 0.0_f32;
        let mut s1 = 0.0_f32;
        let mut s2 = 0.0_f32;
        let mut s3 = 0.0_f32;
        let chunks = xr.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            s0 += c[0] * c[0];
            s1 += c[1] * c[1];
            s2 += c[2] * c[2];
            s3 += c[3] * c[3];
        }
        let mut sum_sq = (s0 + s1) + (s2 + s3);
        for &v in rem {
            sum_sq += v * v;
        }
        let inv_rms = 1.0_f32 / (sum_sq * inv_dim + eps).sqrt();
        let out_row = &mut out[row * last_dim..(row + 1) * last_dim];
        if let Some(w) = w_slice {
            for ((dst, &xv), &gv) in out_row.iter_mut().zip(xr).zip(w) {
                *dst = xv * inv_rms * gv;
            }
        } else {
            for (dst, &xv) in out_row.iter_mut().zip(xr) {
                *dst = xv * inv_rms;
            }
        }
    }
    Ok(())
}

/// Fast contiguous last-axis softmax, falling back to `scalar::softmax_into` otherwise.
pub fn softmax_fast_into(input: &Tensor, axis: usize, out: &mut [f32]) -> Result<()> {
    let numel = validate_softmax(input, axis)?;
    if out.len() != numel || !input.is_contiguous() || axis + 1 != input.rank() {
        return scalar::softmax_into(input, axis, out);
    }
    if numel == 0 {
        return Ok(());
    }
    let last_dim = input.shape().dims()[axis];
    let outer_count = numel / last_dim;
    let src = ensure_cpu_f32(input, "softmax_fast")?;
    let x_all = &src[input.storage_offset()..input.storage_offset() + numel];

    for row in 0..outer_count {
        let xr = &x_all[row * last_dim..(row + 1) * last_dim];
        let out_row = &mut out[row * last_dim..(row + 1) * last_dim];
        let mut max_val = f32::NEG_INFINITY;
        let mut has_nan = false;
        for &v in xr {
            if v.is_nan() {
                has_nan = true;
                break;
            }
            if v > max_val {
                max_val = v;
            }
        }
        if has_nan || !max_val.is_finite() {
            out_row.fill(f32::NAN);
            continue;
        }
        let mut sum = 0.0_f32;
        for (dst, &xv) in out_row.iter_mut().zip(xr) {
            let e = (xv - max_val).exp();
            *dst = e;
            sum += e;
        }
        let inv_sum = 1.0_f32 / sum;
        for dst in out_row.iter_mut() {
            *dst *= inv_sum;
        }
    }
    Ok(())
}
