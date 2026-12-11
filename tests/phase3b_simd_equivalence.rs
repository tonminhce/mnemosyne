//! Equivalence tests proving Phase 3B runtime-dispatched SIMD kernels (`Avx2Fma` / `ArmNeon`)
//! match `kernels::scalar` across edge vector lengths, rectangular/transposed/batched matmul,
//! `matvec`, `linear`, `rmsnorm`, `add`, `mul`, `dot_f32`, `axpy_f32`, and multi-thread runs.

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, Tensor};
use mnemosyne_cpu::dispatch::{
    ExecutionConfig, active_kernel_tier, add_with_config_into, axpy_f32_with_tier,
    dot_f32_with_tier, linear_with_config_into, matmul_with_config_into, matvec_with_config_into,
    mul_with_config_into, rmsnorm_with_config_into,
};
use mnemosyne_cpu::kernels::scalar;

#[allow(clippy::cast_precision_loss)]
fn deterministic_vec(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 41 + 7) % 211) as f32 - 105.0) * 0.012 + seed)
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let abs = (a - e).abs();
        let rel = abs / e.abs().max(1e-12);
        assert!(
            abs <= atol || rel <= rtol,
            "{ctx} [{idx}]: actual={a} vs scalar={e} (abs={abs:e}, rel={rel:e})"
        );
    }
}

#[test]
fn simd_dot_axpy_add_mul_and_rmsnorm_match_scalar_across_edge_lengths() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let active = active_kernel_tier();
    let cfg_1t = ExecutionConfig {
        tier: Some(active),
        num_threads: Some(1),
    };

    for &len in &[
        0_usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 257, 1024,
    ] {
        let va = deterministic_vec(len, 0.03);
        let vb = deterministic_vec(len, -0.02);

        // dot_f32
        let dot_ref: f32 = va.iter().zip(&vb).map(|(x, y)| x * y).sum();
        let dot_simd = dot_f32_with_tier(&va, &vb, active);
        assert_close(
            &[dot_simd],
            &[dot_ref],
            1e-4,
            1e-4,
            &format!("dot len={len}"),
        );

        // axpy_f32
        let mut y_ref = va.clone();
        for (dst, &x) in y_ref.iter_mut().zip(&vb) {
            *dst += 0.375 * x;
        }
        let mut y_simd = va.clone();
        axpy_f32_with_tier(0.375, &vb, &mut y_simd, active);
        assert_close(&y_simd, &y_ref, 1e-6, 1e-5, &format!("axpy len={len}"));

        let ta = Tensor::from_vec(va, [len], MemoryCategory::Activations, &ledger).expect("ta");
        let tb = Tensor::from_vec(vb, [len], MemoryCategory::Activations, &ledger).expect("tb");
        let mut ref_buf = vec![0.0_f32; len];
        let mut simd_buf = vec![0.0_f32; len];

        scalar::add_into(&ta, &tb, &mut ref_buf).expect("add ref");
        add_with_config_into(&ta, &tb, &mut simd_buf, cfg_1t).expect("add simd");
        assert_close(&simd_buf, &ref_buf, 1e-6, 1e-5, &format!("add len={len}"));

        scalar::mul_into(&ta, &tb, &mut ref_buf).expect("mul ref");
        mul_with_config_into(&ta, &tb, &mut simd_buf, cfg_1t).expect("mul simd");
        assert_close(&simd_buf, &ref_buf, 1e-6, 1e-5, &format!("mul len={len}"));

        if len > 0 {
            let tw = Tensor::from_vec(
                deterministic_vec(len, 1.0),
                [len],
                MemoryCategory::Weights,
                &ledger,
            )
            .expect("tw");
            scalar::rmsnorm_into(&ta, Some(&tw), 1e-5, &mut ref_buf).expect("rms ref");
            rmsnorm_with_config_into(&ta, Some(&tw), 1e-5, &mut simd_buf, cfg_1t)
                .expect("rms simd");
            assert_close(
                &simd_buf,
                &ref_buf,
                1e-5,
                1e-4,
                &format!("rmsnorm len={len}"),
            );
        }
    }
}

#[test]
#[allow(clippy::similar_names, clippy::too_many_lines)]
fn simd_matmul_matvec_and_linear_match_scalar_single_and_multithreaded() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let active = active_kernel_tier();
    let cfg_1t = ExecutionConfig {
        tier: Some(active),
        num_threads: Some(1),
    };
    let cfg_mt = ExecutionConfig {
        tier: Some(active),
        num_threads: Some(4),
    };

    for &(m, k, n) in &[
        (1_usize, 7_usize, 9_usize),
        (9, 17, 33),
        (17, 65, 31),
        (40, 129, 68),
    ] {
        let lhs = Tensor::from_vec(
            deterministic_vec(m * k, 0.02),
            [m, k],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("lhs");
        let rhs = Tensor::from_vec(
            deterministic_vec(k * n, -0.02),
            [k, n],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("rhs");
        let rhs_t = Tensor::from_vec(
            deterministic_vec(n * k, 0.015),
            [n, k],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("rhs_raw")
        .transpose(0, 1)
        .expect("rhs_t");

        let mut ref_buf = vec![0.0_f32; m * n];
        let mut s1_buf = vec![0.0_f32; m * n];
        let mut mt_buf = vec![0.0_f32; m * n];

        scalar::matmul_into(&lhs, &rhs, &mut ref_buf).expect("mm scalar");
        matmul_with_config_into(&lhs, &rhs, &mut s1_buf, cfg_1t).expect("mm 1t");
        matmul_with_config_into(&lhs, &rhs, &mut mt_buf, cfg_mt).expect("mm mt");
        assert_close(&s1_buf, &ref_buf, 1e-4, 1e-4, &format!("mm 1t {m}x{k}x{n}"));
        assert_close(&mt_buf, &ref_buf, 1e-4, 1e-4, &format!("mm mt {m}x{k}x{n}"));

        scalar::matmul_into(&lhs, &rhs_t, &mut ref_buf).expect("mmT scalar");
        matmul_with_config_into(&lhs, &rhs_t, &mut s1_buf, cfg_1t).expect("mmT 1t");
        matmul_with_config_into(&lhs, &rhs_t, &mut mt_buf, cfg_mt).expect("mmT mt");
        assert_close(
            &s1_buf,
            &ref_buf,
            1e-4,
            1e-4,
            &format!("mmT 1t {m}x{k}x{n}"),
        );
        assert_close(
            &mt_buf,
            &ref_buf,
            1e-4,
            1e-4,
            &format!("mmT mt {m}x{k}x{n}"),
        );
    }

    // Matvec + Linear across parallel threshold (576 x 576 = 331_776 >= 65_536)
    let (out_f, in_f) = (576_usize, 576_usize);
    let w = Tensor::from_vec(
        deterministic_vec(out_f * in_f, 0.01),
        [out_f, in_f],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("w");
    let x = Tensor::from_vec(
        deterministic_vec(in_f, -0.02),
        [in_f],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("x");
    let bias = Tensor::from_vec(
        deterministic_vec(out_f, 0.2),
        [out_f],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("bias");

    let mut mv_ref = vec![0.0_f32; out_f];
    let mut mv_1t = vec![0.0_f32; out_f];
    let mut mv_mt = vec![0.0_f32; out_f];
    scalar::matvec_into(&w, &x, &mut mv_ref).expect("mv scalar");
    matvec_with_config_into(&w, &x, &mut mv_1t, cfg_1t).expect("mv 1t");
    matvec_with_config_into(&w, &x, &mut mv_mt, cfg_mt).expect("mv mt");
    assert_close(&mv_1t, &mv_ref, 1e-4, 1e-4, "matvec 576x576 1t");
    assert_close(&mv_mt, &mv_ref, 1e-4, 1e-4, "matvec 576x576 mt");

    let x2d = Tensor::from_vec(
        deterministic_vec(12 * in_f, 0.03),
        [12, in_f],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("x2d");
    let mut lin_ref = vec![0.0_f32; 12 * out_f];
    let mut lin_mt = vec![0.0_f32; 12 * out_f];
    scalar::linear_into(&x2d, &w, Some(&bias), &mut lin_ref).expect("lin ref");
    linear_with_config_into(&x2d, &w, Some(&bias), &mut lin_mt, cfg_mt).expect("lin mt");
    assert_close(&lin_mt, &lin_ref, 1e-4, 1e-4, "linear 12x576->576 mt");
}
