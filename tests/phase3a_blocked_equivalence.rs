//! Equivalence tests proving Phase 3A safe cache-blocked kernels match Phase 2A/2B scalar references
//! across prime, odd, tile-boundary, transposed, batched, and zero-sized inputs.

use mnemosyne_core::{MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::ScratchWorkspace;
use mnemosyne_cpu::kernels::{blocked, scalar};

#[allow(clippy::cast_precision_loss)]
fn deterministic_vec(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + 13) % 199) as f32 - 99.0) * 0.015 + seed)
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let abs = (a - e).abs();
        let rel = abs / e.abs().max(1e-12);
        assert!(
            abs <= atol || rel <= rtol,
            "{ctx} [{idx}]: blocked={a} vs scalar={e} (abs={abs:e}, rel={rel:e})"
        );
    }
}

#[test]
fn blocked_matmul_matches_scalar_across_boundary_shapes() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let shapes = [
        (0_usize, 5_usize, 3_usize),
        (3, 0, 4),
        (1, 1, 1),
        (3, 7, 15),
        (16, 17, 31),
        (63, 64, 65),
        (127, 129, 65),
        (68, 132, 70),
    ];

    for (m, k, n) in shapes {
        let lhs = Tensor::from_vec(
            deterministic_vec(m * k, 0.05),
            [m, k],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("lhs");
        let rhs = Tensor::from_vec(
            deterministic_vec(k * n, -0.04),
            [k, n],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("rhs");

        let mut expected = vec![0.0_f32; m * n];
        let mut actual = vec![0.0_f32; m * n];
        scalar::matmul_into(&lhs, &rhs, &mut expected).expect("scalar");
        blocked::matmul_blocked_into(&lhs, &rhs, &mut actual).expect("blocked");
        assert_close(
            &actual,
            &expected,
            1e-4,
            1e-4,
            &format!("contig {m}x{k}x{n}"),
        );

        // Also test transposed [N, K].T contiguous weight layout and batched [2, M, K] x [1, N, K].T
        let rhs_raw = Tensor::from_vec(
            deterministic_vec(n * k, 0.03),
            [n, k],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("rhs_raw");
        let rhs_t = rhs_raw.transpose(0, 1).expect("rhs_t");
        scalar::matmul_into(&lhs, &rhs_t, &mut expected).expect("scalar T");
        blocked::matmul_blocked_into(&lhs, &rhs_t, &mut actual).expect("blocked T");
        assert_close(
            &actual,
            &expected,
            1e-4,
            1e-4,
            &format!("trans {m}x{k}x{n}"),
        );
    }

    // Batched broadcast [3, 17, 33] x [1, 19, 33].T
    let b_lhs = Tensor::from_vec(
        deterministic_vec(3 * 17 * 33, 0.02),
        [3, 17, 33],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("b_lhs");
    let b_rhs = Tensor::from_vec(
        deterministic_vec(19 * 33, -0.02),
        [1, 19, 33],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("b_rhs")
    .transpose(1, 2)
    .expect("b_rhs_t");
    let mut b_exp = vec![0.0_f32; 3 * 17 * 19];
    let mut b_act = vec![0.0_f32; 3 * 17 * 19];
    scalar::matmul_into(&b_lhs, &b_rhs, &mut b_exp).expect("b scalar");
    blocked::matmul_blocked_into(&b_lhs, &b_rhs, &mut b_act).expect("b blocked");
    assert_close(&b_act, &b_exp, 1e-4, 1e-4, "batched [3,17,33]x[1,33,19]");
}

#[test]
fn blocked_matvec_linear_rmsnorm_and_softmax_match_scalar() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    for &(out_f, in_f) in &[(0_usize, 8_usize), (5, 0), (1, 1), (7, 15), (65, 131)] {
        let w = Tensor::from_vec(
            deterministic_vec(out_f * in_f, 0.03),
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
        let mut exp = vec![0.0_f32; out_f];
        let mut act = vec![0.0_f32; out_f];
        scalar::matvec_into(&w, &x, &mut exp).expect("mv scalar");
        blocked::matvec_blocked_into(&w, &x, &mut act).expect("mv blocked");
        assert_close(&act, &exp, 1e-4, 1e-4, &format!("matvec {out_f}x{in_f}"));

        let bias = Tensor::from_vec(
            deterministic_vec(out_f, 0.1),
            [out_f],
            MemoryCategory::Weights,
            &ledger,
        )
        .expect("bias");
        let x_batch = Tensor::from_vec(
            deterministic_vec(5 * in_f, 0.04),
            [5, in_f],
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("x_batch");
        let mut lin_exp = vec![0.0_f32; 5 * out_f];
        let mut lin_act = vec![0.0_f32; 5 * out_f];
        scalar::linear_into(&x_batch, &w, Some(&bias), &mut lin_exp).expect("lin scalar");
        blocked::linear_blocked_into(&x_batch, &w, Some(&bias), &mut lin_act).expect("lin blocked");
        assert_close(
            &lin_act,
            &lin_exp,
            1e-4,
            1e-4,
            &format!("linear 5x{in_f}->{out_f}"),
        );
    }

    let x_norm = Tensor::from_vec(
        deterministic_vec(7 * 131, 0.0),
        [7, 131],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("x_norm");
    let gamma = Tensor::from_vec(
        deterministic_vec(131, 1.0),
        [131],
        MemoryCategory::Weights,
        &ledger,
    )
    .expect("gamma");
    let mut rms_exp = vec![0.0_f32; 7 * 131];
    let mut rms_act = vec![0.0_f32; 7 * 131];
    scalar::rmsnorm_into(&x_norm, Some(&gamma), 1e-5, &mut rms_exp).expect("rms scalar");
    blocked::rmsnorm_fast_into(&x_norm, Some(&gamma), 1e-5, &mut rms_act).expect("rms fast");
    assert_close(&rms_act, &rms_exp, 1e-5, 1e-4, "rmsnorm 7x131");

    let mut sm_exp = vec![0.0_f32; 7 * 131];
    let mut sm_act = vec![0.0_f32; 7 * 131];
    scalar::softmax_into(&x_norm, 1, &mut sm_exp).expect("sm scalar");
    blocked::softmax_fast_into(&x_norm, 1, &mut sm_act).expect("sm fast");
    assert_close(&sm_act, &sm_exp, 1e-5, 1e-4, "softmax 7x131");
}

#[test]
fn scratch_workspace_tracks_budget_and_reuses_allocation() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(1024));
    let mut ws = ScratchWorkspace::with_capacity(64, &ledger).expect("64 elems = 256B");
    assert_eq!(ws.reserved_bytes(), 256);
    let snap1 = ledger.snapshot().expect("s1");
    assert_eq!(snap1.scratch_bytes, 256);

    // Reusing at <= 64 elements should keep reservation constant.
    let s1 = ws.as_mut_slice(32).expect("reuse 32");
    assert_eq!(s1.len(), 32);
    assert_eq!(ledger.snapshot().expect("s2").scratch_bytes, 256);

    // Growing to 128 elements = 512B increases reservation cleanly.
    let s2 = ws.as_mut_slice(128).expect("grow 128");
    assert_eq!(s2.len(), 128);
    assert_eq!(ledger.snapshot().expect("s3").scratch_bytes, 512);

    // Exceeding 1024B budget fails cleanly without changing existing 512B reservation.
    let err = ws.as_mut_slice(512).expect_err("2048B exceeds 1024B");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(ledger.snapshot().expect("s4").scratch_bytes, 512);

    drop(ws);
    assert_eq!(ledger.snapshot().expect("released").scratch_bytes, 0);
}
