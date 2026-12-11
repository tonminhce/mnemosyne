//! Phase 2A memory accounting, rollback, non-materialization, and property tests.

use mnemosyne_core::{DType, MemoryBudget, MemoryCategory, MemoryLedger, MnemosyneError, Tensor};
use mnemosyne_cpu::{
    RopeConfig, RopePositions, add, embedding_lookup, matmul, matvec, mul, rmsnorm, rope, silu,
    softmax,
};
use proptest::prelude::*;

#[test]
fn operators_charge_output_and_never_materialize_transposed_inputs() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(4096));

    let lhs = Tensor::full([4, 8], 1.25, MemoryCategory::Activations, &ledger).expect("128B");
    let w_raw = Tensor::full([6, 8], 0.5, MemoryCategory::Weights, &ledger).expect("192B");
    let w_t = w_raw.transpose(0, 1).expect("zero-copy [8, 6]");
    assert_eq!(ledger.snapshot().expect("snap").total_bytes, 320);

    // Output [4, 6] F32 = 96B. If matmul copied w_t (192B), peak would be 608B instead of 416B!
    let out = matmul(&lhs, &w_t, MemoryCategory::Activations, &ledger).expect("matmul");
    let snap = ledger.snapshot().expect("snap after matmul");
    assert_eq!(snap.total_bytes, 416);
    assert_eq!(snap.peak_bytes, 416);
    assert_eq!(out.shape().dims(), &[4, 6]);

    // Verify input tensors and metadata remain untouched.
    assert_eq!(lhs.shape().dims(), &[4, 8]);
    assert_eq!(w_t.shape().dims(), &[8, 6]);
    assert!(!w_t.is_contiguous());

    drop(out);
    drop(w_t);
    drop(w_raw);
    drop(lhs);
    assert_eq!(ledger.snapshot().expect("released").total_bytes, 0);
}

#[test]
fn tight_budget_rejection_and_mid_kernel_failure_rollback_cleanly() {
    // 1. Output exceeds remaining budget -> explicit MemoryBudgetExceeded, zero leak.
    let ledger = MemoryLedger::new_shared(MemoryBudget::new(256));
    let a = Tensor::zeros([32], DType::F32, MemoryCategory::Activations, &ledger).expect("128B");
    let b = Tensor::zeros([32], DType::F32, MemoryCategory::Activations, &ledger).expect("128B");
    let err = add(&a, &b, MemoryCategory::Activations, &ledger).expect_err("no room for 128B");
    assert!(matches!(err, MnemosyneError::MemoryBudgetExceeded { .. }));
    assert_eq!(ledger.snapshot().expect("unchanged").total_bytes, 256);

    // 2. OOB token ID encountered inside embedding_lookup writer rolls back output reservation.
    let ledger2 = MemoryLedger::new_shared(MemoryBudget::new(4096));
    let weight =
        Tensor::zeros([4, 8], DType::F32, MemoryCategory::Weights, &ledger2).expect("128B");
    let bad_ids =
        Tensor::from_vec_i32(vec![0, 2, 99, 1], [4], MemoryCategory::Other, &ledger2).expect("16B");
    let before = ledger2.snapshot().expect("before").total_bytes;
    let emb_err = embedding_lookup(&weight, &bad_ids, MemoryCategory::Activations, &ledger2)
        .expect_err("token 99 is out of bounds");
    assert!(matches!(emb_err, MnemosyneError::IndexOutOfBounds { .. }));
    assert_eq!(ledger2.snapshot().expect("rolled back").total_bytes, before);
}

#[test]
fn non_finite_inputs_do_not_get_silently_zeroed() {
    let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
    let x = Tensor::from_vec(
        vec![1.0, f32::NAN, 2.0, f32::NEG_INFINITY, f32::INFINITY, -1.0],
        [2, 3],
        MemoryCategory::Activations,
        &ledger,
    )
    .expect("x");

    let sm = softmax(&x, 1, MemoryCategory::Activations, &ledger).expect("softmax");
    let softmax_vec = sm.to_vec_f32().expect("vec");
    assert!(softmax_vec[0].is_nan() && softmax_vec[1].is_nan() && softmax_vec[2].is_nan());
    assert!(softmax_vec[3].is_nan() && softmax_vec[4].is_nan() && softmax_vec[5].is_nan());

    let sl = silu(&x, MemoryCategory::Activations, &ledger).expect("silu");
    let silu_vec = sl.to_vec_f32().expect("vec");
    assert!(silu_vec[1].is_nan());
    assert!(silu_vec[3].is_nan());
    assert!(silu_vec[4].is_infinite() && silu_vec[4].is_sign_positive());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn prop_add_mul_commutativity_and_zero_broadcast(
        a_vals in prop::collection::vec(-10.0_f32..10.0_f32, 6),
        b_vals in prop::collection::vec(-10.0_f32..10.0_f32, 3),
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let a = Tensor::from_vec(a_vals, [2, 1, 3], MemoryCategory::Activations, &ledger).expect("a");
        let b = Tensor::from_vec(b_vals, [3], MemoryCategory::Activations, &ledger).expect("b");

        let ab = add(&a, &b, MemoryCategory::Activations, &ledger).expect("add");
        let ba = add(&b, &a, MemoryCategory::Activations, &ledger).expect("add");
        prop_assert_eq!(ab.shape().dims(), &[2, 1, 3]);
        for (x, y) in ab.to_vec_f32().expect("v").iter().zip(ba.to_vec_f32().expect("v")) {
            prop_assert!((x - y).abs() <= 1e-6);
        }

        let m1 = mul(&a, &b, MemoryCategory::Activations, &ledger).expect("mul");
        let m2 = mul(&b, &a, MemoryCategory::Activations, &ledger).expect("mul");
        for (x, y) in m1.to_vec_f32().expect("v").iter().zip(m2.to_vec_f32().expect("v")) {
            prop_assert!((x - y).abs() <= 1e-6);
        }

        let z = Tensor::zeros([0], DType::F32, MemoryCategory::Activations, &ledger).expect("z");
        let one = Tensor::full([1], 3.0, MemoryCategory::Activations, &ledger).expect("one");
        let z_out = add(&z, &one, MemoryCategory::Activations, &ledger).expect("0+1");
        prop_assert_eq!(z_out.shape().dims(), &[0]);
        prop_assert_eq!(z_out.numel(), 0);
    }

    #[test]
    fn prop_softmax_probability_and_shift_invariance(
        vals in prop::collection::vec(-50.0_f32..50.0_f32, 12),
        shift in -200.0_f32..200.0_f32,
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let x = Tensor::from_vec(vals.clone(), [3, 4], MemoryCategory::Activations, &ledger).expect("x");
        let shifted_vals: Vec<f32> = vals.iter().map(|v| v + shift).collect();
        let xs = Tensor::from_vec(shifted_vals, [3, 4], MemoryCategory::Activations, &ledger).expect("xs");

        let p = softmax(&x, 1, MemoryCategory::Activations, &ledger).expect("p");
        let ps = softmax(&xs, 1, MemoryCategory::Activations, &ledger).expect("ps");
        let pv = p.to_vec_f32().expect("pv");
        let psv = ps.to_vec_f32().expect("psv");

        for row in 0..3 {
            let sum: f32 = pv[row * 4..(row + 1) * 4].iter().sum();
            prop_assert!((sum - 1.0).abs() <= 1e-5);
            for c in 0..4 {
                let idx = row * 4 + c;
                prop_assert!(pv[idx] >= 0.0 && pv[idx] <= 1.0);
                prop_assert!((pv[idx] - psv[idx]).abs() <= 1e-5);
            }
        }
    }

    #[test]
    fn prop_rope_preserves_l2_norm_and_rmsnorm_handles_mixed_inputs(
        vals in prop::collection::vec(-10.0_f32..10.0_f32, 32),
        offset in 0_usize..512_usize,
        rotary_half in 1_usize..=4_usize,
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        // [batch=1, heads=2, seq=2, head_dim=8] -> 32 elements
        let x = Tensor::from_vec(vals, [1, 2, 2, 8], MemoryCategory::Activations, &ledger).expect("x");
        let rot = rope(
            &x,
            RopePositions::Offset(offset),
            RopeConfig::split_half(rotary_half * 2, 10_000.0),
            MemoryCategory::Activations,
            &ledger,
        )
        .expect("rope");

        let xv = x.to_vec_f32().expect("xv");
        let rv = rot.to_vec_f32().expect("rv");
        for vec_idx in 0..4 {
            let norm_x: f32 = xv[vec_idx * 8..(vec_idx + 1) * 8].iter().map(|v| v * v).sum();
            let norm_r: f32 = rv[vec_idx * 8..(vec_idx + 1) * 8].iter().map(|v| v * v).sum();
            prop_assert!((norm_x.sqrt() - norm_r.sqrt()).abs() <= 1e-4);
        }

        let rn = rmsnorm(&x, None, 1e-5, MemoryCategory::Activations, &ledger).expect("rmsnorm");
        for v in rn.to_vec_f32().expect("rnv") {
            prop_assert!(v.is_finite());
        }
    }

    #[test]
    fn prop_matvec_matches_matmul_column(
        w_vals in prop::collection::vec(-5.0_f32..5.0_f32, 20),
        x_vals in prop::collection::vec(-5.0_f32..5.0_f32, 5),
    ) {
        let ledger = MemoryLedger::new_shared(MemoryBudget::unlimited());
        let w = Tensor::from_vec(w_vals, [4, 5], MemoryCategory::Weights, &ledger).expect("w");
        let x = Tensor::from_vec(x_vals, [5], MemoryCategory::Activations, &ledger).expect("x");

        let mv = matvec(&w, &x, MemoryCategory::Activations, &ledger).expect("matvec");
        let mm = matmul(&w, &x.view([5, 1]).expect("col"), MemoryCategory::Activations, &ledger)
            .expect("matmul")
            .view([4])
            .expect("flat");

        for (a, b) in mv.to_vec_f32().expect("mv").iter().zip(mm.to_vec_f32().expect("mm")) {
            prop_assert!((a - b).abs() <= 1e-5);
        }
    }
}
